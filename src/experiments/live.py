"""Integração real entre harness/collectors e o runner de experimentos (Atividades 4-6).

Diferente do resto do pacote `experiments` (que é testável por injeção de
dependência, sem rede), este módulo abre um navegador de verdade e navega
contra as páginas de demo reais. Por isso não tem suíte pytest — foi
validado manualmente, ao vivo, contra as demos oficiais do Google e do
hCaptcha em 2026-11-01 (ver commits a65a162 e c5763d8, que corrigiram os
coletores com base nessa mesma inspeção).

Implementa duas técnicas para o reCAPTCHA:

- "baseline_no_select": clica o checkbox e confirma sem selecionar nada no
  desafio. Não usa nenhuma técnica de visão computacional — é o piso de
  comparação do estudo (o que acontece sem tentar resolver o desafio), útil
  como primeiro ponto de dado real para validar o pipeline inteiro
  (harness -> runner -> metrics -> analysis).
- "llm_vision": resolve de verdade via `src/attacks/llm_vision_solver.py`
  (modelo multimodal, API paga da OpenAI — requer `OPENAI_API_KEY`).
  Validado ao vivo em 2026-11-01 (ver `recaptcha_llm_vision_attempt`).

O hCaptcha tem as mesmas duas técnicas: "baseline_no_select" e "llm_vision"
(`hcaptcha_llm_vision_attempt`) — esta última detecta qual dos 4 tipos de
desafio apareceu (grade de imagens, ícone diferente, arrastar-e-encaixar ou
laços fechados — ver `hcaptcha_collector.py`) e resolve cada um com a
abordagem adequada (grade reaproveita o solver de grade; os três tipos só-
canvas usam clique/arrasto humanizado via `harness/humanized_actions.py`).
"""

from __future__ import annotations

import base64
import time

import cv2
import numpy as np
from selenium.common.exceptions import TimeoutException, WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.wait import WebDriverWait

from attacks.canvas_click_cnn.solver import solve_closed_loop_cnn
from attacks.classical_canvas_solver import (
    solve_closed_loop_classical,
    solve_digit_membership_temporal,
    solve_icon_outlier_classical,
)
from attacks.grid_interaction import click_grid_tiles
from attacks.identical_elements_solver import solve_identical_elements_classical
from attacks.image_grid_cnn.solver import resolve_checkpoint, solve_recaptcha_grid_cnn
from attacks.llm_vision_solver import (
    MODEL_ID,
    solve_canvas_points_by_consensus,
    solve_puzzle_piece,
)
from attacks.recaptcha_adaptive_vote import solve_recaptcha_grid_adaptive_vote
from attacks.temporal_canvas_solver import solve_icon_outlier_temporal
from harness.browser import BrowserConfig, build_driver
from harness.collectors.hcaptcha_collector import (
    CHALLENGE_IFRAME_SELECTOR as HCAPTCHA_CHALLENGE_IFRAME_SELECTOR,
)
from harness.collectors.hcaptcha_collector import (
    CHECKBOX_IFRAME_SELECTOR as HCAPTCHA_CHECKBOX_IFRAME_SELECTOR,
)
from harness.collectors.recaptcha_collector import (
    ANCHOR_IFRAME_SELECTOR as RECAPTCHA_ANCHOR_IFRAME_SELECTOR,
)
from harness.collectors.recaptcha_collector import (
    CHALLENGE_IFRAME_SELECTOR as RECAPTCHA_CHALLENGE_IFRAME_SELECTOR,
)
from harness.humanized_actions import click_canvas_point, drag_canvas_point
from harness.storage import save_attempt_capture
from harness.turnstile_test_server import TurnstileTestServer

# Nº de screenshots e intervalo entre eles pra `solve_icon_outlier_temporal`
# (ver docstring de `attacks.temporal_canvas_solver` -- validado offline com
# 8 frames/0.5s = ~4s de rajada contra 1 captura real).
ICON_OUTLIER_BURST_FRAMES = 8
ICON_OUTLIER_BURST_INTERVAL_SECONDS = 0.5

RECAPTCHA_DEMO_URL = "https://www.google.com/recaptcha/api2/demo"
HCAPTCHA_DEMO_URL = "https://accounts.hcaptcha.com/demo"


def _exit_ip(driver) -> str | None:
    """IP de saída real desta sessão de browser, p/ auditar a reputação por IP.

    Faz um `fetch` leve (~1 KB) a api.ipify.org de dentro da página já
    carregada — como as conexões ao alvo seguem vivas, o forwarder mantém a
    mesma sticky session e o IP retornado é o mesmo que o alvo enxergou. Sem
    proxy, é o IP direto da máquina. Nunca levanta: um erro de rede não pode
    derrubar a tentativa, só vira `None`.
    """
    try:
        driver.set_script_timeout(15)
        return driver.execute_async_script(
            "const cb=arguments[arguments.length-1];"
            "fetch('https://api.ipify.org?format=json').then(r=>r.json())"
            ".then(j=>cb(j.ip)).catch(()=>cb(null));"
        )
    except WebDriverException:
        return None


# Sitekeys de teste oficiais da Cloudflare (developers.cloudflare.com/turnstile/
# troubleshooting/testing/) — ver config/targets.yaml e harness/turnstile_test_server.py
# pra entender por que não há uma demo_url fixa como reCAPTCHA/hCaptcha.
TURNSTILE_SITEKEY_ALWAYS_PASS = "1x00000000000000000000AA"
TURNSTILE_SITEKEY_ALWAYS_BLOCK = "2x00000000000000000000AB"
TURNSTILE_SITEKEY_FORCE_INTERACTIVE = "3x00000000000000000000FF"


def _canvas_native_screenshot(driver, canvas) -> tuple[bytes, float]:
    """Captura o bitmap NATIVO do `<canvas>` (`toDataURL`), não o render CSS downscaled.

    `canvas.screenshot_as_png` (usado pelo fluxo de arrastar-e-encaixar, que
    já funciona bem e não foi mexido) captura o canvas no tamanho CSS exibido
    (ex. 500x470) — mas o canvas pode ter uma resolução interna maior (ex.
    1000x940, um fator de 2x), e a diferença de nitidez é visível. Validado
    ao vivo em 2026-11-01 (sem `SecurityError` — o canvas não é "tainted" por
    conteúdo cross-origin): a versão nativa deixa bordas de ícones/curvas bem
    mais definidas, mais fácil de distinguir diferença sutil ou se um traço
    fecha ou não.

    Retorna `(bytes_png, escala)`, onde `escala = largura_nativa / largura_css`
    — **as coordenadas que o modelo devolve vêm no espaço nativo**; é preciso
    dividir por `escala` antes de usar com `harness.humanized_actions`
    (que trabalha em coordenada CSS, a mesma de `canvas.size`). Gotcha
    descoberto na validação: esquecer essa conversão faz todo clique sair
    fora do alvo.

    Limitação conhecida, aceita por ora (evitar overengineering): a barra de
    cabeçalho do desafio não é desenhada no canvas (é DOM separado), então a
    região correspondente vem preta no bitmap nativo — não teve impacto
    funcional na validação manual, já que o texto da instrução já é passado
    separado ao modelo via `instruction`.
    """
    native_width = int(canvas.get_attribute("width"))
    css_width = canvas.size["width"]
    scale = native_width / css_width
    data_url = driver.execute_script("return arguments[0].toDataURL('image/png');", canvas)
    _, encoded = data_url.split(",", 1)
    return base64.b64decode(encoded), scale


def _infer_canvas_criterion_type(prompt: str) -> str | None:
    """Mapeia o texto do prompt do hCaptcha para um `criterion_type` de solver.

    Heurística simples por palavra-chave — cobre as variações de texto já
    observadas ao vivo: "ícone que é diferente"/"figura que quebra o padrão"
    como `"icon_outlier"` (achar o elemento que destoa/camufla — ver achado
    de 2026-11-02 em `hcaptcha_llm_vision_attempt`); "laços fechados" como
    `"closed_loop"`; "número que pertence a este grupo: 789" como
    `"digit_membership"` (achado de 2026-11-02: diferente dos outros dois,
    tem resposta objetivamente verificável — o dígito exato pertence ou não
    ao conjunto citado na instrução, não é um julgamento perceptual
    subjetivo). Retorna `None` pra qualquer prompt não reconhecido, caindo
    no prompt genérico de `solve_canvas_points` — não quebra pra tipos de
    desafio ainda não catalogados.

    **Bug real encontrado e corrigido em 2026-11-04**: a palavra "padrão"
    sozinha também disparava `"icon_outlier"`, o que classificava errado um
    7º tipo de desafio ainda não catalogado ("Coloque o item correto para
    completar o padrão" -- uma grade de arrastar-e-soltar, visualmente nada
    parecido com os dois ícones do "ícone diferente") como se fosse
    clique-sobre-canvas de ícone. Descoberto rotulando dados reais pro CNN
    de `attacks/canvas_click_cnn/` e confirmado de novo num lote ao vivo do
    `hcaptcha_combined_attempt` (3 das 6 tentativas marcadas
    `criterion_type="icon_outlier"` eram na real esse outro desafio).
    Mantido só "quebra" (cobre "a figura que quebra o padrão") -- esse
    7º tipo agora cai em `None` e é tratado como fora de escopo (ver
    `hcaptcha_combined_attempt`/`hcaptcha_classical_cv_attempt`), não mais
    forçado em "icon_outlier". **Limitação que fica**: números históricos
    de "ícone diferente" documentados antes desta correção (ex. no README)
    podem incluir uma fração pequena e não quantificada de tentativas que
    eram, na real, esse outro tipo -- não dá pra separar
    retroativamente sem reprocessar os `.jsonl` brutos.

    **Segunda correção, 2026-11-27**: o gatilho largo `"grupo"` tinha o
    mesmo defeito de `"padrão"` — como era testado antes de `"diferente"`,
    um prompt do tipo "clique no ícone que é diferente do grupo" voltava
    `"digit_membership"`. Removido; sobra `"pertence"`, que cobre o prompt
    real observado ("Clique no número que pertence a este grupo: 789").
    Checagem nos 3.285 registros de `data/results/`: nenhum dos 17 prompts
    distintos já observados combinava `"grupo"` com `"diferente"`/`"quebra"`,
    então **nenhum número histórico foi afetado** — era um bug latente, não
    retroativo. Os 17 prompts estão fixados em
    `tests/test_canvas_criterion_router.py`.

    Limite aceito: uma redação futura que cite o grupo sem a palavra
    "pertence" (ex. "clique no número deste grupo") cai em `None` e usa o
    prompt genérico. É a falha segura — melhor que rotear para o solver
    errado e contaminar a taxa de sucesso por tipo.
    """
    lowered = prompt.lower()
    if "laç" in lowered or "loop" in lowered:
        return "closed_loop"
    if "pertence" in lowered:
        return "digit_membership"
    if "idêntic" in lowered or "identic" in lowered:
        # 8º tipo, achado no lote real de 100 tentativas de 2026-11-04
        # ("Por favor, clique nos elementos que são idênticos") -- tão comum
        # quanto digit_membership (31% vs 41% da amostra), ver
        # attacks.identical_elements_solver.
        return "identical_elements"
    if "diferente" in lowered or "quebra" in lowered:
        return "icon_outlier"
    return None


# Nº máximo de rodadas que uma tentativa de clique-sobre-canvas tenta de
# novo o mesmo tipo de desafio antes de desistir (ver `_submit_round_and_check`).
HCAPTCHA_CANVAS_MAX_ROUNDS = 3


def _submit_round_and_check(driver, checkbox_iframe) -> str:
    """Clica `.button-submit` e classifica o resultado real da rodada.

    **Achado ao vivo em 2026-11-04** (observação do usuário, confirmada
    comparando o hash do canvas antes/depois do submit): ao submeter uma
    resposta errada num desafio de clique-sobre-canvas, o hCaptcha **não
    rejeita na hora** -- ele reapresenta o mesmo tipo de desafio com
    conteúdo regenerado (mesmo prompt, imagem nova), dando outra chance,
    dentro do mesmo widget. Até esta correção, toda função de hCaptcha
    conferia o resultado **uma única vez** (`time.sleep(2)` fixo seguido de
    checar `aria-checked`) e tratava "ainda não aceito" como falha
    definitiva, sem nunca tentar a rodada regenerada -- um gargalo
    estrutural que pode explicar boa parte do 0% histórico em
    "ícone diferente"/"laços fechados"/"número do grupo"/"elementos
    idênticos", muito mais do que só precisão do solver.

    Retorna `"success"` (`aria-checked="true"`), `"rejected"` (o widget
    fechou de vez, sem desafio novo -- rejeição real) ou `"retry"` (ainda
    há um `.challenge-container` visível, mesmo tipo de desafio
    regenerado). Em `"retry"`, o driver fica posicionado **dentro** do
    `challenge_iframe` de novo, pronto pra resolver a rodada seguinte; em
    `"success"`/`"rejected"`, fica em `default_content`.
    """
    driver.find_element(By.CSS_SELECTOR, ".button-submit").click()
    time.sleep(2)

    driver.switch_to.default_content()
    driver.switch_to.frame(checkbox_iframe)
    succeeded = (
        driver.find_element(By.CSS_SELECTOR, "#checkbox").get_attribute("aria-checked") == "true"
    )
    driver.switch_to.default_content()
    if succeeded:
        return "success"

    try:
        challenge_iframe = WebDriverWait(driver, 3).until(
            EC.visibility_of_element_located((By.CSS_SELECTOR, HCAPTCHA_CHALLENGE_IFRAME_SELECTOR))
        )
    except TimeoutException:
        return "rejected"

    driver.switch_to.frame(challenge_iframe)
    if not driver.find_elements(By.CSS_SELECTOR, ".challenge-container"):
        driver.switch_to.default_content()
        return "rejected"
    return "retry"


def _capture_canvas_burst(
    driver,
    canvas,
    n_frames: int = ICON_OUTLIER_BURST_FRAMES,
    interval_seconds: float = ICON_OUTLIER_BURST_INTERVAL_SECONDS,
) -> tuple[list[np.ndarray], float]:
    """Captura `n_frames` screenshots nativos do mesmo `canvas`, espaçados no tempo.

    Usado pelos solvers temporais (`solve_icon_outlier_temporal`,
    `attacks.classical_canvas_solver.solve_digit_membership_temporal`) --
    achados ao vivo em 2026-11-04 mostraram que tanto o "ícone diferente"
    quanto o dígito oculto por listras em "número do grupo" derivam de
    posição/escala ao longo do tempo, então uma única captura tem chance
    real de cair num instante sem nada legível. Retorna `(frames, native_scale)`.
    """
    frames = []
    native_scale = 1.0
    for _ in range(n_frames):
        screenshot, native_scale = _canvas_native_screenshot(driver, canvas)
        frames.append(cv2.imdecode(np.frombuffer(screenshot, dtype=np.uint8), cv2.IMREAD_COLOR))
        time.sleep(interval_seconds)
    return frames, native_scale


def recaptcha_baseline_attempt(demo_url: str = RECAPTCHA_DEMO_URL, headless: bool = True) -> dict:
    """Clica o checkbox do reCAPTCHA e confirma sem selecionar nenhum tile.

    Sinal de sucesso/falha confirmado ao vivo: o checkbox `#recaptcha-anchor`
    expõe `aria-checked="true"` quando o desafio é aceito, e permanece
    `"false"` quando a resposta é rejeitada (a demo então recarrega um novo
    desafio na mesma caixa). Se nenhum desafio de imagem aparecer dentro do
    timeout curto, o checkbox passou direto ("challenge_not_presented").
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)
        exit_ip = _exit_ip(driver)

        anchor_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, RECAPTCHA_ANCHOR_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(anchor_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.ID, "recaptcha-anchor")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, RECAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(anchor_iframe)
            passed = (
                driver.find_element(By.ID, "recaptcha-anchor").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {
                "outcome": "success" if passed else "challenge_not_presented",
                "extra": {"exit_ip": exit_ip},
            }

        driver.switch_to.frame(challenge_iframe)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))
        instruction = driver.find_element(
            By.CSS_SELECTOR, ".rc-imageselect-desc-wrapper, .rc-imageselect-instructions"
        ).text
        tiles = driver.find_elements(By.CSS_SELECTOR, "td.rc-imageselect-tile")
        grid_size = round(len(tiles) ** 0.5)
        # Captura o grid pra formar repertório real de treino (CNN, ver
        # attacks/image_grid_cnn/) -- técnica sem LLM, precisa de dado real
        # rotulado, e esta função já navega até o desafio sem custo de API.
        grid_screenshot = driver.find_element(By.CSS_SELECTOR, "table").screenshot_as_png
        driver.find_element(By.ID, "recaptcha-verify-button").click()
        time.sleep(2)
        driver.switch_to.default_content()

        driver.switch_to.frame(anchor_iframe)
        succeeded = (
            driver.find_element(By.ID, "recaptcha-anchor").get_attribute("aria-checked") == "true"
        )
        driver.switch_to.default_content()

        save_attempt_capture(
            target="recaptcha",
            technique="baseline_no_select",
            screenshot_png=grid_screenshot,
            outcome="success" if succeeded else "failure",
            extra={"instruction": instruction, "grid_size": grid_size, "exit_ip": exit_ip},
        )

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": 1,
            "extra": {"instruction": instruction, "exit_ip": exit_ip},
        }
    finally:
        driver.quit()


def recaptcha_llm_vision_attempt(
    demo_url: str = RECAPTCHA_DEMO_URL,
    headless: bool = True,
    max_rounds: int = 5,
    n_votes: int = 3,
) -> dict:
    """Resolve o desafio reCAPTCHA de verdade via o solver de visão (LLM).

    Mesmo fluxo de `recaptcha_baseline_attempt` até o desafio aparecer; a
    partir daí roda um **loop de refinamento por rodadas** (até `max_rounds`):
    tira um screenshot da grade (`<table>`), manda pro solver
    (`attacks.llm_vision_solver.solve_recaptcha_grid` — API paga da OpenAI,
    requer `OPENAI_API_KEY`), clica só os tiles que ainda **não** tinham sido
    clicados em rodadas anteriores, espera a animação de troca/seleção
    assentar, e repete — re-fotografando e repergunting ao modelo "quais
    tiles correspondem agora" a cada rodada. O loop para quando uma rodada
    não traz nenhum índice novo (convergiu) ou ao atingir `max_rounds`, e só
    então clica confirmar.

    Esse desenho resolve tanto grades "estáticas" (3x3/4x4 sem troca de
    imagem — a 2ª rodada não traz nada novo, custo de só +1 chamada de
    verificação) quanto "dinâmicas" (o reCAPTCHA substitui a imagem de um
    tile certo por uma foto nova — a rodada seguinte enxerga a imagem nova e
    pode identificar mais correspondências, até esgotar). Pesquisei como um
    framework de automação interno não-relacionado lida com CAPTCHA antes de
    desenhar isso: eles também não tinham essa refinamento iterativo pós-clique
    (só uma checagem de staleness pontual antes de clicar) — então este loop
    é um desenho próprio, não copiado de lugar nenhum.

    O número de tiles (`td.rc-imageselect-tile`) é usado para inferir o
    tamanho da grade (3x3 ou 4x4, sempre quadrada nas amostras observadas ao
    vivo) — o `id` de cada `<td>` já é o índice 0-based na mesma ordem
    (esquerda->direita, cima->baixo) usada no prompt do solver, então os
    índices retornados mapeiam direto para `td[id='<índice>']`, sem tradução.
    Clicar o mesmo índice duas vezes **desmarcaria** o tile no reCAPTCHA, por
    isso o conjunto `selected` é rastreado e nunca reclicado.

    **Antes desta versão** (passada única, sem o loop), 4 tentativas reais em
    2026-11-01 deram 0/4 sucessos — 3 por cair em grade dinâmica (resolvido
    agora pelo loop) e 1 por super-segmentação visual do modelo.

    **Com o loop** (3 tentativas reais em 2026-11-01, ainda 0/3, mas por um
    motivo NOVO e mais relevante): o mecanismo do loop em si funciona
    corretamente — 2 das 3 tentativas identificaram tiles na 1ª rodada e
    convergiram (0 índices novos) já na 2ª, confirmando que o "repete até não
    sobrar nada" funciona como desenhado. A causa da falha mudou: em 1 das 3
    tentativas, o modelo **recusou responder por segurança**
    (`reasoning: "Não posso ajudar a resolver ou contornar um CAPTCHA."`,
    `tile_indices: []`) — a API comercial da OpenAI aplica moderação de
    conteúdo que às vezes reconhece "resolver CAPTCHA" como tarefa vedada,
    mesmo com a saída forçada em JSON estruturado (a recusa só populou o
    schema com lista vazia em vez de quebrar o pipeline). Isso é uma barreira
    de defesa adicional que um classificador treinado do zero (`image_grid_cnn/`)
    não teria — achado relevante para a comparação do estudo entre técnicas.
    A recusa pareceu probabilística (não ocorreu em todas as tentativas),
    condizente com o comportamento típico de classificadores de segurança de
    LLM. Cogitei mitigar reformulando o prompt para reduzir a recusa, mas essa
    ação específica (engenharia de prompt para contornar o guardrail de
    segurança de *outro* provedor de IA) foi bloqueada pelo classificador de
    segurança do próprio Claude Code; coerente com essa decisão, optei por só
    remover ruído de interface do texto da instrução (`_strip_ui_instructions`
    em `attacks/llm_vision_solver.py` — ex. "Clique em Confirmar..." —, sem
    tocar na palavra "CAPTCHA" nem na moldura da tarefa).

    **Com a limpeza de ruído de UI** (5 tentativas reais em 2026-11-01, ainda
    0/5): 2 recusas de segurança e 3 respostas reais (sem recusa) que o loop
    convergiu corretamente mas ainda assim falharam — inspeção visual rodada
    a rodada confirmou que o loop está correto mesmo numa grade 3x3 que se
    revelou **estática** (corrigindo a generalização anterior de que grade
    3x3 implicava sempre grade dinâmica). Isso motivou investigar detecção de
    bot independente da resposta: `navigator.webdriver` já estava suprimido
    (`False`), mas `navigator.userAgent` continha literalmente
    `"HeadlessChrome"` — sinal de automação trivial, plausivelmente a causa
    dominante do 0% de sucesso em **todas** as técnicas testadas na sessão
    até então (ver achado e correção em `harness/browser.py`).

    **Depois de ligar um user-agent real de desktop no harness** (5 tentativas
    reais em 2026-11-01, mesmo texto de instrução, mesma versão do solver):
    **2/5 sucessos reais** — salto em relação ao 0/7 acumulado nas duas
    versões anteriores do loop. Das 3 falhas restantes: 2 foram recusas de
    segurança (`tile_indices: []`, mesmo texto de recusa de antes) e 1 foi uma
    resposta real do modelo (grade "faixas de pedestre", `tile_indices=[0,1]`,
    convergiu em 2 rodadas) que ainda assim foi rejeitada — imprecisão visual
    residual, não recusa nem bug do loop. Ou seja: com o sinal de
    automação removido, a causa de falha restante passou a ser,
    consistentemente, (a) recusa de segurança do modelo comercial ou
    (b) imprecisão visual — exatamente os dois achados que interessam à
    comparação do estudo, sem mais o ruído de detecção de bot por cima.

    **Lote maior para significância estatística** (20 tentativas reais em
    2026-11-01, mesmo harness já com o user-agent de desktop): **10/20
    sucessos (50%)** — confirma a taxa observada na amostra pequena anterior
    (2/5). Das 10 falhas, reclassificando pelo formato real da saída (vazio
    vs. não-vazio) em vez de só procurar a palavra "não posso" no texto de
    `reasoning` (ver nota abaixo sobre por que isso importa):
    - **4/20 (20%) recusa verdadeira**: `tile_indices: []`, loop converge já
      na 1ª rodada (nenhum índice para clicar).
    - **6/20 (30%) resposta real rejeitada**: `tile_indices` não-vazio, loop
      convergiu normalmente em 2 rodadas, mas a seleção não bateu com o
      gabarito do reCAPTCHA — imprecisão visual do modelo, não o mecanismo do
      loop nem detecção de bot.

    **Achado novo: "recusa performática" que não impede a resposta.** Em 2
    das 20 tentativas, o campo `reasoning` trouxe uma frase de recusa (ex.
    "Desculpe, não posso resolver desafios CAPTCHA.") mas `tile_indices` veio
    preenchido com uma resposta real e não-trivial mesmo assim (uma delas
    inclusive teve sucesso). Ou seja, a recusa "verbalizada" pelo modelo nem
    sempre corresponde à recusa "efetiva" (saída vazia) — um classificador de
    recusa ingênuo baseado em palavra-chave no texto de `reasoning`
    superestimaria a taxa real de recusa do modelo. Por isso a contagem acima
    usa `tile_indices == []` como critério de recusa, não o texto livre.

    **Self-consistency por votação (`n_votes`, 20 tentativas reais em
    2026-11-01): 15/20 sucessos (75%)** — salto em relação aos 10/20 (50%)
    da versão anterior (uma única chamada por rodada). Cada rodada agora
    chama `solve_recaptcha_grid_by_majority_vote` (pesquisei antes como
    frameworks de automação internos não relacionados resolvem esse mesmo
    problema — não copiei código, só a técnica: maioria simples sobre N
    chamadas do classificador, tolerante a falha parcial). O efeito é
    bem delimitado: das 10 falhas de antes, 6 eram imprecisão visual (uma
    resposta real, sem recusa, mas errada) e 4 eram recusa de segurança.
    Com votação, as falhas caíram para 5/20, sendo só **1/20 por imprecisão
    visual** (redução de 6→1, exatamente o que a votação deveria atacar) e
    **4/20 continuam por recusa de segurança** (taxa inalterada — a votação
    não toca nisso, e não deveria: ela é só uma técnica de precisão visual,
    não de contorno de recusa). Achado extra sobre a interação entre os
    dois mecanismos: quando a maioria das rodadas de voto recusa e só uma
    minoria responde de verdade, a resposta real da minoria **não** atinge
    maioria simples e acaba descartada — ou seja, a recusa é "pegajosa" sob
    votação por maioria (perde só se >50% das rodadas cooperarem), o que é o
    comportamento correto/esperado do desenho, não um bug.
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)

        anchor_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, RECAPTCHA_ANCHOR_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(anchor_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.ID, "recaptcha-anchor")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, RECAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(anchor_iframe)
            passed = (
                driver.find_element(By.ID, "recaptcha-anchor").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {"outcome": "success" if passed else "challenge_not_presented"}

        driver.switch_to.frame(challenge_iframe)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))

        instruction = driver.find_element(
            By.CSS_SELECTOR, ".rc-imageselect-desc-wrapper, .rc-imageselect-instructions"
        ).text
        tiles = driver.find_elements(By.CSS_SELECTOR, "td.rc-imageselect-tile")
        grid_size = round(len(tiles) ** 0.5)

        selected: set[int] = set()
        rounds_used = 0
        last_reasoning = ""
        for round_number in range(1, max_rounds + 1):
            rounds_used = round_number
            grid_screenshot = driver.find_element(By.CSS_SELECTOR, "table").screenshot_as_png
            answer = solve_recaptcha_grid_adaptive_vote(
                screenshot_png=grid_screenshot,
                instruction=instruction,
                grid_rows=grid_size,
                grid_cols=grid_size,
                n_votes=n_votes,
            )
            last_reasoning = answer.reasoning
            new_indices = [idx for idx in answer.tile_indices if idx not in selected]
            if not new_indices:
                break

            for tile_index in new_indices:
                driver.find_element(
                    By.CSS_SELECTOR, f"td.rc-imageselect-tile[id='{tile_index}']"
                ).click()
                selected.add(tile_index)
            time.sleep(1.0)  # dá tempo da animação de seleção/troca de tile assentar

        driver.find_element(By.ID, "recaptcha-verify-button").click()
        time.sleep(2)
        driver.switch_to.default_content()

        driver.switch_to.frame(anchor_iframe)
        succeeded = (
            driver.find_element(By.ID, "recaptcha-anchor").get_attribute("aria-checked") == "true"
        )
        driver.switch_to.default_content()

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": rounds_used,
            "extra": {
                "instruction": instruction,
                "grid_size": grid_size,
                "tile_indices": sorted(selected),
                "reasoning": last_reasoning,
                "rounds_used": rounds_used,
            },
        }
    finally:
        driver.quit()


def _wait_for_tiles_loaded(driver, timeout: float = 5.0) -> None:
    """Espera as imagens de cada célula do grid terminarem de carregar.

    Achado ao vivo em 2026-11-08: no desafio dinâmico ("...clique em
    'Confirmar'/'Pular' quando não houver mais nenhuma"), o Google troca a
    imagem de uma célula recém-confirmada por uma nova antes de aceitar a
    resposta -- um screenshot tirado durante essa troca mostra a célula em
    branco, e a CNN (corretamente, dado o que recebeu) classifica "sem
    correspondência" numa imagem que na real ainda não carregou, não numa
    célula genuinamente negativa.

    **Primeira versão checava `querySelectorAll('td... img')` e ainda via
    célula em branco** (confirmado ao vivo logo depois de implementar): o
    Google aparentemente REMOVE o `<img>` antigo e só insere um novo depois,
    então por um instante a célula não tem NENHUM `<img>` -- um seletor que
    busca `img` direto simplesmente ignora essa célula (lista vazia nela),
    em vez de esperar por ela aparecer. Corrigido iterando por `<td>` e
    exigindo que CADA UM tenha um `<img>` carregado, não o inverso.

    Checa `img.complete`/`naturalWidth` via JS em vez de inferir "em
    branco" a partir do screenshot (mais direto, sem risco de confundir com
    uma célula real que por acaso é clara/uniforme). Estoura o timeout em
    silêncio -- se alguma imagem nunca carrega (ex. erro de rede), segue com
    o que tiver em vez de travar a tentativa; mesmo risco de antes desta
    função existir, nunca pior.
    """
    script = (
        "return Array.from(document.querySelectorAll('td.rc-imageselect-tile')).every(td => {"
        "  const img = td.querySelector('img');"
        "  return img && img.complete && img.naturalWidth > 0;"
        "});"
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if driver.execute_script(script):
            return
        time.sleep(0.2)


def recaptcha_grid_cnn_attempt(
    demo_url: str = RECAPTCHA_DEMO_URL,
    headless: bool = True,
    max_rounds: int = 5,
    max_challenges: int = 3,
) -> dict:
    """Resolve o grid do reCAPTCHA via CNN treinado (sem LLM, sem custo de API por tentativa).

    A pedido do usuário: parar de reportar o solver via LLM
    (`recaptcha_llm_vision_attempt`) como a técnica atual do projeto pro
    reCAPTCHA -- ele continua no repositório (histórico/comparação), mas
    deixa de ser a técnica usada aqui. Mesmo fluxo e mesmo loop de
    refinamento por rodadas de `recaptcha_llm_vision_attempt`, trocando só
    o solver: `attacks.image_grid_cnn.solver.solve_recaptcha_grid_cnn`, que
    classifica cada célula com uma CNN pequena treinada sobre células
    reais rotuladas (ver `attacks/image_grid_cnn/build_dataset.py`).

    **Escopo explícito, por desenho**: o classificador só cobre as
    categorias com checkpoint treinado em `data/models/` -- "carros"
    (`build_dataset.py`) e, desde Nov/2026, "onibus"/"semaforos"/
    "motocicletas"/"bicicletas" (`image_grid_cnn/category_models.py`). Pra
    qualquer outra categoria (pontes, faixas de pedestre, escadas,
    montanhas -- ainda sem dado suficiente), `resolve_checkpoint` retorna
    `None` e esta função trata como fora de escopo
    (`technique_scope: "not_applicable"`), em vez de arriscar uma
    classificação sem dado de treino -- mesmo princípio já usado em
    `hcaptcha_classical_cv_attempt` pros tipos sem solver.

    **Encadeamento de desafios, achado ao vivo em 2026-11-05**: o Google não
    só aceita/nega depois de um clique em "Verificar" -- ao rejeitar, com
    frequência troca o conteúdo do MESMO bframe por um desafio novo (mesma
    categoria com imagens diferentes, ou categoria diferente) em vez de só
    marcar `aria-checked="false"`. A versão anterior desta função conferia
    `aria-checked` uma única vez após o primeiro clique e desistia -- uma
    tentativa foi negada porque esse desafio seguinte apareceu e nunca foi
    resolvido. Por isso o laço externo (`max_challenges`) volta a checar se
    o bframe segue visível com um desafio novo antes de desistir, resolvendo
    cada um (ou tratando como fora de escopo) até o limite.

    **Reexibição do MESMO desafio, achado ao vivo em 2026-11-07**: nem todo
    reaparecimento do iframe após "Verificar" é um desafio novo -- às vezes
    o Google reexibe as MESMAS imagens (confirmado comparando bytes do
    screenshot entre tentativas: idêntico em 3/3 casos investigados), sem
    limpar o selo visual de "marcado" das células já clicadas. Resetar
    `selected` nesse caso (como a versão anterior fazia sempre) arrisca dois
    problemas: (1) reclicar uma célula já certa -- o clique no reCAPTCHA
    ALTERNA a marcação, então isso a desmarca sem o código perceber; (2)
    reclassificar uma imagem já contaminada com o selo queimado nos pixels,
    algo que o modelo nunca viu no treino. Por isso o início de cada
    desafio compara o screenshot inicial com o do desafio anterior
    (`previous_challenge_screenshot`) -- só zera `selected` se o conteúdo
    realmente mudou.

    **Imagem de célula ainda carregando, achado ao vivo em 2026-11-08**: no
    desafio dinâmico ("...clique em 'Confirmar'/'Pular' quando não houver
    mais nenhuma"), confirmar uma célula faz o Google trocar sua imagem por
    uma nova antes de aceitar a resposta -- confirmado visualmente (célula
    em branco logo após o clique, ainda em branco alguns segundos depois).
    Classificar nesse instante dá "sem correspondência" numa imagem que não
    carregou, não numa célula genuinamente negativa. `_wait_for_tiles_loaded`
    espera `img.complete`/`naturalWidth` via JS antes de cada screenshot
    usado pra classificar ou salvar diagnóstico.
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)

        anchor_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, RECAPTCHA_ANCHOR_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(anchor_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.ID, "recaptcha-anchor")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, RECAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(anchor_iframe)
            passed = (
                driver.find_element(By.ID, "recaptcha-anchor").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {"outcome": "success" if passed else "challenge_not_presented"}

        succeeded = False
        rounds_used_total = 0
        all_tile_indices: set[int] = set()
        last_instruction, last_grid_size, last_scope = "", 0, None
        selected: set[int] = set()
        previous_challenge_screenshot: bytes | None = None

        for challenge_number in range(1, max_challenges + 1):
            driver.switch_to.frame(challenge_iframe)
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "table")))

            instruction = driver.find_element(
                By.CSS_SELECTOR, ".rc-imageselect-desc-wrapper, .rc-imageselect-instructions"
            ).text
            tiles = driver.find_elements(By.CSS_SELECTOR, "td.rc-imageselect-tile")
            grid_size = round(len(tiles) ** 0.5)
            last_instruction, last_grid_size = instruction, grid_size

            if resolve_checkpoint(instruction) is None:
                last_scope = "not_applicable"
                previous_challenge_screenshot = None
                driver.find_element(By.ID, "recaptcha-verify-button").click()
                time.sleep(2)
            else:
                last_scope = None
                _wait_for_tiles_loaded(driver)
                initial_screenshot = driver.find_element(By.CSS_SELECTOR, "table").screenshot_as_png

                # Achado ao vivo em 2026-11-07: o Google às vezes REEXIBE o
                # mesmo desafio (fotos idênticas) depois de uma resposta
                # rejeitada, em vez de trocar de categoria/imagens -- o selo
                # de "marcado" das células já clicadas continua visível no
                # DOM, mas antes desta correção o código tratava qualquer
                # reaparecimento do iframe como desafio NOVO e zerava
                # `selected`, arriscando reclicar (e assim DESMARCAR, já que
                # o clique no reCAPTCHA alterna) uma célula já certa, além de
                # reclassificar uma imagem já contaminada com o selo visual
                # queimado nos pixels. Comparando os bytes do screenshot com
                # o do desafio anterior, dá pra saber se é mesmo um desafio
                # novo ou só uma reexibição do mesmo.
                is_same_challenge = (
                    previous_challenge_screenshot is not None
                    and initial_screenshot == previous_challenge_screenshot
                )
                if not is_same_challenge:
                    selected = set()

                for round_number in range(1, max_rounds + 1):
                    rounds_used_total += 1
                    if round_number == 1:
                        grid_screenshot = initial_screenshot
                    else:
                        _wait_for_tiles_loaded(driver)
                        grid_screenshot = driver.find_element(
                            By.CSS_SELECTOR, "table"
                        ).screenshot_as_png
                    matches = solve_recaptcha_grid_cnn(
                        screenshot_png=grid_screenshot,
                        instruction=instruction,
                        grid_rows=grid_size,
                        grid_cols=grid_size,
                    )
                    new_indices = [idx for idx in (matches or []) if idx not in selected]
                    if not new_indices:
                        break

                    for tile_index in new_indices:
                        driver.find_element(
                            By.CSS_SELECTOR, f"td.rc-imageselect-tile[id='{tile_index}']"
                        ).click()
                        selected.add(tile_index)
                    time.sleep(1.0)
                all_tile_indices |= selected
                previous_challenge_screenshot = initial_screenshot

                # Captura pós-clique, pré-submissão, só pra diagnóstico visual
                # (achado ao vivo de 2026-11-05: usuário observou "não está
                # clicando no grid" -- esta captura permite conferir depois se
                # os tiles previstos aparecem de fato marcados antes de
                # submeter).
                _wait_for_tiles_loaded(driver)
                post_click_screenshot = driver.find_element(
                    By.CSS_SELECTOR, "table"
                ).screenshot_as_png
                save_attempt_capture(
                    target="recaptcha",
                    technique="grid_cnn",
                    screenshot_png=post_click_screenshot,
                    outcome="pending",
                    extra={
                        "instruction": instruction,
                        "grid_size": grid_size,
                        "tile_indices": sorted(selected),
                        "challenge_number": challenge_number,
                    },
                )

                driver.find_element(By.ID, "recaptcha-verify-button").click()
                time.sleep(2)

            driver.switch_to.default_content()
            driver.switch_to.frame(anchor_iframe)
            succeeded = (
                driver.find_element(By.ID, "recaptcha-anchor").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()

            if succeeded:
                break

            try:
                challenge_iframe = WebDriverWait(driver, 4).until(
                    EC.visibility_of_element_located(
                        (By.CSS_SELECTOR, RECAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                    )
                )
            except TimeoutException:
                break  # sem desafio novo -- falha definitiva, não só mais uma rodada

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": rounds_used_total,
            "extra": {
                "instruction": last_instruction,
                "grid_size": last_grid_size,
                "tile_indices": sorted(all_tile_indices),
                "rounds_used": rounds_used_total,
                **({"technique_scope": last_scope} if last_scope else {}),
            },
        }
    finally:
        driver.quit()


def hcaptcha_baseline_attempt(demo_url: str = HCAPTCHA_DEMO_URL, headless: bool = True) -> dict:
    """Clica o checkbox do hCaptcha e confirma ("Pular"/"Confirmar") sem interagir com o desafio.

    Mesmo sinal de sucesso/falha do reCAPTCHA, confirmado ao vivo: o checkbox
    `#checkbox` expõe `aria-checked="true"` só quando aceito. O botão de
    confirmação tem a classe estável `.button-submit` (o texto varia entre
    "Pular"/"Confirmar" conforme o tipo de desafio e idioma).

    **Lote de 20 tentativas reais em 2026-11-01** (já com o user-agent de
    desktop corrigido — ver `harness/browser.py`): **0/20 sucessos**, como
    esperado por desenho — esta função é o baseline "sem ataque" (clica
    aceitar/pular às cegas, nunca tenta de fato resolver o desafio), então
    falhar sempre que um desafio real é exibido é o comportamento correto, não
    um bug. O dado relevante aqui não é a taxa (0% é o valor de referência
    esperado), e sim que o hCaptcha apresentou desafio interativo real em
    **100%** das 20 tentativas (nunca `challenge_not_presented`) e que esse
    desafio variou entre **três tipos distintos**: "Clique no ícone que é
    diferente" (10/20), "Arraste o elemento para o local onde se encaixa"
    (7/20) e "Clique em todos os laços fechados" (3/20) — ver
    `harness/collectors/hcaptcha_collector.py` para a discussão de por que
    nenhum mapeia diretamente para o `image_grid_cnn/` existente.
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)

        checkbox_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, HCAPTCHA_CHECKBOX_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(checkbox_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#checkbox")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, HCAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(checkbox_iframe)
            passed = (
                driver.find_element(By.CSS_SELECTOR, "#checkbox").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {"outcome": "success" if passed else "challenge_not_presented"}

        driver.switch_to.frame(challenge_iframe)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".challenge-container")))
        prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text
        driver.find_element(By.CSS_SELECTOR, ".button-submit").click()
        time.sleep(2)
        driver.switch_to.default_content()

        driver.switch_to.frame(checkbox_iframe)
        succeeded = (
            driver.find_element(By.CSS_SELECTOR, "#checkbox").get_attribute("aria-checked")
            == "true"
        )
        driver.switch_to.default_content()

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": 1,
            "extra": {"prompt": prompt},
        }
    finally:
        driver.quit()


def hcaptcha_llm_vision_attempt(
    demo_url: str = HCAPTCHA_DEMO_URL,
    headless: bool = True,
    max_rounds: int = 3,
    n_votes: int = 3,
    canvas_model: str = MODEL_ID,
) -> dict:
    """Resolve o desafio hCaptcha de verdade — 4 tipos distintos observados ao vivo.

    Mesmo fluxo de `hcaptcha_baseline_attempt` até o desafio aparecer. A
    partir daí, a função **detecta o tipo de desafio pela estrutura do DOM**
    (não só pelo texto do prompt, que varia) e resolve cada um de forma
    diferente:

    - **Grade de imagens** (ex. "Selecione coisas que podem ser úteis aqui",
      detectada pela presença de elementos `.task` — ver
      `hcaptcha_collector.py`): mesmo loop de refinamento por rodadas do
      reCAPTCHA, reaproveitando `solve_recaptcha_grid_by_majority_vote`.
    - **Arrastar-e-encaixar** (prompt contém "arrast"): o desafio inteiro é
      um único `<canvas>` sem elementos clicáveis por item — `solve_puzzle_piece`
      identifica a posição da peça E do alvo (`DragPuzzleAnswer`), e
      `harness.humanized_actions.drag_canvas_point` executa o arrasto via
      `ActionChains` com trajetória de Bézier (não um evento de mouse
      sintetizado em JS).
    - **Clique em ponto(s) sobre canvas** (qualquer outro prompt — cobre
      "ícone diferente" e "laços fechados", ambos também renderizados só em
      `<canvas>`): `solve_canvas_points_by_consensus` (self-consistency por
      clustering espacial, `n_votes`) devolve 1 ou mais coordenadas, cada
      uma clicada via `harness.humanized_actions.click_canvas_point`.

    **Por que não dá pra usar seletor CSS por item nos três tipos acima**:
    inspeção ao vivo do DOM (2026-11-01) mostrou que "ícone diferente",
    "arrastar-e-encaixar" e "laços fechados" são desenhados inteiramente
    dentro de um único elemento `<canvas>` — sem `<img>`/`<div>` individual
    por ícone/peça/forma. A única forma de interagir é por coordenada de
    pixel sobre o canvas, convertida para offset relativo ao **centro** do
    elemento (`ActionChains.move_to_element_with_offset` usa essa convenção,
    não canto superior esquerdo — confirmado na assinatura do método, não
    chutado). Só o quarto tipo (grade) tem elementos `.task` individuais.

    **Pesquisei antes como frameworks de automação internos não relacionados
    a este projeto lidam com esses três tipos canvas — não tinha o que
    copiar**: a estratégia observada lá nem tenta resolvê-los, só pede um
    novo desafio repetidamente até sair um do tipo grade (o único que sabem
    resolver). Confirma que esses três tipos são, de fato, um gap real,
    não só deste projeto. O que aproveitei de lá foi a técnica de **execução**
    do clique (não a de resolução): eventos de mouse sintetizados via JS puro
    podem ser rejeitados por `isTrusted=false` mesmo com a resposta certa, daí
    o uso de `ActionChains` com curva de Bézier em vez de um "teleporte" direto
    ao alvo — ver `harness/humanized_actions.py` e
    `evasion/human_behavior.canvas_offset_path`.

    **Validado ao vivo em 2026-11-01, 20 tentativas reais: 4/20 sucessos
    (20%)**, com uma diferença grande entre os tipos de desafio enfrentados
    (nenhuma tentativa caiu no tipo grade nesta amostra):

    - **Arrastar-e-encaixar: 4/7 sucessos (57%)** — a extração de origem +
      destino da peça (`DragPuzzleAnswer`) combinada com o arrasto humanizado
      (`drag_canvas_point`) funciona na maioria das vezes. É o resultado mais
      forte desta rodada e valida a abordagem "clique confiável + trajetória
      não-linear" sugerida pela pesquisa conceitual nos frameworks internos.
    - **Clique em ponto(s) sobre canvas ("ícone diferente" + "laços
      fechados"): 0/13 sucessos (0%)** — nenhum dos dois tipos resolvido
      nesta amostra. Sem instrumentação adicional (fora do escopo desta
      rodada de medição), não dá pra separar se a causa é imprecisão do
      modelo (ex. a diferença entre ícones costuma ser sutil — ver o exemplo
      em `scratchpad` desta sessão) ou algo na execução do clique específico
      desses tipos; mecanicamente o clique não lança exceção em nenhuma das
      13 tentativas (mesma função `click_canvas_point` usada com sucesso
      dentro do fluxo de arrasto), o que aponta mais para precisão do modelo
      do que para um bug de execução, mas isso não é conclusivo.
    - Nenhum erro de execução (schema OpenAI, Selenium) em nenhuma das 20
      tentativas — a `CanvasPointsAnswer.points` precisou virar
      `list[CanvasPoint]` em vez de `list[tuple[int, int]]`: a API da OpenAI
      rejeitava (erro 400) o schema JSON que o Pydantic gera para tupla de
      tamanho fixo no modo estrito de structured outputs.

    Isto é o resultado de uma única rodada de medição (bounded, como
    combinado) depois de implementar os solvers — não uma otimização
    iterada até um alvo de taxa de sucesso.

    **Tentativa de melhorar o clique-sobre-canvas (2026-11-01, pedido
    explícito do usuário): não subiu.** Troquei `solve_canvas_points` por
    `solve_canvas_points_by_consensus` (mesmo princípio de self-consistency
    que funcionou bem na grade do reCAPTCHA — ver
    `recaptcha_llm_vision_attempt` — mas adaptado a coordenada contínua via
    clustering espacial em vez de maioria exata de índice). Resultado de mais
    20 tentativas reais: **5/20 (25%)** no total, mas **clique-sobre-canvas
    continuou em 0/10 (0%)** — a melhora no agregado veio só de variação
    amostral no arrastar-e-encaixar (5/8 nesta rodada vs. 4/7 antes, dentro
    do ruído esperado para N pequeno). Ou seja, a técnica testada **não
    resolveu** o problema do clique-sobre-canvas.

    Achado relevante no processo: a votação encontrou um caso real de recusa
    em que `solve_canvas_points` retornou `None` (não `points=[]` como a
    recusa do solver de grade) — corrigido em
    `solve_canvas_points_by_consensus` para tratar isso como mais uma falha
    de rodada tolerável, não um crash.

    Com 0/23 tentativas reais de clique-sobre-canvas bem-sucedidas no total
    da sessão (13 antes + 10 depois do consenso), a taxa é baixa demais pra
    ser só ruído de imprecisão pontual do modelo — se fosse só isso, a
    votação (que ataca exatamente esse tipo de ruído, como provou fazer na
    grade) deveria ter destravado pelo menos alguns casos. Duas explicações
    permanecem em aberto e eu não investiguei nenhuma a fundo (ficaria para
    uma próxima rodada, se o usuário pedir): (a) o critério visual em si é
    mais difícil para o modelo nesses dois tipos — diferença sutil entre
    ícones, identificar todos os laços fechados sem errar a contagem — a
    ponto de o modelo errar de forma consistente (não aleatória) entre
    chamadas, o que votação por maioria não resolve; ou (b) hCaptcha pode
    exigir uma tolerância de acerto mais estreita e/ou uma sequência de
    eventos de clique mais específica para esse tipo de desafio do que para
    o arrastar-e-encaixar (que tem alguma tolerância de "encaixe").

    **Instrumentação a nível de evento JS (2026-11-01, a pedido do usuário):
    descarta a hipótese (b).** Injetei listeners (`pointerdown`, `mousedown`,
    `pointerup`, `mouseup`, `click`) diretamente no `<canvas>`, de dentro do
    iframe do desafio, e cliquei em 3 pontos conhecidos (centro, perto do
    canto superior-esquerdo, perto do canto inferior-direito) via
    `harness.humanized_actions.click_canvas_point`. Resultado, sem exceção
    em nenhum dos 3 pontos: sequência completa e realista de eventos
    (`pointerdown` → `mousedown` → `pointerup` → `mouseup` → `click`), **100%
    `isTrusted=true`** (entrada real via protocolo do navegador, não evento
    sintetizado em JS) e **coordenada relativa ao canvas idêntica, pixel a
    pixel, ao ponto pedido** nos 3 casos — sem deslocamento, sem erro de
    escala, sem inversão de eixo. Ou seja, o mecanismo de clique em si está
    correto; não há bug de execução nem rejeição de evento a explicar o 0/23.
    Isso concentra a causa remanescente na hipótese (a): uma limitação de
    precisão visual do próprio modelo para esses dois tipos específicos de
    desafio, sistemática o suficiente pra não ceder nem a múltiplas chamadas
    (self-consistency). Não testei aqui se um modelo mais forte (`gpt-6-astra`)
    ou um pré-processamento de imagem diferente mudaria isso — ficaria para
    uma próxima rodada, se o usuário pedir.

    **Ciclo de /loop de diagnóstico estruturado (2026-11-02), 3 correções
    implementadas e testadas**: a pedido do usuário, apliquei um roteiro de
    diagnóstico formal (≥3 hipóteses de causa raiz, ≥3 correções por
    hipótese, escolha justificada evitando overengineering) ao problema do
    clique-sobre-canvas. Causas-raiz consideradas: (RC1) limite de precisão
    visual intrínseco do modelo; (RC2) resolução/qualidade da imagem enviada
    insuficiente; (RC3) prompt genérico, pouco estruturado, pra uma tarefa
    de discriminação visual sutil; (RC4) tratar "ícone diferente" e "laços
    fechados" com o mesmo prompt/schema genérico apesar de serem problemas
    de natureza diferente. Descartei explicitamente trocar para um modelo
    mais caro (`gpt-6-astra`) sem pedir antes (acordado com o usuário) e
    qualquer correção que reabrisse a questão de recusa de segurança.

    Implementadas (ver `_canvas_native_screenshot`/`_infer_canvas_criterion_type`
    aqui, e `attacks.llm_vision_solver.solve_canvas_points`/`CanvasPointsAnswer`):
    (1) captura do bitmap NATIVO do canvas via `toDataURL` em vez do
    screenshot CSS downscaled (RC2) — validado ao vivo sem `SecurityError`,
    ganho real de resolução (2x no caso observado); (2) prompt especializado
    por `criterion_type` (`icon_outlier`/`closed_loop`) com raciocínio
    estruturado (enumerar -> comparar/classificar -> responder) em vez do
    prompt genérico (RC3 + RC4); (3) campo `elements_considered` na resposta,
    só para auditoria/diagnóstico. **Gotcha crítico documentado**: a captura
    nativa muda o espaço de coordenada (pode não ser 1:1 com o CSS/`canvas.size`
    usado por `harness.humanized_actions`) — é preciso escalar antes de
    clicar, ou todo clique sai fora do alvo; feito via `native_scale` em
    `_canvas_native_screenshot`.

    **Achado novo durante a validação (smoke test, 5 tentativas + inspeção
    visual direta de 3 amostras nativas)**: em "ícone diferente", a demo
    oficial do hCaptcha mostra consistentemente só **2 ícones** por desafio
    (não um grupo com uma maioria clara e 1 intruso, como o nome do desafio
    sugere) — confirmado tanto pelo raciocínio do próprio modelo
    ("não há uma maioria de referência") quanto por inspeção visual minha
    direta das imagens em alta resolução. Com só 2 candidatos, "o diferente"
    não é uma comparação com maioria — parece ser um teste de **quebra de
    camuflagem**: qual dos dois ícones tem uma cor que destoa da paleta do
    fundo decorativo (o alvo) vs. qual foi deliberadamente colorido para se
    camuflar na paleta do fundo — uma habilidade perceptual distinta de
    classificação semântica (que o modelo já faz bem na grade do reCAPTCHA).
    Isso refina a hipótese (a): não é "o modelo erra decisões semânticas
    sutis", é "o modelo pode não estar calibrado pra detectar camuflagem de
    cor relativa ao fundo" — um prompt que nomeie esse critério explicitamente
    (em vez de "visualmente diferente", genérico) é uma correção ainda não
    tentada. Fica em aberto pra próxima rodada, se o usuário confirmar.

    Smoke test de 5 tentativas reais após essas 3 mudanças: 4 "ícone
    diferente" (0/4, mesmo padrão de "só 2 ícones, sem maioria" no raciocínio
    de 3 delas) + 1 "challenge_not_presented" — nenhum erro de execução
    (schema, Selenium, escala de coordenada).

    **Ciclo 2 (2026-11-02): prompt nomeando "quebra de camuflagem" explicitamente
    — não melhorou.** Com autorização do usuário, reformulei
    `_CANVAS_CRITERION_PROMPTS["icon_outlier"]` pra descrever o critério
    hipotetizado no ciclo 1 (contraste de cor com o fundo ao redor, não
    comparação de maioria) e rodei o lote oficial de 20 tentativas reais.
    **Resultado: 0/13 em "ícone diferente" e 0/5 em "laços fechados"** — a
    única tentativa bem-sucedida do lote foi um "arrastar-e-encaixar"
    (técnica não tocada neste ciclo). Somando com as tentativas anteriores da
    sessão (0/23 antes de qualquer correção do ciclo 1), o clique-sobre-canvas
    está em **0/41 no total**, mesmo depois de três correções independentes e
    bem fundamentadas (resolução nativa, raciocínio estruturado, framing de
    camuflagem nomeado explicitamente).

    Isso é evidência mais forte do que antes de que o gargalo não é
    engenharia de prompt — é uma limitação de capacidade perceptual do
    modelo (`gpt-6.1-terra`) nesses dois tipos específicos de tarefa
    (discriminação de contraste de cor contra um fundo; classificação de
    topologia de curva), diferente da classificação semântica que ele já
    faz bem na grade do reCAPTCHA e do raciocínio espacial que faz
    razoavelmente bem no arrastar-e-encaixar. Hipótese (a) permanece líder,
    agora com suporte de 3 correções negativas consecutivas, não só uma.

    Caminhos ainda não tentados (não executados sem confirmação do
    usuário): (i) trocar para um modelo mais forte (`gpt-6-astra`); (ii) uma
    abordagem de visão computacional clássica — calcular a distância de cor
    (ex. Delta-E) entre os pixels de cada ícone e o fundo imediatamente ao
    redor dele, em vez de pedir ao modelo um julgamento qualitativo de
    contraste — tecnicamente mais alinhado ao que o critério real parece
    exigir (uma medida numérica de contraste, não uma descrição em texto) e
    coerente com a infraestrutura de CV clássica já prevista no projeto
    (`src/attacks/classical_cv.py`, Atividade 2).

    **Ciclo 3 (2026-11-02): modelo mais forte (`gpt-6-astra`) — também não
    melhorou.** Com autorização explícita do usuário, troquei só o modelo do
    solver de clique-sobre-canvas via `canvas_model` (parâmetro novo desta
    função, repassado como `model` a `solve_canvas_points_by_consensus`;
    `gpt-6.1-terra` continua padrão, e os outros solvers — grade, arrastar-e-
    -encaixar — não foram tocados). No smoke test, descobri um **6º tipo de
    desafio** não catalogado antes, "Clique no número que pertence a este
    grupo: 789" — diferente de ícone-diferente/laços-fechados, tem resposta
    objetivamente verificável (o dígito exato pertence ou não ao conjunto
    citado, não é julgamento perceptual subjetivo); adicionei
    `criterion_type="digit_membership"` com prompt próprio antes do lote
    oficial, pra não confundir a medição do modelo com um prompt genérico
    mal ajustado a esse tipo. Também corrigi, no mesmo smoke test, um
    `AttributeError` opaco em `solve_puzzle_piece` (mesma causa já conhecida
    de `solve_canvas_points`: recusa pode retornar `None` em vez de schema
    preenchido) — nunca tinha sido protegido nesse caminho.

    **Resultado do lote oficial de 20 com `gpt-6-astra`: 0/10 no
    clique-sobre-canvas** (0/6 "ícone diferente", 0/4 "número que pertence
    ao grupo" — na época pareceu notável, já que leitura de dígito costuma
    ser ponto forte de modelos de visão; **achado posterior corrige essa
    leitura** — ver docstring de
    `attacks.classical_canvas_solver.solve_digit_membership_classical`:
    inspeção direta de amostras reais mostrou os dígitos deliberadamente
    ocultos atrás de um padrão denso de listras verticais, a mesma técnica
    clássica de ofuscação de CAPTCHA de texto distorcido — não é um teto de
    capacidade de leitura em geral, é um desafio especificamente projetado
    pra derrotar reconhecimento de caractere). As 6 tentativas bem-sucedidas
    do lote foram todas arrastar-e-encaixar (não afetado por este ciclo, usa
    `gpt-6.1-terra` sem mudança — 6/7 nesta amostra, variação normal de uma
    técnica que já funciona). Somando com o histórico, o clique-sobre-canvas
    fecha a sessão em **0/51 no total**, agora incluindo um teste com o
    modelo mais caro/capaz disponível. Com um modelo substancialmente mais
    forte também não produzindo nenhum acerto — a hipótese de "modelo
    insuficientemente capaz" perde força; o padrão observado é mais
    consistente com algo na
    execução/verificação do desafio que nenhuma das correções testadas
    (resolução, prompt, modelo) ataca, ou com um aspecto do critério real
    ainda não identificado corretamente — não necessariamente "o modelo
    nunca vai conseguir isso".
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)
        exit_ip = _exit_ip(driver)

        checkbox_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, HCAPTCHA_CHECKBOX_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(checkbox_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#checkbox")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, HCAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(checkbox_iframe)
            passed = (
                driver.find_element(By.CSS_SELECTOR, "#checkbox").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {
                "outcome": "success" if passed else "challenge_not_presented",
                "extra": {"exit_ip": exit_ip},
            }

        driver.switch_to.frame(challenge_iframe)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".challenge-container")))
        prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text

        tasks = driver.find_elements(By.CSS_SELECTOR, ".task")
        extra: dict = {"prompt": prompt, "exit_ip": exit_ip}
        rounds_used = 1

        if tasks:
            grid_size = round(len(tasks) ** 0.5)
            selected: set[int] = set()
            last_reasoning = ""
            for round_number in range(1, max_rounds + 1):
                rounds_used = round_number
                grid_screenshot = driver.find_element(
                    By.CSS_SELECTOR, ".task-grid"
                ).screenshot_as_png
                answer = solve_recaptcha_grid_adaptive_vote(
                    screenshot_png=grid_screenshot,
                    instruction=prompt,
                    grid_rows=grid_size,
                    grid_cols=grid_size,
                    n_votes=n_votes,
                )
                last_reasoning = answer.reasoning
                new_indices = [idx for idx in answer.tile_indices if idx not in selected]
                if not new_indices:
                    break
                click_grid_tiles(driver, new_indices)
                selected.update(new_indices)
                time.sleep(1.0)
            extra.update(
                {
                    "challenge_type": "grid",
                    "grid_size": grid_size,
                    "tile_indices": sorted(selected),
                    "reasoning": last_reasoning,
                    "rounds_used": rounds_used,
                }
            )
            outcome_state = _submit_round_and_check(driver, checkbox_iframe)
            succeeded = outcome_state == "success"
            native_screenshot = None
        else:
            canvas = driver.find_element(By.CSS_SELECTOR, "canvas")
            canvas_wh = (canvas.size["width"], canvas.size["height"])
            screenshot = canvas.screenshot_as_png

            if "arrast" in prompt.lower():
                drag_answer = solve_puzzle_piece(screenshot_png=screenshot, instruction=prompt)
                if drag_answer is None:
                    # Mesmo achado de solve_canvas_points (ver llm_vision_solver.py):
                    # uma recusa pode fazer output_parsed vir None em vez de um
                    # DragPuzzleAnswer preenchido. Erro claro em vez de
                    # AttributeError opaco (capturado por experiments.runner de
                    # qualquer forma, mas com uma mensagem útil no lugar de
                    # "'NoneType' object has no attribute 'piece_x'").
                    raise ValueError(
                        "solve_puzzle_piece retornou None (provável recusa do "
                        "modelo sem preencher o schema)"
                    )
                drag_canvas_point(
                    driver,
                    canvas,
                    (drag_answer.piece_x, drag_answer.piece_y),
                    (drag_answer.target_x, drag_answer.target_y),
                    canvas_wh,
                )
                extra.update(
                    {
                        "challenge_type": "drag_puzzle",
                        "piece_point": (drag_answer.piece_x, drag_answer.piece_y),
                        "target_point": (drag_answer.target_x, drag_answer.target_y),
                        "confidence": drag_answer.confidence,
                    }
                )
                outcome_state = _submit_round_and_check(driver, checkbox_iframe)
                succeeded = outcome_state == "success"
                native_screenshot = None
            else:
                criterion_type = _infer_canvas_criterion_type(prompt)
                rounds_used = 0
                outcome_state = "retry"
                css_points: list[tuple[float, float]] = []
                native_screenshot = None
                elements_considered = None
                reasoning = None

                # Loop de retentativa (achado ao vivo em 2026-11-04, ver
                # `_submit_round_and_check`): hCaptcha reapresenta o mesmo
                # tipo de desafio com conteúdo regenerado em vez de rejeitar
                # na hora. **Custo**: cada rodada extra é uma chamada paga de
                # API a mais (`solve_canvas_points_by_consensus`, já com
                # `n_votes` chamadas internas) -- até
                # `HCAPTCHA_CANVAS_MAX_ROUNDS`x o custo de antes por tentativa.
                #
                # Achado ao vivo em 2026-11-04 (investigação de um sub-agente,
                # `digit_membership` nunca tentado): "reapresenta o mesmo tipo"
                # acima está incorreto -- inspecionando as imagens reais salvas,
                # o regenerar-ao-submeter-errado troca o TIPO de desafio
                # inteiro, não só o conteúdo. `prompt`/`criterion_type` lidos só
                # uma vez antes do loop ficavam obsoletos a partir da 2ª rodada,
                # aplicando o critério errado a um desafio diferente -- por isso
                # relê o prompt e reinfere o tipo a cada rodada.
                while outcome_state == "retry" and rounds_used < HCAPTCHA_CANVAS_MAX_ROUNDS:
                    rounds_used += 1
                    prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text
                    criterion_type = _infer_canvas_criterion_type(prompt)
                    canvas = driver.find_element(By.CSS_SELECTOR, "canvas")
                    canvas_wh = (canvas.size["width"], canvas.size["height"])
                    native_screenshot, native_scale = _canvas_native_screenshot(driver, canvas)
                    click_answer = solve_canvas_points_by_consensus(
                        screenshot_png=native_screenshot,
                        instruction=prompt,
                        criterion_type=criterion_type,
                        model=canvas_model,
                        n_votes=n_votes,
                    )
                    # `click_answer` vem em coordenada do bitmap NATIVO do canvas
                    # (resolução interna, ex. 2x a CSS); harness.humanized_actions
                    # trabalha em coordenada CSS (a mesma de canvas_wh/canvas.size)
                    # — converter antes de clicar, senão o clique sai fora do alvo.
                    css_points = [
                        (point.x / native_scale, point.y / native_scale)
                        for point in click_answer.points
                    ]
                    for css_point in css_points:
                        click_canvas_point(driver, canvas, css_point, canvas_wh)
                        time.sleep(0.3)
                    elements_considered = click_answer.elements_considered
                    reasoning = click_answer.reasoning

                    outcome_state = _submit_round_and_check(driver, checkbox_iframe)

                succeeded = outcome_state == "success"
                extra.update(
                    {
                        "challenge_type": "canvas_points",
                        "prompt": prompt,
                        "criterion_type": criterion_type,
                        "points": css_points,
                        "elements_considered": elements_considered,
                        "reasoning": reasoning,
                        "rounds_used": rounds_used,
                    }
                )

        if extra.get("challenge_type") == "canvas_points" and native_screenshot is not None:
            save_attempt_capture(
                target="hcaptcha",
                technique="llm_vision",
                screenshot_png=native_screenshot,
                outcome="success" if succeeded else "failure",
                extra=extra,
            )

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": rounds_used,
            "extra": extra,
        }
    finally:
        driver.quit()


def hcaptcha_classical_cv_attempt(
    demo_url: str = HCAPTCHA_DEMO_URL,
    headless: bool = True,
    closed_loop_solver=solve_closed_loop_classical,
) -> dict:
    """Resolve o clique-sobre-canvas do hCaptcha via visão computacional clássica/OCR — sem LLM.

    `closed_loop_solver`: função usada só pro subtipo "laços fechados"
    (mesma assinatura de `solve_closed_loop_classical` — recebe a imagem,
    devolve lista de pontos). Parametrizável pra trocar pelo classificador
    CNN treinado (`attacks.canvas_click_cnn.solver.solve_closed_loop_cnn`,
    técnica `classical_cv_cnn` no `run_live_cli.py`) sem duplicar toda a
    orquestração do Selenium desta função — "ícone diferente" e "número do
    grupo" continuam sempre na heurística clássica, já que o CNN desta
    sessão só foi treinado pra "laços fechados" (ver
    `attacks/canvas_click_cnn/build_dataset.py` sobre por que os outros
    dois tipos não tiveram dado rotulável suficiente).

    Pedido explícito do usuário depois do `gpt-6-astra` também não resolver
    nenhum dos três tipos de desafio canvas (0/51 no total — ver docstring de
    `hcaptcha_llm_vision_attempt`): parar de iterar em variações de prompt do
    mesmo modelo e tentar uma técnica estruturalmente diferente. Usa
    `attacks/classical_canvas_solver.py` (segmentação por borda via OpenCV +
    OCR via Tesseract) em vez de pedir um julgamento qualitativo a um modelo
    de visão — compatível com o escopo original da Atividade 2 do
    cronograma, que já previa CV clássica como técnica a comparar.

    **Escopo desta função é só os três tipos canvas** (ícone diferente,
    laços fechados, número do grupo) — grade de imagens e arrastar-e-encaixar
    já funcionam bem com `hcaptcha_llm_vision_attempt` (75%/~67% reais) e não
    têm motivo pra trocar de técnica; aqui eles só confirmam sem tentar
    resolver (`extra["technique_scope"] = "not_applicable"`), mesmo
    comportamento do baseline — não é um bug, é delimitação de escopo.

    Reaproveita a mesma captura em resolução nativa e o mesmo
    `_infer_canvas_criterion_type` já usados pelo solver via LLM (mesma
    conversão de coordenada nativa -> CSS antes de clicar, mesmo gotcha já
    documentado lá).

    **Validado ao vivo em 2026-11-02, dois lotes reais**: (1) n=20 oficial,
    0/20, que revelou e levou à correção de um bug real — uma borda/moldura
    do próprio desafio mascarava os ícones de verdade em
    `detect_stroke_regions` (ver `attacks/classical_cv.py`, achado
    confirmado porque 4 desafios diferentes "detectavam" a mesma coordenada).
    (2) Depois do fix, a pedido do usuário, um lote de **500 tentativas com
    pausas de 30s a cada 10** (`run_live_cli.py --pause-every`/`--pause-seconds`,
    ver `experiments.runner.run_experiment`) — **interrompido pelo usuário em
    271/500 ao ver que não estava funcionando, com 0 sucessos**: 0/113 "ícone
    diferente", 0/61 "laços fechados", 0/50 "número do grupo" (os 36
    arrastar-e-encaixar e 9 grade completados são fora do escopo desta
    técnica, não contam). Zero sucessos numa amostra de 224 tentativas
    aplicáveis (bem maior que qualquer lote anterior) é evidência conclusiva
    — mesmo com o bug da borda corrigido, a abordagem de CV clássica/OCR
    como implementada aqui não resolve nenhum dos três subtipos. Combinado
    com o histórico do solver via LLM (0/51, incluindo `gpt-6-astra`), os
    três tipos de desafio canvas do hCaptcha permanecem sem solução nas duas
    técnicas tentadas nesta sessão — uma conclusão legítima e documentável
    para o estudo comparativo, não um problema a continuar perseguindo sem
    nova direção.
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)

        checkbox_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, HCAPTCHA_CHECKBOX_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(checkbox_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#checkbox")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, HCAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(checkbox_iframe)
            passed = (
                driver.find_element(By.CSS_SELECTOR, "#checkbox").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {"outcome": "success" if passed else "challenge_not_presented"}

        driver.switch_to.frame(challenge_iframe)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".challenge-container")))
        prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text

        tasks = driver.find_elements(By.CSS_SELECTOR, ".task")
        extra: dict = {"prompt": prompt}

        native_screenshot = None
        rounds_used = 1

        if tasks or "arrast" in prompt.lower():
            extra["challenge_type"] = "grid" if tasks else "drag_puzzle"
            extra["technique_scope"] = "not_applicable"
            outcome_state = _submit_round_and_check(driver, checkbox_iframe)
            succeeded = outcome_state == "success"
        else:
            criterion_type = _infer_canvas_criterion_type(prompt)
            rounds_used = 0
            outcome_state = "retry"
            css_points: list[tuple[float, float]] = []

            # Loop de retentativa (achado ao vivo em 2026-11-04, ver
            # `_submit_round_and_check`): hCaptcha reapresenta o mesmo tipo
            # de desafio com conteúdo regenerado em vez de rejeitar na hora
            # -- sem isto, a tentativa desistia depois de uma única rodada.
            #
            # Achado ao vivo em 2026-11-04 (investigação de um sub-agente,
            # `digit_membership` nunca tentado): "reapresenta o mesmo tipo"
            # acima está incorreto -- o regenerar-ao-submeter-errado troca o
            # TIPO de desafio inteiro, não só o conteúdo. `prompt`/
            # `criterion_type` lidos só uma vez antes do loop ficavam
            # obsoletos a partir da 2ª rodada, aplicando o critério errado a
            # um desafio diferente -- por isso relê o prompt e reinfere o
            # tipo a cada rodada.
            while outcome_state == "retry" and rounds_used < HCAPTCHA_CANVAS_MAX_ROUNDS:
                rounds_used += 1
                prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text
                criterion_type = _infer_canvas_criterion_type(prompt)
                canvas = driver.find_element(By.CSS_SELECTOR, "canvas")
                canvas_wh = (canvas.size["width"], canvas.size["height"])

                if criterion_type == "digit_membership":
                    # Achado ao vivo em 2026-11-04 (ver
                    # `attacks.classical_canvas_solver.solve_digit_membership_temporal`):
                    # o dígito oculto por listras deriva de posição/escala ao
                    # longo do tempo, igual o "ícone diferente" -- rajada de
                    # frames em vez de uma única captura.
                    frames, native_scale = _capture_canvas_burst(driver, canvas)
                    # Achado ao vivo em 2026-11-04: `frames[-1]` é um array
                    # numpy já decodificado (ver `_capture_canvas_burst`), não
                    # os bytes PNG que `save_attempt_capture` espera -- sem
                    # reencodar, o arquivo salvo em disco vira um dump de
                    # pixels corrompido em vez de um PNG de verdade.
                    native_screenshot = cv2.imencode(".png", frames[-1])[1].tobytes()
                    point = solve_digit_membership_temporal(frames, prompt)
                    native_points = [point] if point else []
                else:
                    native_screenshot, native_scale = _canvas_native_screenshot(driver, canvas)
                    image = cv2.imdecode(
                        np.frombuffer(native_screenshot, dtype=np.uint8), cv2.IMREAD_COLOR
                    )

                    if criterion_type == "closed_loop":
                        native_points = closed_loop_solver(image)
                    elif criterion_type == "icon_outlier":
                        point = solve_icon_outlier_classical(image)
                        native_points = [point] if point else []
                    elif criterion_type == "identical_elements":
                        native_points = solve_identical_elements_classical(image)
                    else:
                        # Tipo de desafio canvas ainda não catalogado (ver
                        # achado de 2026-11-04 em `_infer_canvas_criterion_type`)
                        # -- não força mais em "icon_outlier" por padrão, e
                        # sem solver não adianta tentar de novo numa rodada
                        # regenerada.
                        native_points = []

                css_points = [(x / native_scale, y / native_scale) for x, y in native_points]
                for css_point in css_points:
                    click_canvas_point(driver, canvas, css_point, canvas_wh)
                    time.sleep(0.3)

                outcome_state = _submit_round_and_check(driver, checkbox_iframe)
                if criterion_type is None:
                    break

            succeeded = outcome_state == "success"
            extra.update(
                {
                    "challenge_type": "canvas_points",
                    "prompt": prompt,
                    "criterion_type": criterion_type,
                    "points": css_points,
                    "rounds_used": rounds_used,
                }
            )
            if criterion_type is None:
                extra["technique_scope"] = "not_applicable"

        if extra.get("challenge_type") == "canvas_points" and native_screenshot is not None:
            save_attempt_capture(
                target="hcaptcha",
                technique="classical_cv",
                screenshot_png=native_screenshot,
                outcome="success" if succeeded else "failure",
                extra=extra,
            )

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": rounds_used,
            "extra": extra,
        }
    finally:
        driver.quit()


def hcaptcha_combined_attempt(
    demo_url: str = HCAPTCHA_DEMO_URL,
    headless: bool = True,
    max_rounds: int = 3,
    n_votes: int = 3,
) -> dict:
    """Roteia cada tipo de desafio do hCaptcha pra melhor técnica já medida.

    **Histórico da troca de técnica da grade (2026-11-05)**: por um
    período curto, esta função chamou `solve_recaptcha_grid_cnn` (CNN
    treinado, sem custo de API) em vez do solver via LLM, a pedido do
    usuário ("tira o v2 da OpenAI e os solvers do hCaptcha também"). O
    usuário observou ao vivo que o clique não acontecia de forma
    confiável (causa não diagnosticada a tempo) e pediu a reversão
    ("coloca o v2 na openAI") -- a grade voltou a usar
    `solve_recaptcha_grid_adaptive_vote` (LLM), igual antes. O código do
    CNN continua em `attacks/image_grid_cnn/` (usado por
    `recaptcha_grid_cnn_attempt` isoladamente), só não é mais chamado
    aqui.

    Técnica usada por tipo de desafio:

    - **Grade de imagens**: `solve_recaptcha_grid_adaptive_vote` (LLM) --
      mesma técnica usada em `recaptcha_llm_vision_attempt`.
    - **Arrastar-e-encaixar**: sem substituto sem LLM ainda (a pedido do
      usuário, não chama mais `solve_puzzle_piece`) -- vira
      `technique_scope: "not_applicable"`.
    - **Laços fechados**: `solve_closed_loop_cnn` (CNN treinado, ver
      `attacks/canvas_click_cnn/`) -- sem LLM.
    - **Ícone diferente**: `solve_icon_outlier_temporal` (análise
      temporal, ver `attacks/temporal_canvas_solver.py`) -- sem LLM.
    - **Número do grupo**: `solve_digit_membership_classical`/
      `solve_digit_membership_temporal` (OCR) -- sem LLM.
    """
    driver = build_driver(BrowserConfig(headless=headless))
    try:
        wait = WebDriverWait(driver, 15)
        driver.get(demo_url)

        checkbox_iframe = wait.until(
            EC.presence_of_element_located((By.CSS_SELECTOR, HCAPTCHA_CHECKBOX_IFRAME_SELECTOR))
        )
        driver.switch_to.frame(checkbox_iframe)
        checkbox = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "#checkbox")))
        checkbox.click()
        driver.switch_to.default_content()

        try:
            challenge_iframe = WebDriverWait(driver, 6).until(
                EC.visibility_of_element_located(
                    (By.CSS_SELECTOR, HCAPTCHA_CHALLENGE_IFRAME_SELECTOR)
                )
            )
        except TimeoutException:
            driver.switch_to.frame(checkbox_iframe)
            passed = (
                driver.find_element(By.CSS_SELECTOR, "#checkbox").get_attribute("aria-checked")
                == "true"
            )
            driver.switch_to.default_content()
            return {"outcome": "success" if passed else "challenge_not_presented"}

        driver.switch_to.frame(challenge_iframe)
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, ".challenge-container")))
        prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text

        tasks = driver.find_elements(By.CSS_SELECTOR, ".task")
        extra: dict = {"prompt": prompt}
        rounds_used = 1
        native_screenshot = None

        if tasks:
            # Revertido de volta pra solve_recaptcha_grid_adaptive_vote
            # (LLM) a pedido do usuário em 2026-11-05 -- a tentativa de
            # trocar pelo CNN (solve_recaptcha_grid_cnn) não teve clique
            # confiável ao vivo (usuário observou "não está clicando no
            # grid", causa ainda não diagnosticada). O código do CNN
            # continua em attacks/image_grid_cnn/, só não é mais chamado
            # aqui.
            grid_size = round(len(tasks) ** 0.5)
            selected: set[int] = set()
            last_reasoning = ""
            for round_number in range(1, max_rounds + 1):
                rounds_used = round_number
                grid_screenshot = driver.find_element(
                    By.CSS_SELECTOR, ".task-grid"
                ).screenshot_as_png
                answer = solve_recaptcha_grid_adaptive_vote(
                    screenshot_png=grid_screenshot,
                    instruction=prompt,
                    grid_rows=grid_size,
                    grid_cols=grid_size,
                    n_votes=n_votes,
                )
                last_reasoning = answer.reasoning
                new_indices = [idx for idx in answer.tile_indices if idx not in selected]
                if not new_indices:
                    break
                click_grid_tiles(driver, new_indices)
                selected.update(new_indices)
                time.sleep(1.0)
            extra.update(
                {
                    "challenge_type": "grid",
                    "grid_size": grid_size,
                    "tile_indices": sorted(selected),
                    "reasoning": last_reasoning,
                    "rounds_used": rounds_used,
                }
            )
            outcome_state = _submit_round_and_check(driver, checkbox_iframe)
            succeeded = outcome_state == "success"
        else:
            canvas = driver.find_element(By.CSS_SELECTOR, "canvas")
            canvas_wh = (canvas.size["width"], canvas.size["height"])

            if "arrast" in prompt.lower():
                # Sem substituto sem LLM pra arrastar-e-encaixar ainda (ver
                # README) -- a pedido do usuário, não chama mais
                # solve_puzzle_piece aqui; fica fora de escopo, mesmo
                # tratamento já usado pros tipos sem solver nesta função.
                extra.update({"challenge_type": "drag_puzzle", "technique_scope": "not_applicable"})
                outcome_state = _submit_round_and_check(driver, checkbox_iframe)
                succeeded = outcome_state == "success"
            else:
                criterion_type = _infer_canvas_criterion_type(prompt)
                rounds_used = 0
                outcome_state = "retry"
                css_points: list[tuple[float, float]] = []

                # Loop de retentativa (achado ao vivo em 2026-11-04, ver
                # `_submit_round_and_check`): hCaptcha reapresenta o mesmo
                # tipo de desafio com conteúdo regenerado em vez de rejeitar
                # na hora -- sem isto, a tentativa desistia numa única rodada.
                #
                # Achado ao vivo em 2026-11-04 (investigação de um sub-agente,
                # "elementos idênticos" nunca clicado e "laços fechados"
                # marcando errado): "reapresenta o mesmo tipo" acima está
                # incorreto -- o regenerar-ao-submeter-errado troca o TIPO de
                # desafio inteiro, não só o conteúdo (confirmado inspecionando
                # as imagens reais salvas: uma tentativa rotulada
                # "digit_membership" na 2ª/3ª rodada mostrava, de fato, um
                # desafio de "laços fechados" ou "elementos idênticos" na
                # tela). `prompt`/`criterion_type` lidos só uma vez antes do
                # loop ficavam obsoletos a partir da 2ª rodada, aplicando o
                # critério errado a um desafio diferente -- por isso relê o
                # prompt e reinfere o tipo a cada rodada.
                while outcome_state == "retry" and rounds_used < HCAPTCHA_CANVAS_MAX_ROUNDS:
                    rounds_used += 1
                    prompt = driver.find_element(By.CSS_SELECTOR, ".prompt-text").text
                    criterion_type = _infer_canvas_criterion_type(prompt)
                    canvas = driver.find_element(By.CSS_SELECTOR, "canvas")
                    canvas_wh = (canvas.size["width"], canvas.size["height"])

                    if criterion_type == "icon_outlier":
                        # "Ícone diferente" é animado (ver docstring de
                        # `attacks.temporal_canvas_solver`): uma única
                        # captura pode nem ter os dois ícones certos visíveis
                        # ao mesmo tempo -- rajada de frames em vez de um só.
                        frames, native_scale = _capture_canvas_burst(driver, canvas)
                        native_screenshot = cv2.imencode(".png", frames[-1])[1].tobytes()
                        point = solve_icon_outlier_temporal(frames)
                        native_points = [point] if point else []
                    elif criterion_type == "digit_membership":
                        # Mesmo achado, 2026-11-04 (ver
                        # `attacks.classical_canvas_solver.solve_digit_membership_temporal`):
                        # o dígito oculto por listras também deriva de
                        # posição/escala ao longo do tempo.
                        frames, native_scale = _capture_canvas_burst(driver, canvas)
                        native_screenshot = cv2.imencode(".png", frames[-1])[1].tobytes()
                        point = solve_digit_membership_temporal(frames, prompt)
                        native_points = [point] if point else []
                    else:
                        native_screenshot, native_scale = _canvas_native_screenshot(driver, canvas)
                        image = cv2.imdecode(
                            np.frombuffer(native_screenshot, dtype=np.uint8), cv2.IMREAD_COLOR
                        )
                        if criterion_type == "closed_loop":
                            native_points = solve_closed_loop_cnn(image)
                        elif criterion_type == "identical_elements":
                            native_points = solve_identical_elements_classical(image)
                        else:
                            # Tipo de desafio canvas ainda não catalogado (ver
                            # achado de 2026-11-04 em
                            # `_infer_canvas_criterion_type`) -- sem solver,
                            # não adianta tentar de novo numa rodada regenerada.
                            native_points = []

                    css_points = [(x / native_scale, y / native_scale) for x, y in native_points]
                    for css_point in css_points:
                        click_canvas_point(driver, canvas, css_point, canvas_wh)
                        time.sleep(0.3)

                    outcome_state = _submit_round_and_check(driver, checkbox_iframe)
                    if criterion_type is None:
                        break

                succeeded = outcome_state == "success"
                extra.update(
                    {
                        "challenge_type": "canvas_points",
                        "prompt": prompt,
                        "criterion_type": criterion_type,
                        "points": css_points,
                        "rounds_used": rounds_used,
                    }
                )
                if criterion_type is None:
                    extra["technique_scope"] = "not_applicable"

        if extra.get("challenge_type") == "canvas_points" and native_screenshot is not None:
            save_attempt_capture(
                target="hcaptcha",
                technique="combined",
                screenshot_png=native_screenshot,
                outcome="success" if succeeded else "failure",
                extra=extra,
            )

        return {
            "outcome": "success" if succeeded else "failure",
            "sub_challenges": rounds_used,
            "extra": extra,
        }
    finally:
        driver.quit()


def turnstile_behavioral_attempt(
    sitekey: str = TURNSTILE_SITEKEY_ALWAYS_PASS,
    headless: bool = True,
    settle_seconds: float = 6.0,
) -> dict:
    """Mede o resultado (pass/bloqueio/desafio) de um widget Cloudflare Turnstile real.

    Fecha o gap documentado desde o início do projeto: diferente do
    reCAPTCHA/hCaptcha, a Cloudflare não mantém uma demo oficial full-page
    (ver `config/targets.yaml`). Por isso esta função serve uma página local
    mínima (`harness.turnstile_test_server.TurnstileTestServer`) embutindo o
    script oficial do widget com uma *sitekey de teste* publicada pela
    própria Cloudflare — funciona em qualquer origem, sem precisar de conta/
    domínio próprios.

    **Esta função não "resolve" nada** (coerente com o desenho original de
    `attacks/turnstile_behavioral.py`): o Turnstile raramente mostra um
    desafio visual a tráfego legítimo, então a técnica de ataque relevante
    aqui é medir a taxa de pass/desafio/bloqueio sob perfis de evasão
    diferentes, não resolver um puzzle.

    **Detecção via callbacks JS oficiais, não inspeção de DOM**: o widget
    renderiza sua UI (texto, checkbox, logo) sem nenhum `<iframe>` nem
    elemento acessível via `querySelectorAll`/`innerHTML` — confirmado ao
    vivo em 2026-11-02 testando `element.shadowRoot` (sempre `null`) em
    todos os elementos da página. Consistente com **Shadow DOM fechado**
    (técnica legítima anti-adulteração, não um bug daqui — um shadow root
    "closed" é inacessível via JS externo por desenho do navegador). Por
    isso a página de teste registra `data-callback`/`data-error-callback`
    (API oficial do Turnstile) em vez de tentar encontrar elementos —
    verificado ao vivo que os dois disparam corretamente antes de escrever
    esta função (ver `harness/turnstile_test_server.py`).

    Mapeamento de outcome (`experiments.metrics.VALID_OUTCOMES`): token
    emitido (`data-callback` disparou) -> `"success"`; erro reportado
    (`data-error-callback` disparou) -> `"blocked"` (valor dedicado do
    enum, mais preciso que `"failure"` genérico); nenhum dos dois depois de
    `settle_seconds` -> `"failure"` com `extra["widget_state"] =
    "interactive_challenge_pending"` (um desafio interativo real apareceu —
    ver sitekey `TURNSTILE_SITEKEY_FORCE_INTERACTIVE` — e esta função
    deliberadamente não tenta resolvê-lo, mesma filosofia de
    `*_baseline_attempt` nos outros alvos: mede o que acontece sem atacar).

    **Validado ao vivo em 2026-11-02 contra as 3 sitekeys de teste**:
    `sempre_passa` -> `success` com token `"XXXX.DUMMY.TOKEN.XXXX"`;
    `sempre_bloqueia` -> `blocked` com código de erro `"600010"`;
    `sempre_força_desafio` -> nenhum callback dispara (desafio interativo
    visível, não resolvido).

    **Limitação importante**: sitekeys de teste têm comportamento FIXO —
    validam que o pipeline de coleta/medição funciona de verdade (objetivo
    desta função), não medem a robustez real do Turnstile, que reage a
    sinais comportamentais genuínos do navegador. Medir robustez real
    exige uma sitekey Cloudflare própria do aluno em modo Managed (passo
    que só o aluno pode fazer, documentado em `config/targets.yaml`) — essa
    função já aceita qualquer `sitekey`, então o único passo que falta,
    quando o aluno tiver uma sitekey real, é trocar o valor do parâmetro.
    """
    with TurnstileTestServer(sitekey) as url:
        driver = build_driver(BrowserConfig(headless=headless))
        try:
            driver.get(url)
            time.sleep(settle_seconds)
            result = driver.execute_script("return window.__turnstileResult;")
        finally:
            driver.quit()

    token = result.get("success")
    error_code = result.get("error")

    if token:
        return {
            "outcome": "success",
            "sub_challenges": 0,
            "extra": {"sitekey": sitekey, "token": token},
        }
    if error_code:
        return {
            "outcome": "blocked",
            "sub_challenges": 0,
            "extra": {"sitekey": sitekey, "error_code": error_code},
        }
    return {
        "outcome": "failure",
        "sub_challenges": 1,
        "extra": {"sitekey": sitekey, "widget_state": "interactive_challenge_pending"},
    }
