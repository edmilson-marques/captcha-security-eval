"""Fábrica de WebDriver Selenium usada pelos coletores (Atividade 1).

Desde 2026-11-27 o harness usa o **Camoufox** (fork do Firefox com
anti-detecção aplicada no nível do binário C++) no lugar do Chrome/Chromium,
dirigido pelo mesmo Selenium de sempre via geckodriver. Ver `build_driver`
para o motivo e `_camoufox_launch_options` para como a configuração do
Camoufox é traduzida para opções do Selenium.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from camoufox import launch_options
from selenium import webdriver
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.firefox.service import Service
from webdriver_manager.firefox import GeckoDriverManager

# Variável de ambiente com a URL completa do proxy autorizado, no formato
# `http://usuario:senha@host:porta`. Fica fora do código e fora do git por ser
# credencial — ver `_proxy_from_env`.
PROXY_ENV_VAR = "CAPTCHA_EVAL_PROXY"

# Engine de browser: "camoufox" (padrão) ou "chrome". Via ambiente para o
# campaign runner alternar entre lotes sem mudar a assinatura das funções de
# ataque. "chrome" existe só para o experimento comparativo Camoufox×Chrome.
ENGINE_ENV_VAR = "CAPTCHA_EVAL_ENGINE"

# Fingerprints fixos ("perfis") ficam aqui, um JSON por perfil. Permite um
# fingerprint reprodutível entre tentativas (ver `fingerprint_profile`).
FINGERPRINTS_DIR = Path(__file__).resolve().parents[2] / "data" / "fingerprints"


@dataclass
class BrowserConfig:
    headless: bool = True
    window_size: tuple[int, int] = (1366, 900)
    user_agent: str | None = None
    implicit_wait_seconds: int = 5
    fingerprint_os: str = "windows"
    proxy: str | None = None
    engine: str | None = None  # None -> lê CAPTCHA_EVAL_ENGINE (default "camoufox")
    # Idioma apresentado. Default pt-BR para casar com o fuso do host (BR) e com
    # o proxy DataImpulse (__cr.br) — sem isto o Camoufox cai em en-US, uma
    # incoerência (máquina no fuso de São Paulo "falando" inglês).
    locale: str = "pt-BR"
    # Nome de um perfil de fingerprint fixo. None -> fingerprint novo a cada
    # launch (bom p/ evasão, ruim p/ reprodutibilidade de experimento). Com um
    # nome, o 1º launch gera e salva o fingerprint; os seguintes reusam o mesmo.
    fingerprint_profile: str | None = None


def _proxy_from_env() -> str | None:
    """URL do proxy autorizado vinda do ambiente, se houver."""
    return os.environ.get(PROXY_ENV_VAR) or None


def _parse_proxy(url: str) -> dict[str, str]:
    """Converte `http://usuario:senha@host:porta` no dict que o Camoufox espera.

    Credencial vai em campos próprios (`username`/`password`), nunca embutida
    no `server` — o Firefox não autentica proxy por userinfo na URL, ele exige
    os campos separados.

    **Diretriz ética do projeto** (ver `evasion/proxy_rotation.py`): só proxy
    contratado/autorizado pelo próprio autor. Esta função não valida isso —
    é responsabilidade de quem configura a variável de ambiente.
    """
    partes = urlsplit(url)
    if not partes.hostname or not partes.port:
        raise ValueError(f"Proxy inválido: {url!r}. Esperado 'esquema://usuario:senha@host:porta'.")

    servidor = f"{partes.scheme or 'http'}://{partes.hostname}:{partes.port}"
    proxy: dict[str, str] = {"server": servidor}
    if partes.username:
        proxy["username"] = partes.username
    if partes.password:
        proxy["password"] = partes.password
    return proxy


def _proxy_prefs(proxy: dict[str, str] | None) -> dict[str, Any]:
    """Traduz o dict de proxy do Camoufox em preferências de rede do Firefox.

    **Por que isto é necessário** (bug pego por teste de vazamento em
    2026-11-28): o `proxy` devolvido por `launch_options` é consumido pelo
    *launcher do Playwright*. No caminho Selenium o Playwright não existe, então
    sem traduzir para `network.proxy.*` o browser ignora o proxy e sai pelo IP
    real — enquanto o `geoip` já ajustou timezone/locale para o IP do proxy,
    produzindo fingerprint incoerente E vazando o IP verdadeiro.

    `socks_remote_dns=true` fecha o vazamento de DNS: sem ele, a resolução de
    nome sai pela rede local mesmo com o tráfego indo pelo proxy.

    Proxy HTTP com autenticação (ex. DataImpulse) não é coberto: o Firefox não
    aceita usuário/senha de proxy por preferência — exigiria extensão ou
    responder ao diálogo de credencial. Para SOCKS5 sem auth (Tor) funciona
    direto. Levanta `NotImplementedError` no caso não suportado, em vez de
    vazar silenciosamente.
    """
    if not proxy:
        return {}

    partes = urlsplit(proxy["server"])
    host, porta, esquema = partes.hostname, partes.port, (partes.scheme or "http").lower()

    if esquema.startswith("socks"):
        return {
            "network.proxy.type": 1,
            "network.proxy.socks": host,
            "network.proxy.socks_port": porta,
            "network.proxy.socks_version": 4 if esquema == "socks4" else 5,
            "network.proxy.socks_remote_dns": True,
        }

    if proxy.get("username"):
        raise NotImplementedError(
            "Proxy HTTP com autenticação não é suportado no caminho Selenium "
            "(o Firefox não aceita credencial de proxy por preferência). Use um "
            "endpoint SOCKS5, ou um proxy HTTP sem auth, ou autentique por IP."
        )
    return {
        "network.proxy.type": 1,
        "network.proxy.http": host,
        "network.proxy.http_port": porta,
        "network.proxy.ssl": host,
        "network.proxy.ssl_port": porta,
        "network.proxy.share_proxy_settings": True,
    }


def _fingerprint_path(profile: str) -> Path:
    return FINGERPRINTS_DIR / f"{profile}.json"


def _camou_config_from_opts(opts: dict[str, Any]) -> dict[str, Any]:
    """Extrai o dict de fingerprint (CAMOU_CONFIG) de um resultado de launch_options."""
    blob = "".join(
        v for k, v in sorted((opts.get("env") or {}).items()) if k.startswith("CAMOU_CONFIG")
    )
    return json.loads(blob) if blob else {}


def _load_pinned_fingerprint(profile: str | None) -> dict[str, Any] | None:
    """Fingerprint salvo do perfil, ou None se o perfil é novo/ausente."""
    if not profile:
        return None
    path = _fingerprint_path(profile)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _camoufox_launch_options(config: BrowserConfig) -> dict[str, Any]:
    """Pede ao Camoufox o conjunto de opções de lançamento para `config`.

    Devolve o dict cru do Camoufox (`executable_path`, `args`, `env`,
    `firefox_user_prefs`, `headless`). Isolado em função própria para poder
    ser inspecionado nos testes sem subir browser nenhum.

    `disable_coop=True` não é cosmético: desliga a Cross-Origin-Opener-Policy,
    sem a qual elementos dentro de iframes cross-origin — exatamente o caso
    do checkbox do reCAPTCHA, do hCaptcha e do Turnstile — não podem ser
    clicados. Todo este projeto clica dentro desses iframes.

    `locale` (default pt-BR) casa o idioma com o fuso do host/IP do proxy.
    `fingerprint_profile`, quando definido, FIXA o fingerprint: o 1º launch
    gera e salva o CAMOU_CONFIG em `data/fingerprints/<perfil>.json`; os
    seguintes o reusam (identidade reprodutível entre tentativas — essencial
    para atribuir um resultado a um fingerprint, em vez de re-sortear a cada
    tentativa). Verificado por round-trip: passar o config salvo de volta
    reproduz UA/tela/WebGL/cores idênticos.
    """
    camoufox_config: dict[str, Any] = {}

    pinned = _load_pinned_fingerprint(config.fingerprint_profile)
    if pinned:
        camoufox_config.update(pinned)
    if config.user_agent:
        # Override explícito continua funcionando, mas é desencorajado: o
        # Camoufox gera um fingerprint *coerente* (UA + telas + fontes +
        # WebGL + timezone casando entre si), e fixar só o UA recria
        # justamente a inconsistência que o harness tinha com o Chrome.
        camoufox_config["navigator.userAgent"] = config.user_agent

    proxy_url = config.proxy or _proxy_from_env()
    proxy = _parse_proxy(proxy_url) if proxy_url else None

    opts = launch_options(
        headless=config.headless,
        os=config.fingerprint_os,
        window=config.window_size,
        disable_coop=True,
        locale=config.locale,
        config=camoufox_config or None,
        proxy=proxy,
        # Casa timezone/locale/geolocalização com o IP de saída do proxy. Sem
        # isso, um IP residencial brasileiro com timezone do fingerprint
        # sorteado em outro continente é uma incoerência óbvia — exatamente o
        # tipo de erro (UA mobile + viewport desktop) que o harness já cometeu
        # na fase Chrome.
        geoip=bool(proxy),
        i_know_what_im_doing=True,
    )

    # Perfil novo: persiste o fingerprint gerado para os próximos launches reusarem.
    if config.fingerprint_profile and pinned is None:
        path = _fingerprint_path(config.fingerprint_profile)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_camou_config_from_opts(opts)), encoding="utf-8")

    return opts


def build_driver(config: BrowserConfig) -> webdriver.Firefox:
    """Cria um WebDriver Camoufox (Firefox) configurado conforme `config`.

    **Histórico — por que não é mais Chrome.** O achado ao vivo de
    2026-11-01 foi que o Chrome headless anuncia `"HeadlessChrome"`
    literalmente em `navigator.userAgent`; mascarar isso com um user-agent
    real do pool da Atividade 3 levou o reCAPTCHA de 0% a 75% de sucesso.
    Mas a conclusão da monografia registra um **segundo** vazamento, mais
    profundo e não corrigível por string: o Chrome headless responde
    `pointer: none`/`hover: none` em media queries de dispositivo de
    entrada. Esse sinal não depende de user-agent, não é mascarável por
    `--user-agent` e não é corrigível por comando de protocolo de depuração
    — foi confirmado neste próprio harness e ficou como limitação aberta,
    com suspeita de ter contribuído, em grau não quantificado, para o 0%
    histórico em clique-sobre-canvas do hCaptcha.

    O Camoufox resolve essa classe inteira de vazamento no lugar certo: as
    propriedades são falsificadas no código C++ do próprio navegador, antes
    de qualquer JavaScript rodar, em vez de remendadas por injeção de script
    (que é detectável) ou por flag de linha de comando (que não alcança
    media queries). Em troca, o fingerprint inteiro passa a ser gerado de
    forma coerente pelo Camoufox, o que torna `BrowserConfig.user_agent`
    desnecessário no caminho normal.

    **Por que Selenium e não Playwright.** O Camoufox é distribuído para
    Playwright, mas `camoufox.launch_options()` devolve um dict simples
    (`executable_path`, `args`, `env`, `firefox_user_prefs`) que mapeia
    direto em opções do Selenium Firefox — o fingerprint viaja pela variável
    de ambiente `CAMOU_CONFIG`, lida pelo binário, não pelo protocolo de
    automação. Isso mantém intactas as ~1000 linhas de código Selenium já
    escritas e validadas (`experiments/live.py`, os quatro coletores,
    `evasion/human_behavior.py`), que não usam nenhuma API exclusiva do
    Chrome. Migrar para Playwright seria reescrever tudo isso sem ganho de
    evasão — o anti-detect do Camoufox está no binário, não na camada de
    automação.

    O geckodriver vem do `webdriver-manager`, não do sistema: o pacote snap
    roda sob confinamento e não consegue executar o binário do Camoufox em
    `~/.cache/camoufox`.

    Se `engine` (ou `CAPTCHA_EVAL_ENGINE`) for "chrome", delega a
    `_build_chrome_driver` — caminho mantido só para o experimento comparativo
    Camoufox×Chrome; o padrão é Camoufox.
    """
    engine = (config.engine or os.environ.get(ENGINE_ENV_VAR) or "camoufox").lower()
    if engine == "chrome":
        return _build_chrome_driver(config)

    opts = _camoufox_launch_options(config)

    options = Options()
    options.binary_location = str(opts["executable_path"])
    for arg in opts.get("args") or []:
        options.add_argument(arg)
    for pref, value in (opts.get("firefox_user_prefs") or {}).items():
        options.set_preference(pref, value)
    for pref, value in _proxy_prefs(opts.get("proxy")).items():
        options.set_preference(pref, value)
    if opts.get("headless"):
        options.add_argument("-headless")

    # O fingerprint do Camoufox chega ao binário por ambiente (`CAMOU_CONFIG`),
    # então o env precisa ser repassado ao processo do geckodriver, que é quem
    # dá spawn no Firefox. Popen exige str em todo valor.
    env = {**os.environ, **{k: str(v) for k, v in (opts.get("env") or {}).items()}}

    driver = webdriver.Firefox(
        service=Service(GeckoDriverManager().install(), env=env),
        options=options,
    )
    driver.implicitly_wait(config.implicit_wait_seconds)
    return driver


def _build_chrome_driver(config: BrowserConfig):
    """Driver Chrome com a mitigação de user-agent da fase pré-Camoufox.

    Reconstrói o comportamento original (ver histórico em `build_driver`):
    user-agent de desktop sorteado quando headless, para não vazar
    `"HeadlessChrome"`. Existe só para o experimento comparativo — o Chrome
    ainda vaza `pointer:none`/`hover:none`, que é justamente o que se quer
    contrastar contra o Camoufox sob o mesmo IP residencial.

    Proxy: aponta para o mesmo forwarder local sem-auth
    (`--proxy-server`), então o Chrome não precisa lidar com credencial —
    igual ao caminho Camoufox. Como o forwarder é HTTP/CONNECT, o Chrome
    tunela o hostname e o proxy resolve o DNS — não há resolução local a
    vazar.
    """
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.chrome.service import Service as ChromeService
    from webdriver_manager.chrome import ChromeDriverManager

    from evasion.user_agent_pool import DESKTOP_USER_AGENTS, random_user_agent

    options = ChromeOptions()
    if config.headless:
        options.add_argument("--headless=new")
    options.add_argument(f"--window-size={config.window_size[0]},{config.window_size[1]}")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    user_agent = config.user_agent
    if user_agent is None and config.headless:
        user_agent = random_user_agent(DESKTOP_USER_AGENTS)
    if user_agent:
        options.add_argument(f"--user-agent={user_agent}")

    proxy_url = config.proxy or _proxy_from_env()
    if proxy_url:
        proxy = _parse_proxy(proxy_url)
        if proxy.get("username"):
            raise NotImplementedError(
                "Proxy HTTP com auth não é suportado direto no Chrome via Selenium; "
                "use o forwarder local sem-auth (CAPTCHA_EVAL_PROXY=http://127.0.0.1:porta)."
            )
        options.add_argument(f"--proxy-server={proxy['server']}")

    driver = webdriver.Chrome(
        service=ChromeService(ChromeDriverManager().install()), options=options
    )
    driver.implicitly_wait(config.implicit_wait_seconds)
    return driver
