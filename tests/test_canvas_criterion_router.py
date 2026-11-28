"""Testes do roteador de tipo de desafio do hCaptcha (`_infer_canvas_criterion_type`).

Essa função decide qual solver recebe cada desafio. Errar o roteamento não
levanta exceção: a tentativa roda até o fim, falha, e é contabilizada no
`.jsonl` sob o `criterion_type` errado — ou seja, um bug aqui corrompe as
taxas de sucesso por tipo publicadas na monografia, em silêncio.

Isso já aconteceu uma vez. O gatilho `"padrão"` roteava
"Coloque o item correto para completar o padrão" (um arrastar-e-soltar)
como `icon_outlier`; 3 de 6 tentativas de um lote ao vivo foram rotuladas
errado antes da correção de 2026-11-04. A docstring da função registra que
os números históricos de "ícone diferente" anteriores à correção não são
separáveis retroativamente.

Os casos abaixo não são inventados: são os **17 prompts distintos** que
aparecem de fato em `data/results/*/*.jsonl` (3.285 registros), com a
contagem de ocorrências ao lado. Fixá-los impede que a regressão volte e
documenta, em código executável, o repertório real do alvo.

Dois pares mostram por que um roteador por substring é frágil aqui: o
hCaptcha reescreve o mesmo desafio com redações diferentes
("laços"/"loops" fechados) e às vezes com três redações
("Identifique"/"Clique nos"/"Selecione os" animais que se movem).
"""

from __future__ import annotations

import pytest

from experiments.live import _infer_canvas_criterion_type

# (prompt observado ao vivo, criterion_type esperado, nº de ocorrências reais)
PROMPTS_REAIS = [
    ("Clique no ícone que é diferente", "icon_outlier", 296),
    ("Clique no número que pertence a este grupo: 789", "digit_membership", 165),
    ("Clique em todos os laços fechados", "closed_loop", 121),
    ("Arraste a forma correspondente para o lugar correto", None, 76),
    ("Arraste o elemento para o local onde se encaixa", None, 56),
    ("Por favor, clique nos elementos que são idênticos", "identical_elements", 55),
    ("Clique em todos os loops fechados", "closed_loop", 36),
    ("Identifique os animais que se movem como o exemplo", None, 11),
    ("Coloque o item correto para completar o padrão", None, 8),
    ("Clique na figura que quebra o padrão na grelha", "icon_outlier", 6),
    ("Selecione coisas que podem ser úteis aqui", None, 6),
    ("Clique nos animais que se movem como o exemplo", None, 5),
    ("Clique nas bebidas que podem ser quentes ou frias", None, 4),
    ("Toque nos itens que pode cozinhar e comer", None, 3),
    ("Encontre o objeto que leva para acampar", None, 3),
    ("Clique nos itens que pode comprar numa cafetaria", None, 2),
    ("Selecione os animais que se movem como o exemplo", None, 1),
]


@pytest.mark.parametrize(
    "prompt,esperado",
    [(p, e) for p, e, _ in PROMPTS_REAIS],
    ids=[p[:40] for p, _, _ in PROMPTS_REAIS],
)
def test_roteia_prompts_reais(prompt, esperado):
    assert _infer_canvas_criterion_type(prompt) == esperado


def test_regressao_2026_11_04_padrao_nao_vira_icon_outlier():
    """O 7º tipo (arrastar-e-soltar) não pode voltar a ser `icon_outlier`.

    "padrão" sozinho não é gatilho; só "quebra o padrão" é.
    """
    assert _infer_canvas_criterion_type("Coloque o item correto para completar o padrão") is None
    assert _infer_canvas_criterion_type("Clique na figura que quebra o padrão") == "icon_outlier"


def test_grupo_nao_sequestra_prompt_de_icone_diferente():
    """Caso sintético: "grupo" não pode vencer "diferente" na cascata.

    Não é um prompt observado — é a mesma classe de bug do gatilho "padrão",
    encontrada por inspeção da ordem dos `if`. Com o gatilho largo `"grupo"`
    ativo, este prompt retornava `digit_membership`.
    """
    assert (
        _infer_canvas_criterion_type("Clique no ícone que é diferente do grupo") == "icon_outlier"
    )


def test_variacoes_de_redacao_do_mesmo_tipo_convergem():
    """O alvo reescreve o mesmo desafio; redações equivalentes devem coincidir."""
    assert _infer_canvas_criterion_type("Clique em todos os laços fechados") == (
        _infer_canvas_criterion_type("Clique em todos os loops fechados")
    )
    animais = {
        _infer_canvas_criterion_type("Identifique os animais que se movem como o exemplo"),
        _infer_canvas_criterion_type("Clique nos animais que se movem como o exemplo"),
        _infer_canvas_criterion_type("Selecione os animais que se movem como o exemplo"),
    }
    assert animais == {None}, "as três redações do mesmo tipo devem rotear igual"


def test_prompt_desconhecido_cai_no_generico():
    """Fora de catálogo tem de virar `None` (prompt genérico), nunca um palpite."""
    assert _infer_canvas_criterion_type("Instrução nunca vista antes") is None
    assert _infer_canvas_criterion_type("") is None
