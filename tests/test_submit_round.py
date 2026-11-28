"""Testes de `_submit_round_and_check` — o código que carimba o resultado real.

Essa função decide, depois de cada submit no hCaptcha, se a tentativa foi
`"success"`, `"rejected"` (widget fechou de vez) ou `"retry"` (mesmo tipo de
desafio reapresentado com conteúdo novo). É dela que sai o `outcome` gravado
em `data/results/hcaptcha/*.jsonl` — ou seja, toda taxa de sucesso do
hCaptcha citada na monografia passa por aqui, e até 2026-11-04 o código
tratava "ainda não aceito" como falha definitiva, sem tentar a rodada
regenerada (ver docstring da função).

Além do valor de retorno, os testes fixam **onde o driver fica posicionado**
ao sair: em `"retry"` ele precisa estar dentro do `challenge_iframe`, pronto
para resolver a rodada seguinte; em `"success"`/`"rejected"` precisa estar em
`default_content`. Se esse contrato quebrar, a rodada seguinte é resolvida
contra o frame errado — falha silenciosa, não exceção.

O driver é um dublê: a função não depende de browser nenhum, só do contrato
`find_element`/`find_elements`/`switch_to`. `WebDriverWait` é substituído
porque o objetivo é testar a ramificação, não a espera do Selenium.
"""

from __future__ import annotations

import pytest
from selenium.common.exceptions import TimeoutException

from experiments import live

CHECKBOX_IFRAME = "<checkbox-iframe>"
CHALLENGE_IFRAME = "<challenge-iframe>"


class FakeElement:
    def __init__(self, attributes: dict | None = None):
        self._attributes = attributes or {}
        self.clicked = False

    def click(self):
        self.clicked = True

    def get_attribute(self, name):
        return self._attributes.get(name)


class FakeSwitchTo:
    def __init__(self, trilha: list[str]):
        self._trilha = trilha

    def default_content(self):
        self._trilha.append("default_content")

    def frame(self, alvo):
        self._trilha.append(f"frame:{alvo}")


class FakeDriver:
    """Driver mínimo: responde só os seletores que a função sob teste usa."""

    def __init__(self, *, aria_checked: str, tem_challenge_container: bool = True):
        self.trilha: list[str] = []
        self.switch_to = FakeSwitchTo(self.trilha)
        self.submit = FakeElement()
        self._checkbox = FakeElement({"aria-checked": aria_checked})
        self._tem_container = tem_challenge_container

    def find_element(self, by, selector):
        if selector == ".button-submit":
            return self.submit
        if selector == "#checkbox":
            return self._checkbox
        raise AssertionError(f"seletor inesperado em find_element: {selector}")

    def find_elements(self, by, selector):
        if selector == ".challenge-container":
            return [FakeElement()] if self._tem_container else []
        raise AssertionError(f"seletor inesperado em find_elements: {selector}")

    @property
    def posicao_final(self) -> str:
        return self.trilha[-1]


@pytest.fixture(autouse=True)
def _sem_espera(monkeypatch):
    """A função dorme 2s fixos após o submit; irrelevante para a ramificação."""
    monkeypatch.setattr(live.time, "sleep", lambda _: None)


def _fixar_wait(monkeypatch, *, encontra_iframe: bool):
    """Substitui `WebDriverWait` por um dublê que acha ou estoura na hora."""

    class _Wait:
        def __init__(self, driver, timeout):
            pass

        def until(self, _condicao):
            if not encontra_iframe:
                raise TimeoutException("nenhum challenge_iframe visível")
            return CHALLENGE_IFRAME

    monkeypatch.setattr(live, "WebDriverWait", _Wait)


def test_success_quando_checkbox_fica_marcado(monkeypatch):
    _fixar_wait(monkeypatch, encontra_iframe=False)
    driver = FakeDriver(aria_checked="true")

    assert live._submit_round_and_check(driver, CHECKBOX_IFRAME) == "success"
    assert driver.submit.clicked, "o submit precisa ter sido clicado"
    assert driver.posicao_final == "default_content"


def test_rejected_quando_widget_fecha_sem_novo_desafio(monkeypatch):
    """Sem `challenge_iframe` visível = rejeição real, não rodada nova."""
    _fixar_wait(monkeypatch, encontra_iframe=False)
    driver = FakeDriver(aria_checked="false")

    assert live._submit_round_and_check(driver, CHECKBOX_IFRAME) == "rejected"
    assert driver.posicao_final == "default_content"


def test_rejected_quando_iframe_existe_mas_esta_vazio(monkeypatch):
    """Iframe visível sem `.challenge-container` também é rejeição."""
    _fixar_wait(monkeypatch, encontra_iframe=True)
    driver = FakeDriver(aria_checked="false", tem_challenge_container=False)

    assert live._submit_round_and_check(driver, CHECKBOX_IFRAME) == "rejected"
    assert driver.posicao_final == "default_content", (
        "precisa voltar pro topo antes de devolver rejected"
    )


def test_retry_deixa_o_driver_dentro_do_challenge_iframe(monkeypatch):
    """Achado de 2026-11-04: resposta errada reapresenta o desafio regenerado."""
    _fixar_wait(monkeypatch, encontra_iframe=True)
    driver = FakeDriver(aria_checked="false", tem_challenge_container=True)

    assert live._submit_round_and_check(driver, CHECKBOX_IFRAME) == "retry"
    assert driver.posicao_final == f"frame:{CHALLENGE_IFRAME}", (
        "em retry o driver fica dentro do challenge_iframe pra resolver a próxima rodada"
    )


def test_checkbox_e_conferido_dentro_do_iframe_do_checkbox(monkeypatch):
    """O `aria-checked` só existe dentro do iframe do checkbox, não no topo."""
    _fixar_wait(monkeypatch, encontra_iframe=False)
    driver = FakeDriver(aria_checked="true")

    live._submit_round_and_check(driver, CHECKBOX_IFRAME)

    assert f"frame:{CHECKBOX_IFRAME}" in driver.trilha
    assert driver.trilha.index("default_content") < driver.trilha.index(f"frame:{CHECKBOX_IFRAME}")
