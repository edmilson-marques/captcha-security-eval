"""Travas globais da suíte.

A monografia afirma, na Seção "Testes unitários e análise comparativa", que
"nenhuma chamada paga ocorre ao rodar a suíte". Até aqui isso era só
convenção: `llm_vision_solver._client()` devolve `OpenAI()` por padrão, o
`.env` do projeto tem uma `OPENAI_API_KEY` real, e cada teste precisava
lembrar de injetar `client=MagicMock()`. Um teste novo que esquecesse o
mock gastaria dinheiro de verdade, em silêncio e sem falhar.

A fixture abaixo transforma a convenção em garantia: instanciar o cliente
real durante a suíte vira erro de teste, não uma fatura.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _block_real_openai_client(monkeypatch):
    """Faz `OpenAI()` explodir dentro da suíte — injete `client=MagicMock()`."""

    def _explode(*args, **kwargs):
        raise AssertionError(
            "Tentativa de instanciar o cliente real da OpenAI durante os testes. "
            "Passe `client=MagicMock()` para a função sob teste."
        )

    monkeypatch.setattr("attacks.llm_vision_solver.OpenAI", _explode)


@pytest.fixture(autouse=True)
def _isolate_proxy_env(monkeypatch):
    """Testes não podem herdar proxy/engine do ambiente real.

    O `webdriver_manager` auto-carrega o `.env` do projeto no import, o que
    injeta `CAPTCHA_EVAL_PROXY` (apontando para o forwarder local) no ambiente
    da suíte. Sem isolar, os testes de fingerprint tentariam geoip por um
    proxy que pode não estar no ar e falhariam por motivo externo ao que
    testam. Cada teste que precisa de proxy o define explicitamente.
    """
    for var in ("CAPTCHA_EVAL_PROXY", "DATAIMPULSE_UPSTREAM", "CAPTCHA_EVAL_ENGINE"):
        monkeypatch.delenv(var, raising=False)
