"""Testes de regressão do fingerprint do harness (`harness.browser`).

O achado metodológico nº 1 da monografia é que um vazamento de fingerprint
do próprio harness mascarava a robustez real do alvo: o Chrome headless
anunciava `"HeadlessChrome"` em `navigator.userAgent`, e corrigir isso levou
o reCAPTCHA de 0% a 75% de sucesso. Esse achado nunca teve teste de
regressão — o grep por "HeadlessChrome" em `tests/` não dava nada.

Desde a migração para o Camoufox (2026-11-27) o risco mudou de forma, mas
não sumiu: agora o fingerprint viaja por variáveis de ambiente `CAMOU_*`
lidas pelo binário. Se esse env for descartado no caminho até o geckodriver,
o Camoufox degrada **silenciosamente** para um Firefox comum — sem erro, sem
exceção, só com o anti-detect desligado e as taxas de sucesso contaminadas
de novo. É exatamente a mesma classe de falha do achado original, e é o que
os testes abaixo trancam.

Nada aqui sobe browser: as opções de lançamento são inspecionadas como dados.
"""

from __future__ import annotations

import os

import pytest

from harness import browser as browser_mod
from harness.browser import (
    PROXY_ENV_VAR,
    BrowserConfig,
    _camoufox_launch_options,
    _parse_proxy,
    _proxy_from_env,
    build_driver,
)


def _camoufox_disponivel() -> bool:
    """O binário do Camoufox é um download grande; a suíte não depende dele."""
    # A sonda roda no import e não precisa de proxy; sem isolar o ambiente, um
    # CAPTCHA_EVAL_PROXY malformado derrubaria a coleta da suíte inteira.
    anterior = os.environ.pop(PROXY_ENV_VAR, None)
    try:
        _camoufox_launch_options(BrowserConfig())
    except FileNotFoundError:
        # pkgman levanta FileNotFoundError("Please run `camoufox fetch`").
        # Qualquer outra exceção é problema real e deve estourar, não virar skip.
        return False
    finally:
        if anterior is not None:
            os.environ[PROXY_ENV_VAR] = anterior
    return True


precisa_do_binario = pytest.mark.skipif(
    not _camoufox_disponivel(),
    reason="binário do Camoufox não baixado (`python -m camoufox fetch`)",
)


# --------------------------------------------------------------------------
# Opções reais do Camoufox (exigem o binário)
# --------------------------------------------------------------------------


@precisa_do_binario
def test_nenhuma_opcao_vaza_marcador_de_headless():
    """O achado nº 1: nenhum marcador de automação headless pode escapar."""
    opts = _camoufox_launch_options(BrowserConfig(headless=True))
    superficie = " ".join(
        [
            str(opts.get("executable_path", "")),
            " ".join(opts.get("args") or []),
            " ".join(f"{k}={v}" for k, v in (opts.get("firefox_user_prefs") or {}).items()),
            " ".join(f"{k}={v}" for k, v in (opts.get("env") or {}).items()),
        ]
    )
    assert "HeadlessChrome" not in superficie
    assert "headlesschrome" not in superficie.lower()


@precisa_do_binario
def test_fingerprint_viaja_por_variavel_de_ambiente():
    """Sem `CAMOU_*` no env, o Camoufox vira um Firefox comum, em silêncio."""
    opts = _camoufox_launch_options(BrowserConfig())
    chaves_camou = [k for k in (opts.get("env") or {}) if k.startswith("CAMOU_")]
    assert chaves_camou, "o env de lançamento precisa carregar a config do Camoufox"


@precisa_do_binario
def test_coop_desligada_para_permitir_clique_em_iframe_cross_origin():
    """Com COOP ligada, o checkbox do reCAPTCHA/hCaptcha/Turnstile não é clicável."""
    opts = _camoufox_launch_options(BrowserConfig())
    prefs = opts.get("firefox_user_prefs") or {}
    assert prefs.get("browser.tabs.remote.useCrossOriginOpenerPolicy") is False


@precisa_do_binario
@pytest.mark.parametrize("headless", [True, False])
def test_headless_reflete_a_configuracao(headless):
    opts = _camoufox_launch_options(BrowserConfig(headless=headless))
    assert bool(opts.get("headless")) is headless


# --------------------------------------------------------------------------
# Fiação até o Selenium (hermético — dispensa o binário)
# --------------------------------------------------------------------------

OPCOES_FALSAS = {
    "executable_path": "/fake/camoufox/camoufox-bin",
    "args": ["--no-remote"],
    "env": {"CAMOU_CONFIG_1": '{"navigator.userAgent":"x"}', "NUM": 3},
    "firefox_user_prefs": {"browser.tabs.remote.useCrossOriginOpenerPolicy": False},
    "headless": True,
}


@pytest.fixture
def selenium_dublado(monkeypatch):
    """Intercepta o que `build_driver` entrega ao Selenium."""
    capturado = {}

    class _Service:
        def __init__(self, caminho, env=None):
            capturado["service_env"] = env

    class _Firefox:
        def __init__(self, service=None, options=None):
            capturado["options"] = options

        def implicitly_wait(self, _segundos):
            pass

    class _Gecko:
        def install(self):
            return "/fake/geckodriver"

    monkeypatch.setattr(browser_mod, "_camoufox_launch_options", lambda _c: dict(OPCOES_FALSAS))
    monkeypatch.setattr(browser_mod, "Service", _Service)
    monkeypatch.setattr(browser_mod, "GeckoDriverManager", _Gecko)
    monkeypatch.setattr(browser_mod.webdriver, "Firefox", _Firefox)
    return capturado


def test_env_do_camoufox_chega_ao_processo_do_geckodriver(selenium_dublado):
    """Quem dá spawn no Firefox é o geckodriver — o env precisa chegar nele."""
    build_driver(BrowserConfig())

    env = selenium_dublado["service_env"]
    assert env["CAMOU_CONFIG_1"] == '{"navigator.userAgent":"x"}'
    assert env["NUM"] == "3", "Popen exige str em todo valor de env"
    assert "PATH" in env, "o env do processo precisa ser preservado, não substituído"


def test_binario_e_argumentos_do_camoufox_sao_repassados(selenium_dublado):
    build_driver(BrowserConfig())

    options = selenium_dublado["options"]
    assert options.binary_location == "/fake/camoufox/camoufox-bin"
    assert "--no-remote" in options.arguments
    assert "-headless" in options.arguments, "Firefox usa `-headless`, não `--headless=new`"


def test_sem_headless_nao_passa_a_flag(selenium_dublado, monkeypatch):
    monkeypatch.setattr(
        browser_mod,
        "_camoufox_launch_options",
        lambda _c: {**OPCOES_FALSAS, "headless": False},
    )
    build_driver(BrowserConfig(headless=False))

    assert "-headless" not in selenium_dublado["options"].arguments


# --------------------------------------------------------------------------
# Proxy autorizado (credencial via ambiente, nunca no código)
# --------------------------------------------------------------------------


def test_proxy_separa_credencial_do_servidor():
    """O Firefox não autentica proxy por userinfo na URL; exige campos separados."""
    p = _parse_proxy("http://usuario:senha@gw.exemplo.com:823")

    assert p == {
        "server": "http://gw.exemplo.com:823",
        "username": "usuario",
        "password": "senha",
    }
    assert "usuario" not in p["server"], "credencial não pode vazar no campo server"
    assert "senha" not in p["server"]


def test_proxy_sem_credencial_e_aceito():
    assert _parse_proxy("http://gw.exemplo.com:823") == {"server": "http://gw.exemplo.com:823"}


@pytest.mark.parametrize("ruim", ["", "gw.exemplo.com", "http://gw.exemplo.com", "lixo"])
def test_proxy_malformado_falha_alto(ruim):
    """Erro de configuração tem de estourar, não virar lote sem proxy em silêncio."""
    with pytest.raises(ValueError):
        _parse_proxy(ruim)


def test_proxy_vem_do_ambiente_sem_tocar_nos_call_sites(monkeypatch):
    """`CAPTCHA_EVAL_PROXY` é o ponto de integração: nenhum chamador muda."""
    monkeypatch.setenv(PROXY_ENV_VAR, "http://u:p@gw.exemplo.com:823")
    assert _proxy_from_env() == "http://u:p@gw.exemplo.com:823"

    monkeypatch.delenv(PROXY_ENV_VAR, raising=False)
    assert _proxy_from_env() is None


def test_config_explicita_tem_precedencia_sobre_o_ambiente(monkeypatch):
    monkeypatch.setenv(PROXY_ENV_VAR, "http://ambiente:x@gw.ambiente.com:1")
    capturado = {}

    def _espiao(**kwargs):
        capturado.update(kwargs)
        return dict(OPCOES_FALSAS)

    monkeypatch.setattr(browser_mod, "launch_options", _espiao)
    _camoufox_launch_options(BrowserConfig(proxy="http://explicito:y@gw.explicito.com:2"))

    assert capturado["proxy"]["server"] == "http://gw.explicito.com:2"
    assert capturado["geoip"] is True, "com proxy, timezone/locale devem seguir o IP de saída"


def test_sem_proxy_nao_liga_geoip(monkeypatch):
    monkeypatch.delenv(PROXY_ENV_VAR, raising=False)
    capturado = {}

    def _espiao(**kwargs):
        capturado.update(kwargs)
        return dict(OPCOES_FALSAS)

    monkeypatch.setattr(browser_mod, "launch_options", _espiao)
    _camoufox_launch_options(BrowserConfig())

    assert capturado["proxy"] is None
    assert capturado["geoip"] is False


# --------------------------------------------------------------------------
# Tradução do proxy para preferências de rede (caminho Selenium)
# --------------------------------------------------------------------------


def test_socks_vira_prefs_com_dns_remoto():
    """Regressão do vazamento de 2026-11-28: SOCKS tem de virar network.proxy.*."""
    prefs = browser_mod._proxy_prefs({"server": "socks5://127.0.0.1:9050"})
    assert prefs["network.proxy.type"] == 1
    assert prefs["network.proxy.socks"] == "127.0.0.1"
    assert prefs["network.proxy.socks_port"] == 9050
    assert prefs["network.proxy.socks_version"] == 5
    assert prefs["network.proxy.socks_remote_dns"] is True, "sem isto o DNS vaza pela rede local"


def test_sem_proxy_nao_gera_pref_de_rede():
    assert browser_mod._proxy_prefs(None) == {}


def test_http_proxy_com_auth_falha_alto_em_vez_de_vazar():
    """DataImpulse é HTTP com auth; Firefox não aceita credencial por pref."""
    with pytest.raises(NotImplementedError):
        browser_mod._proxy_prefs(
            {"server": "http://gw.exemplo.com:823", "username": "u", "password": "p"}
        )


def test_proxy_chega_as_prefs_do_firefox(monkeypatch):
    """Fiação ponta a ponta: o proxy do config precisa virar set_preference."""
    opts_com_proxy = {**OPCOES_FALSAS, "proxy": {"server": "socks5://127.0.0.1:9050"}}
    monkeypatch.setattr(browser_mod, "_camoufox_launch_options", lambda _c: dict(opts_com_proxy))
    capturado = {}

    class _Service:
        def __init__(self, caminho, env=None):
            pass

    class _Firefox:
        def __init__(self, service=None, options=None):
            capturado["prefs"] = dict(getattr(options, "_preferences", {}))

        def implicitly_wait(self, _s):
            pass

    class _Gecko:
        def install(self):
            return "/fake/geckodriver"

    monkeypatch.setattr(browser_mod, "Service", _Service)
    monkeypatch.setattr(browser_mod, "GeckoDriverManager", _Gecko)
    monkeypatch.setattr(browser_mod.webdriver, "Firefox", _Firefox)

    build_driver(BrowserConfig(proxy="socks5://127.0.0.1:9050"))
    assert capturado["prefs"].get("network.proxy.socks") == "127.0.0.1"
    assert capturado["prefs"].get("network.proxy.socks_remote_dns") is True


# --------------------------------------------------------------------------
# Coerência de locale e fingerprint reprodutível (correções de 2026-11-28)
# --------------------------------------------------------------------------


@precisa_do_binario
def test_locale_ptbr_e_passado_ao_camoufox():
    """Default pt-BR casa idioma com o fuso BR do host/proxy (era en-US)."""
    opts = _camoufox_launch_options(BrowserConfig())
    prefs = opts.get("firefox_user_prefs") or {}
    env = opts.get("env") or {}
    # pt-BR chega por pref de locale e/ou LANG
    assert prefs.get("intl.locale.requested", "").lower().startswith("pt") or env.get(
        "LANG", ""
    ).lower().startswith("pt_br")


@precisa_do_binario
def test_fingerprint_profile_fixa_e_reusa_identidade(tmp_path, monkeypatch):
    """1º launch gera e salva; o 2º reusa o mesmo CAMOU_CONFIG (reprodutível)."""
    monkeypatch.setattr(browser_mod, "FINGERPRINTS_DIR", tmp_path)
    cfg = BrowserConfig(fingerprint_profile="teste")

    opts1 = _camoufox_launch_options(cfg)
    assert (tmp_path / "teste.json").exists(), "o perfil novo deve ser salvo"
    fp1 = browser_mod._camou_config_from_opts(opts1)

    opts2 = _camoufox_launch_options(cfg)
    fp2 = browser_mod._camou_config_from_opts(opts2)

    for chave in ("navigator.userAgent", "screen.width", "screen.height", "webGl:renderer"):
        assert fp1.get(chave) == fp2.get(chave), f"{chave} deveria ser reprodutível"


def test_sem_profile_nao_toca_em_disco(monkeypatch, selenium_dublado):
    """Comportamento padrão (sem perfil) não lê nem grava fingerprint."""
    assert browser_mod._load_pinned_fingerprint(None) is None
