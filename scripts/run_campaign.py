"""Campanha pausada: N tentativas por engine, em blocos espaçados no tempo.

Roda `baseline_no_select` contra o reCAPTCHA v2 por dois engines (Camoufox e
Chrome), **intercalados bloco a bloco**, em blocos pequenos separados por um
intervalo — o "loop de 5 em 5 minutos" pedido. Cada tentativa já loga o IP de
saída
(`extra.exit_ip`, ver `experiments.live._exit_ip`), e o consumo do proxy é
lido do medidor do forwarder (`scratchpad/proxy_stats.json`).

**Resumível**: o progresso fica em `scratchpad/campaign_state.json`. Se o
processo cair e for reiniciado com os mesmos argumentos, continua de onde
parou em vez de recomeçar — e sem reestourar banda.

Pré-requisito: o forwarder (`scripts/proxy_auth_forwarder.py`) já no ar e
`CAPTCHA_EVAL_PROXY` apontando para ele. Este script só alterna
`CAPTCHA_EVAL_ENGINE` entre os blocos; o resto da fiação é o harness normal.

Uso (em background, com o .env carregado):
    set -a; . ./.env; set +a
    PYTHONPATH=src python scripts/run_campaign.py --per-engine 100 --chunk 10 --interval 300
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "scratchpad" / "campaign_state.json"
STATS_PATH = ROOT / "scratchpad" / "proxy_stats.json"


def _load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(state))


def _bandwidth_mb() -> float:
    try:
        return json.loads(STATS_PATH.read_text()).get("mb", 0.0)
    except (OSError, json.JSONDecodeError):
        return 0.0


def _forwarder_up(proxy_url: str | None) -> bool:
    if not proxy_url:
        return True  # sem proxy: nada a checar
    try:
        host, port = proxy_url.rsplit("/", 1)[-1].split(":")
        with socket.create_connection((host, int(port)), timeout=3):
            return True
    except (OSError, ValueError):
        return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-engine", type=int, default=100)
    p.add_argument("--chunk", type=int, default=10)
    p.add_argument("--interval", type=float, default=300.0, help="segundos entre blocos")
    p.add_argument("--engines", default="camoufox,chrome")
    args = p.parse_args()

    # Import tardio: carrega o harness (e o .env, via webdriver_manager) só agora.
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from experiments.live import recaptcha_baseline_attempt
    from experiments.runner import run_experiment

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    proxy_url = os.environ.get("CAPTCHA_EVAL_PROXY")
    state = _load_state()

    print(
        f"campanha: {args.per_engine}/engine {engines}, blocos de {args.chunk}, "
        f"intervalo {args.interval:.0f}s | proxy={proxy_url or 'direto'}",
        flush=True,
    )

    while True:
        # Intercala bloco a bloco: a cada rodada escolhe o engine com MENOS
        # tentativas feitas (empate -> ordem de `engines`). Isso alterna
        # camoufox/chrome automaticamente e mantém os dois sob a mesma
        # distribuição temporal de reputação do alvo — em vez de rodar 100 de
        # um e depois 100 do outro, o que confundiria deriva de reputação com
        # efeito de browser. Continua resumível: deriva só do estado em disco.
        faltando = [e for e in engines if state.get(e, 0) < args.per_engine]
        if not faltando:
            break
        engine = min(faltando, key=lambda e: state.get(e, 0))

        if not _forwarder_up(proxy_url):
            print("forwarder fora do ar — aguardando o intervalo e tentando de novo", flush=True)
            time.sleep(args.interval)
            continue

        feitos = state.get(engine, 0)
        n = min(args.chunk, args.per_engine - feitos)
        os.environ["CAPTCHA_EVAL_ENGINE"] = engine

        run_experiment(
            target="recaptcha",
            technique=f"baseline_{engine}",
            evasion_profile="dataimpulse_resi",
            n_attempts=n,
            attempt_fn=lambda: recaptcha_baseline_attempt(headless=True),
        )

        state[engine] = feitos + n
        _save_state(state)
        total = sum(state.get(e, 0) for e in engines)
        alvo = args.per_engine * len(engines)
        print(
            f"[{engine}] {state[engine]}/{args.per_engine} "
            f"(total {total}/{alvo}) | banda {_bandwidth_mb():.1f} MB",
            flush=True,
        )

        if any(state.get(e, 0) < args.per_engine for e in engines):
            time.sleep(args.interval)

    print(
        "CAMPANHA CONCLUÍDA: "
        + ", ".join(f"{e}={state.get(e, 0)}" for e in engines)
        + f" | banda total {_bandwidth_mb():.1f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
