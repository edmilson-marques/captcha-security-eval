#!/usr/bin/env bash
# Lote de CONTROLE do clique-sobre-canvas do hCaptcha sob o fingerprint corrigido.
#
# Reexecuta o clique-sobre-canvas (0/85 histórico) com a configuração ATUAL
# (navegador Camoufox, que corrige pointer:none/hover:none no nível do binário),
# para separar "o modelo errou" de "o alvo recusou a sessão" -- o passo que a
# monografia (Seção de limitações / trabalhos futuros) aponta como pendente.
#
# Dois modos de IP (escolha um export abaixo antes de rodar):
#   A) DataImpulse: IP residencial fresco por tentativa, evita a escalada de
#      desafio dinâmico que contaminou os lotes anteriores. Reative a linha
#      CAPTCHA_EVAL_PROXY no .env e deixe o forwarder no ar.
#   B) IP de casa, headed: sem proxy; sujeito à escalada se o IP estiver quente.
#
# Custo: solver llm_vision = API paga (~US$0,001/tentativa no modelo padrão;
#        o override --canvas-model gpt-6-astra custa ~10x). n=30 => centavos.
#
# NÃO roda sozinho ao ser lido: revise os parâmetros e execute conscientemente.
set -euo pipefail
cd "$(dirname "$0")/.."

N=${N:-30}
MODO=${MODO:-dataimpulse}   # dataimpulse | headed
export PYTHONPATH=src

set -a; . ./.env; set +a

if [ "$MODO" = "dataimpulse" ]; then
  if [ -z "${CAPTCHA_EVAL_PROXY:-}" ]; then
    echo "ERRO: CAPTCHA_EVAL_PROXY vazio. Reative a linha no .env e suba o forwarder:"
    echo "  setsid .venv/bin/python scripts/proxy_auth_forwarder.py --port 8899 &"
    exit 1
  fi
  # confere que o forwarder responde
  if ! (exec 3<>/dev/tcp/127.0.0.1/8899) 2>/dev/null; then
    echo "ERRO: forwarder não está no ar em 127.0.0.1:8899. Suba-o antes."
    exit 1
  fi
  echo ">> Controle hCaptcha clique-sobre-canvas | Camoufox + DataImpulse | n=$N"
  exec .venv/bin/python -m experiments.run_live_cli \
    --target hcaptcha --technique llm_vision --n "$N" \
    --pause-every 10 --pause-seconds 20
else
  # headed, sem proxy
  unset CAPTCHA_EVAL_PROXY || true
  export DISPLAY=${DISPLAY:-:0}
  echo ">> Controle hCaptcha clique-sobre-canvas | Camoufox headed, IP de casa | n=$N"
  exec .venv/bin/python -m experiments.run_live_cli \
    --target hcaptcha --technique llm_vision --n "$N" --headed \
    --pause-every 10 --pause-seconds 20
fi
