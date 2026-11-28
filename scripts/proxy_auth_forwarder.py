"""Encaminhador local sem-auth -> proxy DataImpulse autenticado.

Existe por uma limitação real: o Firefox dirigido via Selenium não aceita
credencial de proxy por preferência (`network.proxy.*` não tem campo de
usuário/senha). Então o harness aponta para este processo local, sem auth, e
ele injeta o `Proxy-Authorization` em direção ao gateway DataImpulse.

**Desenho experimental — um IP residencial por tentativa, novo a cada
tentativa.** O gateway rotativo (porta 823) troca de IP por conexão, o que
dentro de uma única página daria vários IPs (sinal de bot). Para evitar isso,
o encaminhador fixa uma *sticky session* do DataImpulse (`;session.<id>` no
usuário) e só gera um id novo quando o número de conexões ativas vai de 0 para
1 — isto é, quando um navegador novo começa, depois que o anterior fechou. Como
o runner executa as tentativas em sequência (um `driver.quit()` entre elas),
cada tentativa recebe um IP estável e distinto da anterior.

Cobre CONNECT (HTTPS — o caso das demos de reCAPTCHA/hCaptcha) e requisição
HTTP de URI absoluta. Lê a credencial de `DATAIMPULSE_UPSTREAM` no ambiente
(`http://usuario:senha@host:porta`), nunca de argumento de linha de comando,
para não expor a senha no process-list.

Uso:
    DATAIMPULSE_UPSTREAM='http://user:pass@gw.dataimpulse.com:823' \
        python scripts/proxy_auth_forwarder.py --port 8899
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import sys
from urllib.parse import urlsplit


class SessionCounter:
    """Gera um id de sessão novo a cada transição 0->1 de conexões ativas."""

    def __init__(self) -> None:
        self._ativas = 0
        self._epoch = 0

    def acquire(self) -> int:
        if self._ativas == 0:
            self._epoch += 1
        self._ativas += 1
        return self._epoch

    def release(self) -> None:
        self._ativas -= 1


class Meter:
    """Conta bytes trafegados e persiste o total em disco (controle de gasto).

    Mede o consumo real do proxy sem depender do painel do DataImpulse
    (inacessível por ser autenticado). `cap_mb` é um teto duro: ao ser
    atingido, novas conexões são recusadas — um freio para não torrar o GB
    contratado por engano em um loop.
    """

    def __init__(self, stats_path: str, cap_mb: float | None) -> None:
        self.total = 0
        self.stats_path = stats_path
        self.cap_bytes = int(cap_mb * 1e6) if cap_mb else None

    def add(self, n: int) -> None:
        self.total += n

    def excedido(self) -> bool:
        return self.cap_bytes is not None and self.total >= self.cap_bytes

    def flush(self) -> None:
        mb = self.total / 1e6
        try:
            with open(self.stats_path, "w") as f:
                f.write(f'{{"bytes": {self.total}, "mb": {mb:.3f}}}\n')
        except OSError:
            pass


def _parse_upstream(url: str) -> tuple[str, int, str, str]:
    p = urlsplit(url)
    if not (p.hostname and p.port and p.username and p.password):
        raise SystemExit(
            "DATAIMPULSE_UPSTREAM inválido. Esperado "
            "'http://usuario:senha@host:porta' com os quatro campos."
        )
    return p.hostname, p.port, p.username, p.password


async def _pipe(
    leitor: asyncio.StreamReader, escritor: asyncio.StreamWriter, meter: Meter | None = None
) -> None:
    try:
        while data := await leitor.read(65536):
            if meter is not None:
                meter.add(len(data))
            escritor.write(data)
            await escritor.drain()
    except (ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        try:
            escritor.close()
        except OSError:
            pass


def _auth_header(user: str, password: str, epoch: int) -> bytes:
    # Sticky session do DataImpulse: id novo por tentativa (ver docstring).
    sticky_user = f"{user};session.eval{epoch}"
    token = base64.b64encode(f"{sticky_user}:{password}".encode()).decode()
    return f"Proxy-Authorization: Basic {token}\r\n".encode()


async def _handle(
    cliente_r: asyncio.StreamReader,
    cliente_w: asyncio.StreamWriter,
    upstream: tuple[str, int, str, str],
    sessoes: SessionCounter,
    meter: Meter,
) -> None:
    host_up, porta_up, user, password = upstream
    if meter.excedido():
        print(
            f"TETO DE BANDA ATINGIDO ({meter.total / 1e6:.1f} MB) — recusando conexão", flush=True
        )
        cliente_w.close()
        return
    epoch = sessoes.acquire()
    up_w = None
    try:
        linha = await cliente_r.readline()
        if not linha:
            return
        metodo, alvo, _versao = linha.decode("latin1").split(" ", 2)

        cabecalhos = b""
        while (h := await cliente_r.readline()) not in (b"\r\n", b"", b"\n"):
            # descarta auth do cliente (não há) e deixa o resto passar
            if not h.lower().startswith(b"proxy-authorization:"):
                cabecalhos += h

        up_r, up_w = await asyncio.open_connection(host_up, porta_up)

        if metodo.upper() == "CONNECT":
            up_w.write(f"CONNECT {alvo} HTTP/1.1\r\n".encode())
            up_w.write(f"Host: {alvo}\r\n".encode())
            up_w.write(_auth_header(user, password, epoch))
            up_w.write(b"\r\n")
            await up_w.drain()

            status = await up_r.readline()
            resto = b""
            while (h := await up_r.readline()) not in (b"\r\n", b"", b"\n"):
                resto += h
            if b" 200 " not in status:
                cliente_w.write(status + resto + b"\r\n")
                await cliente_w.drain()
                return
            cliente_w.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            await cliente_w.drain()
        else:
            # HTTP de URI absoluta: repassa linha + cabeçalhos + auth injetada
            up_w.write(linha)
            up_w.write(cabecalhos)
            up_w.write(_auth_header(user, password, epoch))
            up_w.write(b"\r\n")
            await up_w.drain()

        await asyncio.gather(_pipe(cliente_r, up_w, meter), _pipe(up_r, cliente_w, meter))
    except (ConnectionResetError, BrokenPipeError, OSError):
        pass
    finally:
        sessoes.release()
        meter.flush()
        for w in (cliente_w, up_w):
            if w is not None:
                try:
                    w.close()
                except OSError:
                    pass


async def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--stats", default="scratchpad/proxy_stats.json")
    parser.add_argument(
        "--cap-mb",
        type=float,
        default=float(os.environ.get("DATAIMPULSE_CAP_MB", "300")),
        help="Teto duro de consumo; recusa conexões ao atingir. 0 = sem teto.",
    )
    args = parser.parse_args()

    upstream_url = os.environ.get("DATAIMPULSE_UPSTREAM")
    if not upstream_url:
        raise SystemExit("Defina DATAIMPULSE_UPSTREAM no ambiente (ver docstring).")
    upstream = _parse_upstream(upstream_url)
    sessoes = SessionCounter()
    meter = Meter(args.stats, args.cap_mb or None)

    servidor = await asyncio.start_server(
        lambda r, w: _handle(r, w, upstream, sessoes, meter), args.host, args.port
    )
    host_up = upstream[0]
    teto = f"{args.cap_mb:.0f} MB" if args.cap_mb else "sem teto"
    print(
        f"forwarder ouvindo em {args.host}:{args.port} -> {host_up} "
        f"(sticky por tentativa; teto {teto}; stats em {args.stats})",
        flush=True,
    )
    async with servidor:
        await servidor.serve_forever()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        sys.exit(0)
