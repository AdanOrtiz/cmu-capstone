"""Start the web server using the `server:` section of config/settings.yaml.

    .venv/bin/python -m mailassistant.serve                     # host/port/key/https from settings.yaml
    .venv/bin/python -m mailassistant.serve --host 100.101.102.103 --port 8080
    .venv/bin/python -m mailassistant.serve --check             # validate the settings and print the URLs, do not start

Precedence, strongest first: command-line flags, environment (MAILASSISTANT_HOST, MAILASSISTANT_PORT,
MAILASSISTANT_PUBLIC_URL, MAILASSISTANT_API_KEY), then settings.yaml / settings.local.yaml. Running
`uvicorn mailassistant.api.main:create_app --factory --host ... --port ...` still works; it simply does not read the
`server:` host and port.
"""
from __future__ import annotations

import argparse
import errno
import ipaddress
import os
import re
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .config import Cfg, ConfigError
from .llm import TAILNET_V4, TAILNET_V6

HOSTNAME_RE = re.compile(r"^(?=.{1,253}$)([A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?)(\.[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$")
APP = "mailassistant.api.main:create_app"


class ServeError(Exception):
    """The server cannot be started as configured; the message says what to change."""


EXPOSURE = ["loopback", "name", "tailnet", "private", "wildcard", "public"]  # least to most exposed


@dataclass
class ServerSettings:
    hosts: list                     # one or more addresses to listen on, e.g. ["127.0.0.1", "100.101.102.103"]
    port: int
    kind: str                       # the most exposed of the hosts: loopback | name | tailnet | private | wildcard | public
    public_url: str                 # what care-team email links and the printed URLs use
    api_key: str = field(default="", repr=False)
    ssl_certfile: str = ""
    ssl_keyfile: str = ""
    log_level: str = "warning"
    warnings: list = field(default_factory=list)

    @property
    def host(self) -> str:
        return self.hosts[0]

    @property
    def https(self) -> bool:
        return bool(self.ssl_certfile)


def classify_host(host: str) -> str:
    """What kind of address this is, which decides how careful the launcher is about an open (key-less) server."""
    h = host.strip().lower()
    if h in {"localhost"}:
        return "loopback"
    try:
        ip = ipaddress.ip_address(h.strip("[]"))
    except ValueError:
        if re.fullmatch(r"[\d.]+", h):  # looks like an IPv4 address but is not one (e.g. 100.101.102.999): a typo, not a name
            raise ServeError(f"server.host {host!r} is not a valid IP address")
        if HOSTNAME_RE.match(h):
            return "name"
        raise ServeError(f"server.host {host!r} is neither an IP address nor a host name")
    if ip.is_unspecified:
        return "wildcard"
    if ip.is_loopback:
        return "loopback"
    if ip in TAILNET_V4 or ip in TAILNET_V6:
        return "tailnet"
    if ip.is_private or ip.is_link_local:
        return "private"
    return "public"


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _hosts(value) -> list:
    """`host` may be one address, a comma separated string, or a YAML list; blanks and repeats are dropped."""
    items = value if isinstance(value, (list, tuple)) else str(value or "").split(",")
    out = []
    for h in items:
        h = str(h).strip()
        if h and h not in out:
            out.append(h)
    return out


def resolve(cfg: Cfg, *, host=None, port: Optional[int] = None, environ: Optional[dict] = None) -> ServerSettings:
    env = os.environ if environ is None else environ
    block = cfg.to_dict().get("server") or {}
    hosts = _hosts(host) or _hosts(env.get("MAILASSISTANT_HOST")) or _hosts(block.get("host")) or ["127.0.0.1"]
    raw_port = port if port is not None else next((v for v in (env.get("MAILASSISTANT_PORT"), block.get("port")) if v not in (None, "")), 8000)
    try:
        port = int(raw_port)
    except (TypeError, ValueError):
        raise ServeError(f"server.port must be a number, not {raw_port!r}")
    if not 1 <= port <= 65535:
        raise ServeError(f"server.port must be between 1 and 65535, not {port}")
    kinds = [classify_host(h) for h in hosts]
    kind = max(kinds, key=EXPOSURE.index)
    exposed = [h for h, k in zip(hosts, kinds) if k != "loopback"]
    host = ", ".join(hosts)

    cert, key = str(block.get("ssl_certfile") or ""), str(block.get("ssl_keyfile") or "")
    if bool(cert) != bool(key):
        raise ServeError("server.ssl_certfile and server.ssl_keyfile must be set together")
    for label, path in (("ssl_certfile", cert), ("ssl_keyfile", key)):
        if path and not Path(path).expanduser().is_file():
            raise ServeError(f"server.{label} {path!r} does not exist")
    cert, key = (str(Path(cert).expanduser()) if cert else ""), (str(Path(key).expanduser()) if key else "")

    configured = (env.get("MAILASSISTANT_PUBLIC_URL") or block.get("public_url") or "").strip().rstrip("/")
    if configured:
        public = configured
    elif kind == "wildcard":
        public = ""  # no single address to link to
    else:
        link_host = (exposed or hosts)[0]  # links in emails must work for the people who read them: prefer a non-loopback address
        public = f"{'https' if cert else 'http'}://{_url_host(link_host)}:{port}"

    secret = (env.get("MAILASSISTANT_API_KEY") or block.get("api_key") or "").strip()
    s = ServerSettings(hosts=hosts, port=port, kind=kind, public_url=public, api_key=secret, ssl_certfile=cert, ssl_keyfile=key,
                       log_level=str(block.get("log_level") or "warning"))
    allow_open = block.get("allow_unauthenticated", False) is True  # only a real boolean true: bool("false") would be True
    if kind in {"wildcard", "public"} and not secret and not allow_open:
        raise ServeError(
            f"refusing to serve on {host} without an API key: every device that can reach this computer could read the letters "
            "and delete the data. Set server.api_key (or MAILASSISTANT_API_KEY), or bind a specific address such as your "
            "Tailscale 100.x.x.x, or set server.allow_unauthenticated: true if you really mean it.")
    if kind != "loopback" and not secret:
        s.warnings.append(f"no API key is set, so anyone who can reach {', '.join(exposed)}:{port} can read the letters and delete the data. "
                          "Set server.api_key in config/settings.local.yaml (or MAILASSISTANT_API_KEY).")
    if kind != "loopback" and not s.https:
        s.warnings.append("this is plain HTTP, so a phone's browser will not allow the microphone/speech features (file upload "
                          "still works). For HTTPS see server.ssl_certfile, or put `tailscale serve` in front.")
    return s


def check_bindable(host: str, port: int) -> None:
    """Try to take the address now, so a wrong address or a busy port is a clear message instead of a stack trace."""
    try:
        family, _, _, _, addr = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
    except socket.gaierror as exc:
        raise ServeError(f"cannot resolve server.host {host!r}: {exc}")
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(addr)
    except OSError as exc:
        if exc.errno == errno.EADDRNOTAVAIL:
            hint = (" Is Tailscale running and signed in on this computer? `tailscale ip -4` prints its address."
                    if classify_host(host) == "tailnet" else " Use `ifconfig` / `ipconfig` to see this computer's addresses.")
            raise ServeError(f"this computer has no network interface with the address {host}.{hint}")
        if exc.errno == errno.EADDRINUSE:
            raise ServeError(f"{host}:{port} is already in use (another copy of the server?). Stop it or choose another server.port.")
        if exc.errno == errno.EACCES:
            raise ServeError(f"not allowed to listen on port {port}; use a port above 1023.")
        raise ServeError(f"cannot listen on {host}:{port}: {exc}")
    finally:
        sock.close()


def bind_socket(host: str, port: int) -> socket.socket:
    family, _, _, _, addr = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
    sock = socket.socket(family, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if family == socket.AF_INET6:
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)  # an IPv6 address must not also claim the IPv4 one
    sock.bind(addr)
    sock.set_inheritable(True)
    return sock


def default_run(app: str, extra_hosts: Optional[list] = None, **kw) -> None:
    """One address: plain `uvicorn.run`. Several: bind each address ourselves and hand the sockets to a single uvicorn
    server, so there is one app, one database connection and one shutdown (Ctrl+C) however many addresses it listens on."""
    import uvicorn

    if not extra_hosts:
        uvicorn.run(app, **kw)
        return
    hosts = [kw["host"], *extra_hosts]
    sockets = []
    try:
        for h in hosts:
            sockets.append(bind_socket(h, kw["port"]))
        uvicorn.Server(uvicorn.Config(app, **kw)).run(sockets=sockets)
    finally:
        for sock in sockets:
            sock.close()


def uvicorn_kwargs(s: ServerSettings) -> dict:
    kw = {"factory": True, "host": s.host.strip("[]"), "port": s.port, "log_level": s.log_level}
    if len(s.hosts) > 1:
        kw["extra_hosts"] = [h.strip("[]") for h in s.hosts[1:]]
    if s.https:
        kw.update(ssl_certfile=s.ssl_certfile, ssl_keyfile=s.ssl_keyfile)
    return kw


def describe(s: ServerSettings) -> str:
    base = s.public_url or f"{'https' if s.https else 'http'}://<this-computer>:{s.port}"
    lines = [f"Mail Assistant listening on {' and '.join(f'{h}:{s.port}' for h in s.hosts)} ({s.kind}, {'HTTPS' if s.https else 'HTTP'}, "
             f"API key {'required' if s.api_key else 'NOT required'})",
             f"  elder view   {base}/elder", f"  care team    {base}/care", f"  engineering  {base}/ops", f"  API docs     {base}/docs"]
    lines += [f"  warning: {w}" for w in s.warnings]
    return "\n".join(lines)


def main(argv: Optional[list] = None, *, run: Optional[Callable] = None, environ: Optional[dict] = None,
         cfg: Optional[Cfg] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", action="append", help="address to listen on (overrides server.host); repeat to listen on several, "
                                                    "e.g. --host 127.0.0.1 --host 100.101.102.103")
    ap.add_argument("--port", type=int, help="port to listen on (overrides server.port)")
    ap.add_argument("--check", action="store_true", help="validate the settings, test that the address can be used, print the URLs and exit")
    args = ap.parse_args(argv)
    env = os.environ if environ is None else environ
    try:
        settings = resolve(cfg or Cfg.load(), host=args.host, port=args.port, environ=env)
        for h in settings.hosts:
            check_bindable(h, settings.port)
    except (ServeError, ConfigError) as exc:
        print(f"cannot start: {exc}", file=sys.stderr)
        return 2
    print(describe(settings), file=sys.stderr)
    if args.check:
        return 0
    # the app reads these when it builds itself, in this same process
    if settings.public_url and not env.get("MAILASSISTANT_PUBLIC_URL"):
        env["MAILASSISTANT_PUBLIC_URL"] = settings.public_url
    if settings.api_key and not env.get("MAILASSISTANT_API_KEY"):
        env["MAILASSISTANT_API_KEY"] = settings.api_key
    run = run or default_run
    run(APP, **uvicorn_kwargs(settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
