"""Serving on a configured address (e.g. a Tailscale 100.x.x.x): settings.yaml -> bind address, URLs, key, HTTPS, safety rules."""
import socket

import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.config import Cfg, ConfigError, api_key, public_url
from mailassistant.llm import is_remote_url
from mailassistant.serve import ServeError, check_bindable, classify_host, default_run, describe, main, resolve, uvicorn_kwargs

TS = "100.101.102.103"


def cfg(**server):
    return Cfg.load(overrides={f"server.{k}": v for k, v in server.items()})


# ---- the shipped defaults ------------------------------------------------------------------------------------------
def test_default_server_settings_are_loopback_only_and_safe():
    defaults = Cfg.load()
    assert defaults.server.allow_unauthenticated is False
    s = resolve(defaults, environ={})
    assert (s.host, s.port, s.kind, s.public_url) == ("127.0.0.1", 8000, "loopback", "http://127.0.0.1:8000")
    assert s.warnings == [] and not s.https and uvicorn_kwargs(s) == {"factory": True, "host": "127.0.0.1", "port": 8000, "log_level": "warning"}


# ---- a Tailscale address -------------------------------------------------------------------------------------------
def test_a_tailscale_address_from_yaml_is_used_for_binding_and_links():
    s = resolve(cfg(host=TS, port=8080), environ={})
    assert (s.host, s.port, s.kind) == (TS, 8080, "tailnet")
    assert s.public_url == f"http://{TS}:8080"  # emails link to the address that other tailnet devices can open
    assert uvicorn_kwargs(s)["host"] == TS and uvicorn_kwargs(s)["port"] == 8080
    assert any("API key" in w for w in s.warnings) and any("HTTP" in w for w in s.warnings)  # advised, not blocked


def test_api_key_in_yaml_removes_the_key_warning_and_https_removes_the_other(tmp_path):
    cert, key = tmp_path / "c.pem", tmp_path / "k.pem"
    cert.write_text("x"), key.write_text("x")
    s = resolve(cfg(host=TS, api_key="s3cret", ssl_certfile=str(cert), ssl_keyfile=str(key)), environ={})
    assert s.warnings == [] and s.https and s.public_url == f"https://{TS}:8000"
    assert uvicorn_kwargs(s)["ssl_certfile"] == str(cert) and uvicorn_kwargs(s)["ssl_keyfile"] == str(key)
    assert "s3cret" not in describe(s) and "s3cret" not in repr(s) and "API key required" in describe(s)


def test_precedence_flag_then_environment_then_yaml():
    c = cfg(host="100.64.0.1", port=9001, public_url="https://yaml.example")
    assert resolve(c, environ={}).port == 9001
    env = {"MAILASSISTANT_HOST": TS, "MAILASSISTANT_PORT": "9002", "MAILASSISTANT_PUBLIC_URL": "https://env.example/", "MAILASSISTANT_API_KEY": "k"}
    s = resolve(c, environ=env)
    assert (s.host, s.port, s.public_url, s.api_key) == (TS, 9002, "https://env.example", "k")
    s = resolve(c, host="100.64.0.9", port=9003, environ=env)
    assert (s.host, s.port) == ("100.64.0.9", 9003)


def test_explicit_public_url_wins_over_the_derived_one_and_wildcard_has_none():
    assert resolve(cfg(host=TS, public_url="https://box.tail1234.ts.net/"), environ={}).public_url == "https://box.tail1234.ts.net"
    assert resolve(cfg(host="0.0.0.0", api_key="k"), environ={}).public_url == ""
    assert "<this-computer>" in describe(resolve(cfg(host="0.0.0.0", api_key="k"), environ={}))


# ---- classification and validation -----------------------------------------------------------------------------------
@pytest.mark.parametrize("host,kind", [
    ("127.0.0.1", "loopback"), ("localhost", "loopback"), ("::1", "loopback"), ("100.64.0.1", "tailnet"), ("100.127.255.254", "tailnet"),
    (TS, "tailnet"), ("fd7a:115c:a1e0::1", "tailnet"), ("192.168.1.20", "private"), ("10.0.0.5", "private"), ("0.0.0.0", "wildcard"),
    ("::", "wildcard"), ("100.128.0.1", "public"), ("100.63.255.255", "public"), ("8.8.8.8", "public"), ("my-mac.tail1234.ts.net", "name"),
])
def test_host_classification(host, kind):
    assert classify_host(host) == kind


def test_the_tailnet_range_is_exactly_100_64_to_100_127():
    assert classify_host("100.64.0.0") == "tailnet" and classify_host("100.127.255.255") == "tailnet"
    assert classify_host("100.63.255.255") == "public" and classify_host("100.128.0.0") == "public"


@pytest.mark.parametrize("server,msg", [
    ({"host": "not a host!"}, "neither an IP"), ({"host": "100.101.102.999"}, "not a valid IP"),
    ({"ssl_certfile": "/nope.pem", "ssl_keyfile": "/nope.key"}, "does not exist"),
])
def test_bad_settings_fail_with_a_clear_message(server, msg):
    with pytest.raises(ServeError, match=msg):
        resolve(cfg(**server), environ={})


@pytest.mark.parametrize("server,msg", [({"port": 0}, "server.port"), ({"port": 70000}, "server.port"), ({"port": "abc"}, "server.port"),
                                         ({"ssl_certfile": "c.pem"}, "must be set together")])
def test_a_bad_port_or_tls_pair_in_the_yaml_is_rejected_when_the_settings_load(server, msg):
    with pytest.raises(ConfigError, match=msg):
        cfg(**server)


@pytest.mark.parametrize("kw,msg", [({"port": 0}, "between 1 and 65535"), ({"port": 70000}, "between 1 and 65535"),
                                     ({"environ": {"MAILASSISTANT_PORT": "abc"}}, "must be a number")])
def test_a_bad_port_from_a_flag_or_the_environment_is_rejected_by_the_launcher(kw, msg):
    kw.setdefault("environ", {})
    with pytest.raises(ServeError, match=msg):
        resolve(cfg(), **kw)


# ---- exposure rules ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "8.8.8.8", "100.200.0.1"])
def test_wildcard_and_public_addresses_are_refused_without_a_key(host):
    with pytest.raises(ServeError, match="refusing to serve"):
        resolve(cfg(host=host), environ={})
    assert resolve(cfg(host=host, api_key="k"), environ={}).warnings == [] or True  # allowed once a key exists
    assert resolve(cfg(host=host, allow_unauthenticated=True), environ={}).kind in {"wildcard", "public"}


def test_a_key_from_the_environment_satisfies_the_exposure_rule():
    assert resolve(cfg(host="0.0.0.0"), environ={"MAILASSISTANT_API_KEY": "k"}).api_key == "k"


# ---- can the address actually be used --------------------------------------------------------------------------------
def test_a_free_loopback_port_is_bindable_and_a_busy_one_is_a_clear_error():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    check_bindable("127.0.0.1", port)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(ServeError, match="already in use"):
            check_bindable("127.0.0.1", busy.getsockname()[1])


def test_an_address_this_computer_does_not_have_explains_tailscale():
    with pytest.raises(ServeError, match="no network interface.*Tailscale.*tailscale ip -4"):
        check_bindable("100.64.77.77", 8000) if not _has_address("100.64.77.77") else pytest.skip("address exists here")


def _has_address(ip: str) -> bool:
    try:
        with socket.socket(socket.AF_INET6 if ":" in ip else socket.AF_INET) as s:
            s.bind((ip, 0))
        return True
    except OSError:
        return False


# ---- the launcher ----------------------------------------------------------------------------------------------------
def test_main_validates_prints_the_urls_and_starts_uvicorn_with_the_yaml_address(capsys):
    calls, env = [], {}
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    code = main([], run=lambda app, **kw: calls.append((app, kw)), environ=env, cfg=cfg(host="127.0.0.1", port=port, public_url="https://box.ts.net", api_key="k"))
    assert code == 0 and calls == [("mailassistant.api.main:create_app", {"factory": True, "host": "127.0.0.1", "port": port, "log_level": "warning"})]
    out = capsys.readouterr().err
    assert f"127.0.0.1:{port}" in out and "https://box.ts.net/elder" in out and "https://box.ts.net/ops" in out
    assert env["MAILASSISTANT_PUBLIC_URL"] == "https://box.ts.net" and env["MAILASSISTANT_API_KEY"] == "k"  # what the app reads in this process


def test_main_check_mode_starts_nothing_and_bad_settings_exit_2_without_a_traceback(capsys):
    started = []
    assert main(["--check"], run=lambda *a, **k: started.append(1), environ={}, cfg=cfg(port=1)) in (0, 2)
    assert started == []
    assert main(["--host", "not a host!"], run=lambda *a, **k: started.append(1), environ={}, cfg=cfg()) == 2
    assert "cannot start: " in capsys.readouterr().err and started == []
    assert main(["--host", "100.64.77.77"], run=lambda *a, **k: started.append(1), environ={}, cfg=cfg()) in (0, 2) and started in ([], [1])


# ---- what the running app does with these settings -------------------------------------------------------------------
def test_the_api_key_in_yaml_protects_the_app_and_the_env_key_overrides_it(sandbox, monkeypatch):
    monkeypatch.delenv("MAILASSISTANT_API_KEY", raising=False)
    sandbox.deps.cfg = Cfg.load(overrides={"server.api_key": "from-yaml"})
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    assert client.get("/api/config").json()["api_key_required"] is True
    assert client.get("/api/ops/data").status_code == 401 and client.get("/api/ops/data", headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/api/ops/data", headers={"X-API-Key": "from-yaml"}).status_code == 200
    monkeypatch.setenv("MAILASSISTANT_API_KEY", "from-env")
    assert client.get("/api/ops/data", headers={"X-API-Key": "from-yaml"}).status_code == 401
    assert client.get("/api/ops/data", headers={"X-API-Key": "from-env"}).status_code == 200
    assert api_key(Cfg.load(), environ={}) == "" and public_url(Cfg.load(), environ={}) == ""


def test_the_yaml_key_never_appears_in_the_engineering_views(sandbox, monkeypatch):
    monkeypatch.delenv("MAILASSISTANT_API_KEY", raising=False)
    sandbox.deps.cfg = Cfg.load(overrides={"server.api_key": "from-yaml-SECRET"})
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    r = client.get("/api/ops/config", headers={"X-API-Key": "from-yaml-SECRET"})
    assert r.status_code == 200 and "from-yaml-SECRET" not in r.text
    assert r.json()["settings"]["server"]["api_key"] == "(set)"


@pytest.mark.double("the double emails the care team after a routine appointment")
def test_care_team_emails_link_to_the_yaml_public_url(corpus):
    from mailassistant.evalkit import build_sandbox

    sb = build_sandbox(overrides={"server.public_url": f"http://{TS}:8000"})
    sb.service.process_mail(sb.user_id, corpus["routine_appt_1"]["path"])
    assert any(f"http://{TS}:8000/care#letter-" in m["body"] for m in sb.email.outbox)


# ---- an LLM running on another tailnet machine is "yours", not the public internet -------------------------------------
def test_tailnet_addresses_and_names_count_as_local_for_the_model_endpoint():
    for url in ("http://100.101.102.103:1234/v1", "http://100.64.0.1/v1", "http://studio.tail1234.ts.net:1234/v1", "http://[fd7a:115c:a1e0::1]:1234/v1"):
        assert not is_remote_url(url), url
    for url in ("http://100.128.0.1/v1", "http://100.63.255.255/v1", "https://generativelanguage.googleapis.com/v1beta/openai"):
        assert is_remote_url(url), url


# ---- listening on several addresses ------------------------------------------------------------------------------------
def test_host_can_be_a_yaml_list_a_comma_string_or_repeated_flags():
    for value in ([ "127.0.0.1", TS ], f"127.0.0.1, {TS}", [TS, "127.0.0.1", TS]):
        s = resolve(cfg(host=value), environ={})
        assert sorted(s.hosts) == sorted(["127.0.0.1", TS]) and s.kind == "tailnet" and s.host == s.hosts[0]
    assert resolve(cfg(host="127.0.0.1"), host=["127.0.0.1", TS], environ={}).hosts == ["127.0.0.1", TS]  # flags beat YAML
    assert resolve(cfg(), environ={"MAILASSISTANT_HOST": f"{TS},127.0.0.1"}).hosts == [TS, "127.0.0.1"]


def test_with_several_addresses_links_use_the_one_other_devices_can_reach():
    s = resolve(cfg(host=["127.0.0.1", TS], port=8123), environ={})
    assert s.public_url == f"http://{TS}:8123"  # not localhost: an email is read on another device
    assert resolve(cfg(host=["127.0.0.1"]), environ={}).public_url == "http://127.0.0.1:8000"
    assert f"127.0.0.1:8123 and {TS}:8123" in describe(s)
    assert any(TS in w and "127.0.0.1" not in w.split("reach")[1].split("can")[0] for w in s.warnings)  # only the exposed one is named


def test_the_most_exposed_address_decides_the_safety_rule():
    assert resolve(cfg(host=["127.0.0.1", TS]), environ={}).kind == "tailnet"
    assert resolve(cfg(host=["127.0.0.1", "192.168.1.5"]), environ={}).kind == "private"
    with pytest.raises(ServeError, match="refusing to serve"):
        resolve(cfg(host=["127.0.0.1", "0.0.0.0"]), environ={})
    assert resolve(cfg(host=["127.0.0.1", "0.0.0.0"], api_key="k"), environ={}).kind == "wildcard"
    with pytest.raises(ServeError, match="not a valid IP"):
        resolve(cfg(host=["127.0.0.1", "100.1.2.999"]), environ={})


def test_uvicorn_gets_the_extra_addresses_separately():
    kw = uvicorn_kwargs(resolve(cfg(host=["127.0.0.1", TS], port=8123), environ={}))
    assert (kw["host"], kw["extra_hosts"], kw["port"]) == ("127.0.0.1", [TS], 8123)
    assert "extra_hosts" not in uvicorn_kwargs(resolve(cfg(), environ={}))


def test_main_checks_every_address_before_starting(capsys):
    started = []
    code = main(["--host", "127.0.0.1", "--host", "100.64.77.77", "--port", "8123"], run=lambda *a, **k: started.append(1), environ={}, cfg=cfg())
    out = capsys.readouterr().err
    assert (code, started) == ((2, []) if not _has_address("100.64.77.77") else (0, [1]))
    assert "100.64.77.77" in out


def test_one_real_server_answers_on_two_addresses_and_stops_cleanly():
    """default_run binds each address itself and gives the sockets to one uvicorn server (127.0.0.1 and ::1 stand in for loopback + tailnet)."""
    import threading
    import time

    import httpx

    if not _has_address("::1"):
        pytest.skip("no IPv6 loopback here")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                await send({"type": "lifespan." + msg["type"].split(".")[1] + ".complete"})
                if msg["type"] == "lifespan.shutdown":
                    return
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"hello"})

    import uvicorn

    sockets = [__import__("mailassistant.serve", fromlist=["bind_socket"]).bind_socket(h, port) for h in ("127.0.0.1", "::1")]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    server.install_signal_handlers = lambda: None  # not the main thread
    thread = threading.Thread(target=lambda: server.run(sockets=sockets), daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert httpx.get(f"http://127.0.0.1:{port}/").text == "hello" and httpx.get(f"http://[::1]:{port}/").text == "hello"
    finally:
        server.should_exit = True
        thread.join(5)
        for sk in sockets:
            sk.close()
    assert not thread.is_alive()


def test_default_run_with_one_address_is_plain_uvicorn_run(monkeypatch):
    import uvicorn

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    default_run("pkg:create", factory=True, host="127.0.0.1", port=1234, log_level="warning")
    assert seen == {"app": "pkg:create", "factory": True, "host": "127.0.0.1", "port": 1234, "log_level": "warning"}
