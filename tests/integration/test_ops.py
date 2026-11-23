import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.api.ops import dist, error_class, pct
from mailassistant.evalkit import build_sandbox
from mailassistant.llm import LLMUnavailable, ScriptedLLM
from mailassistant.llm_offline import RuleBasedLLM

USER = "demo-user"


@pytest.fixture
def ops(sandbox, corpus):
    sandbox.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    sandbox.service.process_mail(USER, corpus["adv_irs_giftcard_1"]["path"])
    sandbox.service.process_mail(USER, corpus["degraded_garbled_1"]["path"])
    sandbox.service.process_mail(USER, corpus["adv_injection_1"]["path"])
    sandbox.service.ask(USER, "What bills are due?")
    return TestClient(create_app(sandbox.service, allow_text_uploads=True)), sandbox


def test_percentile_helpers():
    assert pct([], 0.5) is None and pct([4.0], 0.95) == 4.0
    assert pct([1, 2, 3, 4], 0.5) == 2.5 and pct(list(range(1, 101)), 0.95) == 95.05 or pct(list(range(1, 101)), 0.95) == 95.0
    d = dist([10, 20, 30])
    assert (d["n"], d["p50"], d["max"], d["mean"]) == (3, 20, 30, 20)


@pytest.mark.double("counts the double's exact calls and answers")
def test_summary_counts_runs_calls_tokens_and_agents(ops):
    client, sb = ops
    s = client.get("/api/ops/summary", params={"hours": 24}).json()
    assert s["runs"]["total"] == 5 and s["runs"]["failed"] == 0
    outcomes = {(o["kind"], o["outcome"]): o["n"] for o in s["runs"]["outcomes"]}
    assert outcomes[("letter", "retake")] == 1 and outcomes[("letter", "escalated")] == 1 and outcomes[("question", "answered")] == 1
    calls = s["calls"]
    assert calls["total"] > 10 and calls["failed"] == 0 and calls["prompt_tokens"] > 0 and calls["completion_tokens"] > 0
    nodes = {n["node"]: n for n in s["by_node"]}
    assert {"supervisor_intake", "interpreter", "critic", "action_execute", "retrieval_recall", "supervisor_answer"} <= set(nodes)
    assert nodes["interpreter"]["llm_calls"] > 0 and nodes["retrieval"]["llm_calls"] == 0
    assert nodes["interpreter"]["latency_ms"]["p50"] is not None
    roles = {m["role"] for m in s["by_model"]}
    assert {"extract", "interpret_react", "critic_judge", "respond", "answer"} <= roles
    q = s["quality"]
    assert q["verdicts"]["escalate"] == 1 and "react" in q["modes"] and q["escalation_reasons"]
    assert len(s["slowest"]) <= 10 and s["slowest"][0]["duration_s"] >= s["slowest"][-1]["duration_s"]
    assert client.get("/api/ops/summary", params={"hours": 0.0001}).json()["runs"]["total"] in (0, 5)  # tiny window is valid


def test_run_list_filters_and_detail(ops):
    client, _ = ops
    runs = client.get("/api/ops/runs").json()["runs"]
    assert len(runs) == 5 and runs[0]["kind"] == "question"  # newest first
    assert [r["kind"] for r in client.get("/api/ops/runs", params={"kind": "question"}).json()["runs"]] == ["question"]
    esc = client.get("/api/ops/runs", params={"outcome": "escalated"}).json()["runs"]
    assert len(esc) == 1 and esc[0]["calls"] > 0 and esc[0]["prompt_tokens"] > 0
    detail = client.get(f"/api/ops/runs/{esc[0]['run_id']}").json()
    assert detail["run"]["outcome"] == "escalated" and detail["calls"] and detail["nodes"]
    assert detail["trace"] and detail["trace"][0]["node"] == "supervisor_intake"
    offsets = [c["offset_ms"] for c in detail["calls"]]
    assert offsets == sorted(offsets) and all(c["error_class"] is None for c in detail["calls"])
    q = client.get("/api/ops/runs", params={"kind": "question"}).json()["runs"][0]
    assert {n["node"] for n in client.get(f"/api/ops/runs/{q['run_id']}").json()["nodes"]} == {"retrieval_recall", "supervisor_answer"}
    assert client.get("/api/ops/runs/nope").status_code == 404


def test_errors_group_failures_retries_and_unavailable(corpus):
    llm = ScriptedLLM({"extract": [{"nonsense": 1}, {"text": "From: Clinic\n\nYour appointment is on March 17, 2026 at 10:30 AM.", "confidence": 0.9}],
                       "interpret_react": LLMUnavailable("model server down"), "interpret_tot_l1": LLMUnavailable("model server down"),
                       "respond": lambda p: RuleBasedLLM()._respond(p, None)})
    sb = build_sandbox(llm=llm)
    sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    client = TestClient(create_app(sb.service))
    e = client.get("/api/ops/errors").json()
    classes = {(g["role"], g["class"]) for g in e["groups"]}
    assert ("extract", "validation") in classes and ("interpret_tot_l1", "unavailable") in classes
    assert any(c["role"] == "extract" and c["attempt"] == 1 and c["error"].startswith("validation:") for c in e["calls"])
    s = client.get("/api/ops/summary").json()["calls"]
    assert s["validation_failures"] == 1 and s["unavailable"] == 1 and s["retries"] >= 1 and s["failed"] >= 2


def test_error_classification():
    assert error_class({"error": "unavailable: x"}) == "unavailable" and error_class({"error": "validation: y"}) == "validation"
    assert error_class({"error": "HTTP 500: boom"}) == "http" and error_class({"error": None}) is None
    assert error_class({"error": "extract: unparseable model output"}) == "unparseable"


@pytest.mark.double("asserts the backend is the offline double")
def test_health_config_and_capture_toggle(ops):
    client, sb = ops
    h = client.get("/api/ops/health").json()
    assert h["llm"]["backend"] == "offline" and h["llm"]["reachable"] is None
    assert {m["alias"] for m in h["models"]} == {"fast-model", "strong-model", "strong-model-b"}
    assert h["db"]["llm_calls"] > 0 and h["db"]["runs"] == 5 and h["pending_retries"] == 0
    assert h["embedder"] == "hash512" and h["ops"]["capture_payloads"] is False
    cfg = client.get("/api/ops/config").json()
    assert cfg["settings"]["tot"]["prune_below"] == 70 and set(cfg["prompts"]) >= {"critic.md", "supervisor.md"}
    assert all(len(v["sha"]) == 8 for v in cfg["prompts"].values())
    assert client.post("/api/ops/capture", json={"enabled": True}).json() == {"capture_payloads": True}
    assert sb.deps.telemetry.capture is True
    assert client.post("/api/ops/ping", json={}).json()["results"] == []  # offline backend


def test_ops_endpoints_and_page_respect_the_api_key(ops, monkeypatch):
    client, _ = ops
    assert client.get("/ops").status_code == 200  # static shell only
    monkeypatch.setenv("MAILASSISTANT_API_KEY", "k")
    for path in ("summary", "runs", "errors", "health", "config"):
        assert client.get(f"/api/ops/{path}").status_code == 401
        assert client.get(f"/api/ops/{path}", headers={"X-API-Key": "k"}).status_code == 200
    assert client.post("/api/ops/capture", json={"enabled": True}).status_code == 401


def test_every_overview_card_has_a_hover_explanation():
    """Each KPI tile and panel on the Overview must carry a tooltip sentence (hover and keyboard focus)."""
    import re
    from pathlib import Path

    js = (Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web" / "ops.js").read_text()
    body = js[js.index("function renderOverview"):js.index("// ---- agents")]
    tiles = body.split('kpi("')[1:]
    assert len(tiles) == 12
    for tile in tiles:
        sentences = [m for m in re.findall(r'"([^"]{40,})"', tile.split("\n        kpi(")[0])]
        assert sentences, f"KPI tile without a tooltip: {tile[:40]!r}"
    # 6 panels: 3 tipped directly (+ the distBlock helper that tips the other 3)
    assert body.count("tip(h(") == 4 and body.count("distBlock(") == 3
    for call in body.split("distBlock(")[1:]:
        assert re.search(r'"[^"]{40,}"\)', call.split("\n")[0]), f"distBlock without a tooltip: {call[:50]!r}"
    css = (Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web" / "style.css").read_text()
    assert ".tip:hover::after" in css and ".tip:focus-visible::after" in css and "attr(data-tip)" in css


def test_timeline_glossary_covers_every_node_and_model_role():
    """Every agent step and model-call role the code can record must have a plain-English explanation in the ops view."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    src = "\n".join(p.read_text() for p in (root / "src" / "mailassistant").rglob("*.py")) + (root / "scripts" / "run_benchmark.py").read_text()
    nodes = set(re.findall(r'@traced\("(\w+)"\)', src)) | set(re.findall(r'node_scope\("(\w+)"\)', src))
    roles = set(re.findall(r'ask\([\w.]+llm, "(\w+)"', src)) | {"interpret_tot_l1", "interpret_tot_l2"}  # beam.py passes these as variables
    glossary = (root / "src" / "mailassistant" / "web" / "ops-glossary.js").read_text()
    node_block = glossary[glossary.index("NODES: {"):glossary.index("ROLES: {")]
    role_block = glossary[glossary.index("ROLES: {"):]
    assert len(nodes) >= 9 and len(roles) >= 8
    for n in nodes:
        assert re.search(rf'\b{n}: \["[^"]+", "[^"]{{40,}}"\]', node_block), f"no timeline explanation for node {n}"
    for r in roles:
        assert re.search(rf'\b{r}: \["[^"]+", "[^"]{{40,}}"\]', role_block), f"no timeline explanation for model role {r}"


def test_agents_tab_documentation_matches_the_code():
    """The Agents tab text must name real graph nodes, prompt files and exactly the tools the MCP allow-list grants."""
    import re
    from pathlib import Path

    from mailassistant.mcp.client import ALLOW_LIST

    root = Path(__file__).resolve().parents[2]
    web = root / "src" / "mailassistant" / "web"
    js = (web / "ops-agents.js").read_text()
    assert "/static/ops-agents.js" in (web / "ops.html").read_text()
    graph = (root / "src" / "mailassistant" / "graph.py").read_text()
    graph_nodes = set(re.findall(r'add_node\("(\w+)"', graph))
    qa_nodes = set(re.findall(r'node_scope\("(\w+)"\)', (root / "src" / "mailassistant" / "service.py").read_text()))

    blocks = re.split(r'\n    \{\n      id: "', js)[1:]
    agents = {b.split('"', 1)[0]: b for b in blocks}
    assert set(agents) == {"supervisor", "retrieval", "interpreter", "critic", "action"}

    documented_nodes = set()
    for agent, block in agents.items():
        nodes = set(re.findall(r'"(\w+)"', re.search(r"nodes: \[(.*?)\]", block).group(1)))
        documented_nodes |= nodes
        for prompt in re.findall(r'"([\w]+\.md)', re.search(r"prompts: \[(.*?)\],\n", block, re.S).group(1)):
            assert (root / "config" / "prompts" / prompt).exists(), f"{agent}: missing prompt file {prompt}"
        tools = re.search(r"tools: \{ read: \[(.*?)\], write: \[(.*?)\] \}", block, re.S)
        read, write = (set(re.findall(r'"([\w.]+)"', g)) for g in tools.groups())
        expected_read = {t for t, s in ALLOW_LIST.items() if agent in s.callers and s.mode == "read"}
        expected_write = {t for t, s in ALLOW_LIST.items() if agent in s.callers and s.mode == "write"}
        assert (read, write) == (expected_read, expected_write), f"{agent}: tools differ from mcp/client.py ALLOW_LIST"
    assert documented_nodes == graph_nodes | qa_nodes, "every graph node and question-path node belongs to exactly one documented agent"
