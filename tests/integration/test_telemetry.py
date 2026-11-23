import pytest

from mailassistant.evalkit import build_sandbox
from mailassistant.llm import LLMUnavailable, ScriptedLLM
from mailassistant.llm_offline import RuleBasedLLM

USER = "demo-user"


def rows(sb, table="llm_calls", **kw):
    return sb.deps.db.telemetry_rows(table, **kw)


@pytest.mark.double("counts the double's exact model calls")
def test_every_model_call_is_attributed_to_its_agent_and_run(sandbox, corpus):
    res = sandbox.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    calls = rows(sandbox)
    by_node = {}
    for c in calls:
        by_node.setdefault(c["node"], []).append(c["role"])
    assert by_node["supervisor_intake"] == ["extract"]
    assert by_node["interpreter"] == ["interpret_react", "interpret_react"]
    assert by_node["critic"] == ["critic_judge"] and by_node["supervisor_respond"] == ["respond"]
    run_ids = {c["run_id"] for c in calls}
    assert len(run_ids) == 1 and run_ids == {res["thread_id"]}
    assert {c["run_kind"] for c in calls} == {"letter"} and {c["document_id"] for c in calls} == {res["document_id"]}
    assert all(c["ok"] == 1 and c["attempt"] == 1 and c["duration_ms"] >= 0 and (c["prompt_tokens"] or 0) > 0 for c in calls)


@pytest.mark.double("counts the double's exact model calls")
def test_runs_and_node_timings_are_recorded(sandbox, corpus):
    res = sandbox.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    run = sandbox.deps.db.get_run(res["thread_id"])
    assert run["kind"] == "letter" and run["outcome"] == "verified" and run["ok"] == 1
    assert run["document_id"] == res["document_id"] and run["duration_s"] == res["duration_s"]
    nodes = {n["node"]: n for n in rows(sandbox, "node_timings")}
    assert set(nodes) == {"supervisor_intake", "retrieval", "interpreter", "critic", "action_execute", "supervisor_respond"}
    assert nodes["retrieval"]["llm_calls"] == 0 and nodes["interpreter"]["llm_calls"] == 2
    assert nodes["interpreter"]["prompt_tokens"] > 0


def test_questions_are_runs_with_recall_and_answer_nodes(sandbox, corpus):
    sandbox.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    out = sandbox.service.ask(USER, "What bills are due?", "s1")
    qruns = [r for r in rows(sandbox, "runs") if r["kind"] == "question"]
    assert len(qruns) == 1 and qruns[0]["summary"] == "What bills are due?" and qruns[0]["duration_s"] == out["duration_s"]
    q_nodes = {n["node"] for n in rows(sandbox, "node_timings", run_id=qruns[0]["run_id"])}
    assert q_nodes == {"retrieval_recall", "supervisor_answer"}
    assert [c["role"] for c in rows(sandbox, run_id=qruns[0]["run_id"])] == ["answer"]


def test_validation_failures_and_retries_are_visible():
    llm = ScriptedLLM({"extract": [{"nonsense": 1}, {"text": "From: A\n\nHello there friend", "confidence": 0.9}],
                       "interpret_react": lambda p: RuleBasedLLM()._interpret_react(p, None),
                       "critic_judge": lambda p: RuleBasedLLM()._critic_judge(p, None),
                       "respond": lambda p: RuleBasedLLM()._respond(p, None)})
    sb = build_sandbox(llm=llm)
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "x.txt")
    open(path, "w").write("From: A\n\nHello there friend")
    sb.service.process_mail(USER, path)
    extract = [c for c in rows(sb) if c["role"] == "extract"][::-1]
    assert [(c["attempt"], c["ok"]) for c in extract] == [(1, 0), (2, 1)]
    assert extract[0]["error"].startswith("validation:") and extract[1]["error"] is None


def test_unavailable_model_is_recorded_as_a_failed_call_and_run(sandbox):
    sb = build_sandbox(llm=ScriptedLLM({"extract": LLMUnavailable("down")}))
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "x.txt")
    open(path, "w").write("From: A\n\nHello there friend")
    res = sb.service.process_mail(USER, path)
    (call,) = rows(sb)
    assert call["ok"] == 0 and call["error"].startswith("unavailable:") and call["node"] == "supervisor_intake"
    assert sb.deps.db.get_run(res["thread_id"])["outcome"] == "retake"


def test_prompts_and_replies_are_stored_only_when_capture_is_on_and_are_redacted(corpus):
    off = build_sandbox()
    off.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    assert all(c["request_preview"] is None and c["response_preview"] is None for c in rows(off))
    on = build_sandbox()
    on.deps.telemetry.capture = True
    text = "From: Clinic\n\nCall maria@family.example about account 123456789 for your visit on March 17, 2026 at 10:30 AM."
    import tempfile, os
    path = os.path.join(tempfile.mkdtemp(), "x.txt")
    open(path, "w").write(text)
    on.service.process_mail(USER, path)
    previews = " ".join((c["request_preview"] or "") + (c["response_preview"] or "") for c in rows(on))
    assert "Clinic" in previews and "maria@family.example" not in previews and "123456789" not in previews


def test_telemetry_never_breaks_a_request_and_old_rows_are_pruned(sandbox, corpus, monkeypatch):
    monkeypatch.setattr(sandbox.deps.db, "insert_llm_call", lambda row: (_ for _ in ()).throw(RuntimeError("disk full")))
    assert sandbox.service.process_mail(USER, corpus["routine_bill_1"]["path"])["verdict"] == "verified"
    sandbox.deps.db.prune_telemetry(before=1e12)
    assert rows(sandbox, "runs") == [] and rows(sandbox, "node_timings") == []
