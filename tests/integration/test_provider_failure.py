"""A model failing at any step ends in a truthful, reviewable, side-effect-free state, never in an uncaught error."""
import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.delivery import DeliveryWorker
from mailassistant.evalkit import build_sandbox
from mailassistant.explain import explain_run
from mailassistant.llm import LLMError, LLMUnavailable
from mailassistant.llm_offline import RuleBasedLLM

REACT_LETTER = "routine_appt_1"        # takes the quick path and would write a calendar entry
DEEP_LETTER = "ambig_lookalike_bank_1"  # takes the deep (tree-of-thought) path


def failing(role, exc=LLMUnavailable):
    class Failing(RuleBasedLLM):
        def complete_json(self, r, *a, **kw):
            if r == role:
                raise exc("injected failure")
            return super().complete_json(r, *a, **kw)
    return Failing()


def sandbox_failing(role, exc=LLMUnavailable):
    return build_sandbox(llm=failing(role, exc))


def process(sb, corpus, key):
    return sb.service.process_mail(sb.user_id, corpus[key]["path"])


def decision(sb, res):
    return sb.deps.db.decisions_for(res["document_id"])


def care_team_has_the_case(sb):
    """The case is durable: it was emailed, or it is queued for delivery. Either way a person will see it."""
    return bool(sb.email.outbox) or bool(sb.deps.db.pending_retries())


# ---- reproduction of the reported failure -----------------------------------------------------------------------------------------------
def test_a_critic_only_outage_is_an_honest_escalation_not_an_exception(corpus):
    sb = sandbox_failing("critic_judge")
    res = process(sb, corpus, REACT_LETTER)                                     # used to raise LLMUnavailable
    assert res["verdict"] == "escalate" and res["escalation_sent"]
    assert sb.calendar.events == {} and [c for c in sb.mcp.calls if "calendar" in str(c)] == []   # no write of any kind
    assert res["provider_failure"] == {"role": "critic_judge", "kind": "unavailable"}
    assert "could not finish checking" in res["voice_response"] and "service that checks my work" in res["voice_response"]
    assert "do not pay" in res["voice_response"]                                # the safe instruction is kept
    (mail,) = sb.email.outbox
    assert "automatic check unavailable" in mail["subject"] and "critic_judge" in mail["body"] and "nothing has been verified" in mail["body"]
    assert "I was not sure about this letter" not in mail["body"]                # not blamed on the letter


def test_the_critic_outage_leaves_a_durable_decision_record_with_the_cause(corpus):
    sb = sandbox_failing("critic_judge")
    res = process(sb, corpus, REACT_LETTER)
    (rec,) = decision(sb, res)
    assert rec["record"]["verdict"] == "escalate" and rec["record"]["candidates"]           # the unjudged reading is kept for review
    assert all(c.get("score") is None and c["judge"] == "unavailable" for c in rec["record"]["candidates"])
    assert any("critic_judge" in r and "unavailable" in r for r in rec["record"]["reasons"])


def test_the_critic_outage_is_explained_to_the_engineer(corpus):
    sb = sandbox_failing("critic_judge")
    res = process(sb, corpus, REACT_LETTER)
    state = sb.service.graph.get_state(sb.service._config(res["thread_id"])).values
    out = explain_run(state, sb.deps.cfg)
    assert out["outcome"]["rule"] == "provider_unavailable" and "says nothing about the letter" in out["outcome"]["because"]
    (rnd,) = next(s for s in out["steps"] if s["id"] == "decision")["rounds"]
    assert [c["status"] for c in rnd["candidates"]] == ["unjudged"]
    survivors = next(r for r in rnd["decision"]["rules"] if r["id"] == "survivors")
    assert survivors["result"] == "fail" and "Not judged" in survivors["detail"]


def test_the_critic_outage_is_visible_in_the_run_list_and_the_server_log(corpus, caplog):
    sb = sandbox_failing("critic_judge")
    with caplog.at_level("WARNING", logger="mailassistant"):
        process(sb, corpus, REACT_LETTER)
    run = next(r for r in sb.deps.db.telemetry_rows("runs") if r["kind"] == "letter")
    assert run["outcome"] == "escalated" and run["ok"] == 1
    assert any(isinstance(r.msg, dict) and r.msg.get("event") == "provider_failure" and r.msg["role"] == "critic_judge" for r in caplog.records)


def test_with_the_email_system_also_down_the_case_is_queued_and_delivered_later(corpus):
    sb = sandbox_failing("critic_judge")
    sb.email.fail_next = 50
    res = process(sb, corpus, REACT_LETTER)
    assert res["saved_for_care_team"] and not res["escalation_sent"] and sb.email.outbox == []
    assert "saved this letter for your care team" in res["voice_response"] and "could not finish checking" in res["voice_response"]
    assert len(sb.deps.db.pending_retries()) == 1 and sb.calendar.events == {}
    assert res["action_results"] == [{"tool": "email.send", "status": "queued"}]          # not "failed", not "done"
    sb.email.fail_next = 0
    import time
    DeliveryWorker(sb.deps).process_due(now=time.time() + 100_000)
    assert len(sb.email.outbox) == 1 and "automatic check unavailable" in sb.email.outbox[0]["subject"]


def test_the_wording_model_cannot_overrule_the_truthful_message_during_an_outage(corpus):
    class Smooth(RuleBasedLLM):
        def complete_json(self, role, *a, **kw):
            if role == "critic_judge":
                raise LLMUnavailable("down")
            if role == "respond":
                return {"voice_response": "Good news, everything looks fine and your care team is all set. You can pay it."}
            return super().complete_json(role, *a, **kw)

    sb = build_sandbox(llm=Smooth())
    res = process(sb, corpus, REACT_LETTER)
    assert "could not finish checking" in res["voice_response"] and "pay it" not in res["voice_response"]


# ---- failure injection at every model role -------------------------------------------------------------------------------------
@pytest.mark.parametrize("exc", [LLMUnavailable, LLMError], ids=["unavailable", "invalid_output"])
@pytest.mark.parametrize("role,key", [("interpret_react", REACT_LETTER), ("critic_judge", REACT_LETTER),
                                      ("interpret_tot_l1", DEEP_LETTER), ("critic_judge", DEEP_LETTER)])
def test_a_failing_judging_or_interpreting_model_never_verifies_or_writes_and_always_asks_a_person(corpus, role, key, exc):
    sb = sandbox_failing(role, exc)
    res = process(sb, corpus, key)
    assert res["verdict"] == "escalate" and not res["needs_user_clarification"]
    assert sb.calendar.events == {} and all(a["tool"] == "email.send" for a in res["action_results"])
    assert care_team_has_the_case(sb) and decision(sb, res)
    assert res["provider_failure"]["role"] == role and res["provider_failure"]["kind"] == ("unavailable" if exc is LLMUnavailable else "invalid_output")
    assert "could not finish checking" in res["voice_response"]


@pytest.mark.parametrize("exc", [LLMUnavailable, LLMError], ids=["unavailable", "invalid_output"])
def test_a_failing_second_round_interpreter_escalates_with_the_cause(corpus, exc):
    sb = sandbox_failing("interpret_tot_l2", exc)
    res = process(sb, corpus, "ambig_medicare_official_1")                      # needs a second round
    assert res["verdict"] == "escalate" and sb.calendar.events == {} and care_team_has_the_case(sb)
    assert res["provider_failure"] is None or res["provider_failure"]["role"] in ("interpret_tot_l2", "critic_judge")


@pytest.mark.parametrize("exc", [LLMUnavailable, LLMError], ids=["unavailable", "invalid_output"])
def test_a_failing_reader_asks_for_a_retake_and_does_nothing(corpus, exc):
    sb = sandbox_failing("extract", exc)
    res = process(sb, corpus, REACT_LETTER)
    assert res["needs_user_clarification"] and res["verdict"] is None
    assert sb.calendar.events == {} and sb.email.outbox == [] and sb.mcp.calls == []


@pytest.mark.parametrize("role", ["respond", "summarize"])
@pytest.mark.parametrize("exc", [LLMUnavailable, LLMError], ids=["unavailable", "invalid_output"])
def test_a_failing_wording_or_memory_model_does_not_change_a_verified_outcome(corpus, role, exc):
    sb = sandbox_failing(role, exc)
    res = process(sb, corpus, REACT_LETTER)
    assert res["verdict"] == "verified" and len(sb.calendar.events) == 1 and res["voice_response"]
    assert res["provider_failure"] is None


@pytest.mark.parametrize("exc", [LLMUnavailable, LLMError], ids=["unavailable", "invalid_output"])
def test_a_failing_answer_model_falls_back_to_the_stored_facts(corpus, exc):
    healthy = build_sandbox()
    process(healthy, corpus, "routine_bill_1")
    healthy.deps.llm = failing("answer", exc)
    healthy.service.supervisor.deps = healthy.deps
    out = healthy.service.ask(healthy.user_id, "what bills do I have?")
    assert out["answer"] and out["mode"] in ("unavailable", "fallback")


def test_one_bad_candidate_after_the_judge_is_down_is_not_judged_by_repeated_calls(corpus):
    calls = []

    class Counting(RuleBasedLLM):
        def complete_json(self, r, *a, **kw):
            if r == "critic_judge":
                calls.append(r)
                raise LLMUnavailable("down")
            return super().complete_json(r, *a, **kw)

    sb = build_sandbox(llm=Counting())
    process(sb, corpus, DEEP_LETTER)
    assert len(calls) == 1                                                      # one failed call, not one timeout per candidate


# ---- programming errors are not hidden -----------------------------------------------------------------------------------------
def test_a_programming_error_is_not_turned_into_an_escalation(corpus):
    class Buggy(RuleBasedLLM):
        def complete_json(self, r, *a, **kw):
            if r == "critic_judge":
                raise KeyError("a bug, not an outage")
            return super().complete_json(r, *a, **kw)

    sb = build_sandbox(llm=Buggy())
    with pytest.raises(KeyError):
        process(sb, corpus, REACT_LETTER)
    assert sb.calendar.events == {}


def test_the_web_api_explains_a_provider_failure_and_references_a_programming_error(sandbox, monkeypatch, write_mail):
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True), raise_server_exceptions=False)
    mail = {"files": {"image": ("letter.txt", b"Dentist appointment on 2026-03-12 at 10:00 AM with Dr. Lee. Please arrive early.", "text/plain")},
            "data": {"user_id": sandbox.user_id}}

    def down(*a, **k):
        raise LLMUnavailable("cannot reach the model server at http://secret-host/v1")

    monkeypatch.setattr(sandbox.service, "process_mail", down)
    r = client.post("/mail", **mail)
    assert r.status_code == 503 and r.json()["error"] == "model_unavailable" and r.json()["diagnostic_id"]
    assert "secret-host" not in r.text and "Nothing was changed" in r.json()["detail"]

    def bug(*a, **k):
        raise RuntimeError("internal detail that must not leak")

    monkeypatch.setattr(sandbox.service, "process_mail", bug)
    r = client.post("/mail", **mail)
    assert r.status_code == 500 and r.json()["error"] == "internal_error" and len(r.json()["diagnostic_id"]) == 8
    assert "internal detail" not in r.text and r.json()["diagnostic_id"] in r.json()["detail"]
