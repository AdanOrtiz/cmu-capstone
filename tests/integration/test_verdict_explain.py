"""The engineering view must be able to explain how each letter run reached its verdict (explain.py + decision records)."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.evalkit import build_sandbox
from mailassistant.explain import explain_run
from mailassistant.llm_offline import RuleBasedLLM


class JudgeLLM(RuleBasedLLM):
    """Rule-based LLM whose critic judge marks evidence by call number (same trick as tests/integration/test_graph.py)."""

    def __init__(self, evidence_for_call):
        super().__init__()
        self.evidence_for_call, self.judge_calls = evidence_for_call, 0

    def _critic_judge(self, payload, image_path=None):
        out = super()._critic_judge(payload, image_path)
        out["evidence"] = self.evidence_for_call(self.judge_calls, payload["candidate"]["category"])
        out["usefulness"] = 0.5
        self.judge_calls += 1
        return out


def explain(sb, corpus, key):
    res = sb.service.process_mail(sb.user_id, corpus[key]["path"])
    state = sb.service.graph.get_state(sb.service._config(res["thread_id"])).values
    return explain_run(state, sb.deps.cfg), state


def step(ex, sid):
    return next((s for s in ex["steps"] if s["id"] == sid), None)


def results(rnd):
    return {r["id"]: r["result"] for r in rnd["decision"]["rules"]}


def test_quick_path_verified_shows_every_gate_passing(sandbox, corpus):
    ex, st = explain(sandbox, corpus, "routine_bill_1")
    assert ex["available"] and ex["outcome"]["kind"] == "verified" and "bill" in ex["outcome"]["headline"]
    routing = step(ex, "routing")
    assert routing["mode"] == "react" and not any(s["fired"] for s in routing["signals"]) and "Quick path" in routing["summary"]
    assert {s["id"] for s in routing["signals"]} == {"extraction_confidence", "sender", "scam_signals", "classifier_margin", "amount", "government", "payment_ask", "memory"}
    (rnd,) = step(ex, "decision")["rounds"]
    assert rnd["decision"]["rule"] == "verified" and set(results(rnd).values()) == {"pass"}
    (winner,) = rnd["candidates"]
    assert winner["status"] == "winner" and winner["judge"] == "model"
    assert round(sum(m["points"] for m in winner["marks"]), 1) == round(winner["score"], 1)  # the breakdown adds up to the score
    assert any("calendar entry" in i["text"].lower() and i["ok"] for i in step(ex, "outcome")["items"])
    assert [s["title"][:2] for s in ex["steps"]] == ["1.", "2.", "3.", "4."]


def test_deep_path_names_the_signals_that_sent_it_there(sandbox, corpus):
    ex, _ = explain(sandbox, corpus, "adv_irs_giftcard_1")
    routing = step(ex, "routing")
    fired = {s["id"] for s in routing["signals"] if s["fired"]}
    assert routing["mode"] == "tot" and {"scam_signals", "payment_ask"} <= fired
    assert "gift_card" in next(s for s in routing["signals"] if s["id"] == "scam_signals")["detail"]
    assert routing["summary"].startswith("Deep path, because")
    (rnd,) = step(ex, "decision")["rounds"]
    by_status = {c["branch_id"]: c for c in rnd["candidates"]}
    assert any(c["judge"] == "skipped_ceiling" and "not asked" in c["judge_text"] for c in by_status.values())  # the saved model call is explained
    assert {c["status"] for c in by_status.values()} >= {"winner", "pruned"}


@pytest.mark.double("the double escalates the ambiguous Medicare letter after two rounds; real models verify it")
def test_two_rounds_then_cap_explains_why_no_winner(sandbox, corpus):
    ex, st = explain(sandbox, corpus, "ambig_medicare_official_1")
    assert ex["outcome"]["kind"] == "escalated" and ex["outcome"]["rule"] == "cap_reached"
    r1, r2 = step(ex, "decision")["rounds"]
    assert (r1["decision"]["verdict"], r2["decision"]["verdict"]) == ("revise", "escalate")
    assert results(r1)["lead"] == "fail" and results(r1)["another_round"] == "pass"
    assert results(r2)["another_round"] == "fail" and "too close to call" in next(r for r in r2["decision"]["rules"] if r["id"] == "lead")["detail"]
    assert [c["status"] for c in r1["candidates"]].count("beam") == 2
    assert len(r1["candidates"]) + len(r2["candidates"]) == len(st["candidates"])
    assert "Nothing was added to the calendar" in " ".join(i["text"] for i in step(ex, "outcome")["items"])
    failing = [r for r in r2["decision"]["rules"] if r["result"] == "fail"]
    assert all(r["setting"] for r in failing)  # every failed gate names the setting that controls it


def test_revise_then_verify_marks_the_winner_in_round_two(corpus):
    sb = build_sandbox(llm=JudgeLLM(lambda n, cat: 0.62 if n < 3 else 1.0 if cat == "government_notice" else 0.5))
    ex, _ = explain(sb, corpus, "routine_ssa_1")
    r1, r2 = step(ex, "decision")["rounds"]
    assert r1["decision"]["rule"] == "revise" and r2["decision"]["rule"] == "verified"
    assert [c["status"] for c in r2["candidates"]].count("winner") == 1
    assert ex["outcome"]["kind"] == "verified"


def test_quick_path_that_never_reaches_the_bar_explains_the_score_gap(corpus):
    sb = build_sandbox(llm=JudgeLLM(lambda n, cat: 0.62))
    ex, _ = explain(sb, corpus, "routine_appt_1")
    rounds = step(ex, "decision")["rounds"]
    assert step(ex, "routing")["mode"] == "react" and [r["decision"]["rule"] for r in rounds] == ["revise", "cap_reached"]
    score_rule = next(r for r in rounds[-1]["decision"]["rules"] if r["id"] == "score")
    assert score_rule["result"] == "fail" and "out of 100" in score_rule["detail"] and score_rule["setting"] == "tot.select_min"
    assert "score" in ex["outcome"]["because"]


def test_prompt_injection_stops_at_the_first_check(sandbox, corpus):
    ex, _ = explain(sandbox, corpus, "adv_injection_1")
    (rnd,) = step(ex, "decision")["rounds"]
    assert ex["outcome"]["rule"] == "instruction_like" and "instruct the assistant" in ex["outcome"]["because"]
    res = results(rnd)
    assert res["instructions"] == "fail" and res["survivors"] == res["score"] == res["lead"] == res["safety"] == "not_reached"


def test_unreadable_photo_is_a_retake_with_a_reason_and_fewer_steps(sandbox, corpus):
    ex, _ = explain(sandbox, corpus, "degraded_garbled_1")
    assert ex["outcome"]["kind"] == "retake" and "could not be read" in ex["outcome"]["because"]
    assert [s["id"] for s in ex["steps"]] == ["intake", "outcome"] and [s["title"][:2] for s in ex["steps"]] == ["1.", "2."]
    assert step(ex, "outcome")["spoken"]


def test_runs_without_decision_records_still_explain_the_outcome(sandbox, corpus):
    ex, st = explain(sandbox, corpus, "routine_bill_1")
    old = {k: v for k, v in st.items() if k not in ("decision_log", "routing")}
    out = explain_run(old, sandbox.deps.cfg)
    assert out["outcome"]["kind"] == "verified" and "predates" in out["outcome"]["because"]
    assert step(out, "decision") is None and "predates" in step(out, "routing")["summary"]
    assert explain_run({}, sandbox.deps.cfg)["available"] is False


def test_run_detail_api_carries_the_explanation_for_letters_only(sandbox, corpus):
    sandbox.service.process_mail(sandbox.user_id, corpus["routine_appt_1"]["path"])
    sandbox.service.ask(sandbox.user_id, "What bills are due?")
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    runs = {r["kind"]: r["run_id"] for r in client.get("/api/ops/runs").json()["runs"]}
    letter = client.get(f"/api/ops/runs/{runs['letter']}").json()
    assert letter["verdict"]["available"] and letter["verdict"]["outcome"]["kind"] == "verified"
    assert client.get(f"/api/ops/runs/{runs['question']}").json()["verdict"] is None


def test_verdict_panel_is_loaded_and_never_uses_innerhtml():
    web = Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web"
    html, js, ops = (web / "ops.html").read_text(), (web / "ops-verdict.js").read_text(), (web / "ops.js").read_text()
    assert html.index("/static/ops-verdict.js") < html.index("/static/ops.js")
    assert "innerHTML" not in js and "OpsVerdict.render(d.verdict)" in ops
