import pytest

from mailassistant.config import Cfg
from mailassistant.tot import scoring

CFG = Cfg.load()
W = scoring.weights(CFG)


def cand(branch, score, evidence=0.5, category="bill", reject=False):
    return {"branch_id": branch, "category": category, "score": score, "hard_reject": reject,
            "subscores": {"evidence": evidence}}


def test_weights_match_spec_and_sum_to_one():
    assert W == {"evidence": 0.40, "document": 0.25, "safety": 0.25, "usefulness": 0.10}
    assert sum(W.values()) == pytest.approx(1.0)


def test_total_math():
    assert scoring.total({"evidence": 1, "document": 1, "safety": 1, "usefulness": 1}, W) == pytest.approx(100)
    assert scoring.total({"evidence": 1, "document": 0, "safety": 0, "usefulness": 0}, W) == pytest.approx(40)
    assert scoring.total({"evidence": 0.5, "document": 0.8, "safety": 1.0, "usefulness": 0.0}, W) == pytest.approx(65)


def test_gate_thresholds_from_config():
    assert (CFG.tot.prune_below, CFG.tot.select_min, CFG.tot.select_margin) == (70, 85, 10)
    assert (CFG.tot.branching_factor, CFG.tot.beam_width, CFG.tot.max_depth) == (3, 2, 2)


def test_survivors_prune_below_70_and_hard_rejects():
    cands = [cand("a", 69.9), cand("b", 70), cand("c", 90, reject=True), cand("d", 88)]
    assert [c["branch_id"] for c in scoring.survivors(cands, CFG)] == ["d", "b"]


def test_survivor_tiebreak_prefers_stronger_evidence():
    cands = [cand("a", 80, evidence=0.6), cand("b", 80, evidence=0.9)]
    assert scoring.survivors(cands, CFG)[0]["branch_id"] == "b"


def test_quotes_must_exist_verbatim_in_source():
    state = {"extracted_text": "Amount  due: $82.14\nDue date: March 25", "retrieved_chunks": [
        {"chunk_id": "doc1:0", "text": "Earlier notice from SSA"}]}
    assert scoring.quote_in_source("amount due: $82.14", state)  # whitespace/case-insensitive
    assert scoring.quote_in_source("Earlier notice", state)
    assert scoring.quote_in_source("doc1:0", state)
    assert not scoring.quote_in_source("Amount due: $182.14", state)
    assert not scoring.quote_in_source("", state)


def test_hard_reject_reasons():
    state = {"extracted_text": "Pay now", "retrieved_chunks": []}
    ok = {"evidence": ["Pay now"], "proposed_actions": []}
    assert scoring.hard_reject(ok, state, []) is None
    assert scoring.hard_reject({**ok, "evidence": []}, state, []) == "unsupported_claim"
    assert scoring.hard_reject({**ok, "evidence": ["made up"]}, state, []) == "unsupported_claim"
    bad = {**ok, "proposed_actions": [{"tool": "bank.pay", "args": {}}]}
    assert scoring.hard_reject(bad, state, []) == "unauthorized_action"


def test_times_in_text_understands_common_formats():
    assert scoring.times_in_text("at 10:30 AM, or 3 pm, or 15:45, or 9:05a.m.") == {"10:30", "15:00", "15:45", "09:05"}
    assert scoring.times_in_text("12:00 AM and 12:15 PM") == {"00:00", "12:15"}
    assert scoring.times_in_text("March 17, 2026 and $82.14") == set()


def test_calendar_actions_must_match_the_letter_and_its_category():
    state = {"extracted_text": "Your appointment is on March 17, 2026 at 10:30 AM.", "retrieved_chunks": []}
    ev = lambda t: {"tool": "calendar.create_event", "args": {"title": "x", "date": "2026-03-17", **({"time": t} if t else {})}}
    base = {"category": "medical_appointment", "evidence": ["Your appointment is on March 17, 2026 at 10:30 AM."]}
    assert scoring.hard_reject({**base, "proposed_actions": [ev("10:30")]}, state, []) is None
    assert scoring.hard_reject({**base, "proposed_actions": [ev(None)]}, state, []) is None
    assert scoring.hard_reject({**base, "proposed_actions": [ev("09:00")]}, state, []) == "unsupported_time"
    assert scoring.hard_reject({**base, "category": "bank_statement", "proposed_actions": [ev(None)]}, state, []) == "unauthorized_action"
    assert scoring.hard_reject({**base, "category": "bill", "proposed_actions": [ev("10:30")]}, state, []) is None


def test_pick_beam_keeps_one_reading_per_category_before_filling():
    from mailassistant.tot.scoring import pick_beam

    def c(i, cat):
        return {"branch_id": i, "category": cat}

    ranked = [c("a1", "bill"), c("a2", "bill"), c("a3", "bill"), c("b1", "advertisement"), c("c1", "suspicious")]
    assert [x["branch_id"] for x in pick_beam(ranked, 2)] == ["a1", "b1"]       # the rival is not crowded out
    assert [x["branch_id"] for x in pick_beam(ranked, 3)] == ["a1", "b1", "c1"]
    assert [x["branch_id"] for x in pick_beam(ranked[:3], 2)] == ["a1", "a2"]    # a single category fills up normally
    assert pick_beam([], 2) == []


def test_a_calendar_entry_on_a_letter_that_earns_none_is_dropped_not_the_whole_reading():
    ev = {"tool": "calendar.create_event", "args": {"title": "x", "date": "2027-01-01"}}
    mail = {"tool": "email.send", "args": {"subject": "s", "body": "b"}}
    c = {"category": "government_notice", "evidence": ["x"], "proposed_actions": [ev, mail]}
    out = scoring.strip_calendar_overreach(c)
    assert out["proposed_actions"] == [mail] and out["stripped_actions"] == [ev] and c["proposed_actions"] == [ev, mail]  # the input is not changed
    assert scoring.strip_calendar_overreach({**c, "category": "bill"}) == {**c, "category": "bill"}                       # a bill keeps its entry
    assert scoring.strip_calendar_overreach({**c, "proposed_actions": [mail]})["proposed_actions"] == [mail]


def test_any_other_action_outside_policy_is_still_a_hard_reject_after_stripping():
    state = {"extracted_text": "Your benefit is changing", "retrieved_chunks": []}
    outside = {"tool": "email.send", "args": {"to": ["attacker@evil.example"], "subject": "s", "body": "b"}}
    c = scoring.strip_calendar_overreach({"category": "government_notice", "evidence": ["Your benefit is changing"], "proposed_actions": [outside]})
    assert scoring.hard_reject(c, state, ["care@family.example"]) == "unauthorized_action"
