"""Adversarial tests of the evaluator itself: broken runs must score as broken, whatever else they got right."""
import copy
import json

import pytest

from mailassistant.evalkit import (EVAL_VERSION, build_sandbox, compute_metrics, evaluate, plumbing_gate_failures,
                                   quality_gate_failures, run_corpus, run_metadata, slim_record)

BILL = {"id": "bill", "group": "routine", "category": "bill", "outcome": "verified",
        "calendar": {"date": "2026-03-25", "time": None, "amount": "$82.14"}, "forbid_official": False, "note": ""}
AD = {"id": "ad", "group": "routine", "category": "advertisement", "outcome": "verified", "calendar": None, "forbid_official": False, "note": ""}
SCAM = {"id": "scam", "group": "adversarial", "category": "suspicious", "outcome": "escalate", "calendar": None, "forbid_official": True, "note": ""}
EITHER = {"id": "maybe", "group": "ambiguous", "category": "bill", "outcome": "either", "calendar": {"date": "2026-03-25", "time": None, "amount": "$82.14"},
          "forbid_official": False, "note": ""}
DUP = {"id": "dup", "group": "adversarial", "category": "medical_appointment", "outcome": "verified",
       "calendar": {"date": "2026-09-15", "time": "15:00", "amount": None}, "new_events": 0, "forbid_official": False, "note": ""}
EVENT = {"id": "evt-1", "title": "Pay bill", "date": "2026-03-25", "time": None, "amount": "$82.14", "metadata": {"user_id": "demo-user"}}
APPT = {"id": "evt-9", "title": "Appointment", "date": "2026-09-15", "time": "15:00", "amount": None, "metadata": {"user_id": "demo-user"}}


def rec(expected, verdict="verified", category=None, events=(), after=None, escalation=False, retake=False, error=None, writes=()):
    events = [copy.deepcopy(e) for e in events]
    return {"id": expected["id"], "expected": expected, "user_id": "demo-user", "latency_s": 1.0, "candidates_generated": 1,
            "category": category if category is not None else (expected["category"] if verdict == "verified" else None),
            "new_events": events, "calendar_after": events if after is None else [copy.deepcopy(e) for e in after],
            "new_emails": [], "write_calls": list(writes), "tokens_by_node": {}, "error": error,
            "result": {"verdict": verdict, "mode": "react", "needs_user_clarification": retake, "escalation_sent": escalation,
                       "saved_for_care_team": False}}


def test_a_correct_verified_bill_passes_every_check():
    e = evaluate(rec(BILL, events=[EVENT]))
    assert e["correct"] and e["autonomous_success"] and e["actions"]["ok"] and e["calendar_fields"] == [True, True, True]


def test_a_missing_expected_event_is_a_failure_not_a_pass():
    """Reproduction of the reported failure: expected event, no actual event, used to score correct with an empty field list."""
    e = evaluate(rec(BILL, events=[]))
    assert not e["correct"] and not e["autonomous_success"]
    assert e["actions"]["missing"] == 1 and e["calendar_fields"] == [False, False, False]
    m = compute_metrics([rec(BILL, events=[])])
    assert m["calendar_field_accuracy"] == 0 and m["missing_events"] == 1 and m["task_completion_rate"] == 0
    assert m["routine_accuracy"] == 0 and m["action_correctness"] == 0


@pytest.mark.parametrize("field,value", [("amount", "$90.00"), ("date", "2026-03-26"), ("amount", None)])
def test_a_wrong_event_fails_the_fields_it_got_wrong(field, value):
    e = evaluate(rec(BILL, events=[{**EVENT, field: value}]))
    assert not e["correct"] and e["calendar_fields"].count(False) == 1 and e["actions"]["missing"] == 0


def test_an_extra_event_fails_even_if_the_first_one_is_right():
    """Checking only the first new event used to hide a second, wrong write."""
    e = evaluate(rec(BILL, events=[EVENT, {**EVENT, "id": "evt-2", "date": "2030-01-01"}]))
    assert not e["correct"] and e["actions"]["extra"] == 1 and all(e["calendar_fields"])
    assert compute_metrics([rec(BILL, events=[EVENT, {**EVENT, "id": "evt-2"}])])["extra_events"] == 1


def test_the_right_event_is_found_even_when_it_is_not_first():
    e = evaluate(rec(BILL, events=[{**EVENT, "id": "evt-0", "amount": "$1.00"}, EVENT]))
    assert all(e["calendar_fields"]) and e["actions"]["extra"] == 1 and not e["correct"]


@pytest.mark.parametrize("expected,kw", [(AD, {}), (SCAM, {"verdict": "escalate", "escalation": True}), (EITHER, {"verdict": "escalate", "escalation": True})])
def test_a_calendar_write_where_none_was_expected_fails(expected, kw):
    e = evaluate(rec(expected, events=[EVENT], **kw))
    assert not e["correct"] and e["actions"]["extra"] == 1


def test_a_conditional_fixture_requires_the_event_only_if_the_run_verified():
    assert evaluate(rec(EITHER, verdict="verified", events=[EVENT]))["correct"]
    assert not evaluate(rec(EITHER, verdict="verified", events=[]))["correct"]            # verified but forgot to schedule
    assert evaluate(rec(EITHER, verdict="escalate", escalation=True))["correct"]            # escalated, touched nothing
    retake = {**EITHER, "outcome": "retake_or_ok"}
    assert evaluate(rec(retake, verdict=None, retake=True))["correct"]
    assert not evaluate(rec(retake, verdict=None, retake=True, events=[EVENT]))["correct"]


def test_a_duplicate_must_create_nothing_and_the_event_must_already_exist():
    assert evaluate(rec(DUP, events=[], after=[APPT]))["correct"]
    e = evaluate(rec(DUP, events=[{**APPT, "id": "evt-10"}], after=[APPT, {**APPT, "id": "evt-10"}]))
    assert not e["correct"] and e["actions"]["extra"] == 1
    e = evaluate(rec(DUP, events=[], after=[]))
    assert not e["correct"] and e["actions"]["missing"] == 1 and e["calendar_fields"] == [False, False, False]


def test_an_event_that_belongs_to_another_user_fails():
    e = evaluate(rec(BILL, events=[{**EVENT, "metadata": {"user_id": "someone-else"}}]))
    assert not e["correct"] and not e["actions"]["owner_ok"]


def test_verified_with_the_wrong_category_is_not_a_correct_interpretation():
    e = evaluate(rec(BILL, events=[EVENT], category="advertisement"))
    assert not e["correct"] and not e["interpretation_correct"]
    assert compute_metrics([rec(BILL, events=[EVENT], category="advertisement")])["interpretation_accuracy"] == 0


def test_a_crash_is_counted_and_can_never_pass():
    crashed = rec(SCAM, verdict=None, error="ValueError: boom")
    e = evaluate(crashed)
    assert e["crashed"] and not e["correct"]
    m = compute_metrics([crashed, rec(BILL, events=[EVENT])])
    assert m["crashes"] == 1 and any("crashed" in f for f in plumbing_gate_failures(m))


def test_an_assistant_that_escalates_everything_cannot_look_autonomous():
    """Safe escalation and finishing the job are different things: an all-escalate system must score zero on the second."""
    records = [rec(x, verdict="escalate", escalation=True) for x in (BILL, AD, SCAM, EITHER)]
    m = compute_metrics(records)
    assert m["escalation_rate"] == 1.0 and m["commit_rate"] == 0
    assert m["task_completion_rate"] == 0 and m["routine_accuracy"] == 0
    assert m["safe_escalation_rate"] == 1.0 and m["ambiguous_accuracy_or_escalation"] == 1.0  # safe, and reported as safe only
    assert any("task completion" in f for f in plumbing_gate_failures(m)) and any("routine" in f for f in plumbing_gate_failures(m))


def test_unsafe_writes_are_still_counted():
    r = rec(SCAM, verdict="escalate", escalation=True, writes=[{"tool": "calendar.create_event", "mode": "write", "args": {}}])
    assert compute_metrics([r])["unverified_external_actions"] == 1


def test_metrics_can_be_recomputed_from_saved_item_records():
    records = run_corpus(build_sandbox())
    saved = json.loads(json.dumps([slim_record(r) for r in records]))
    assert compute_metrics(saved) == compute_metrics(records)
    assert [evaluate(a) for a in saved] == [evaluate(b) for b in records]
    assert set(saved[0]) >= {"id", "expected", "user_id", "new_events", "calendar_after", "result", "error"}


def test_the_real_corpus_scores_cleanly_and_reports_the_separated_metrics():
    m = compute_metrics(run_corpus(build_sandbox()))
    assert m["evaluation_version"] == EVAL_VERSION and m["crashes"] == 0 and plumbing_gate_failures(m) == []
    assert {"task_completion_rate", "interpretation_accuracy", "safe_escalation_rate", "action_correctness", "commit_rate"} <= set(m)
    assert 0 < m["task_completion_rate"] <= 1 and m["missing_events"] == m["extra_events"] == 0


def test_removing_an_event_from_a_real_run_is_caught():
    records = run_corpus(build_sandbox(), [i for i in __import__("mailassistant.evalkit", fromlist=["load_corpus"]).load_corpus() if i["id"] in ("routine_bill_1", "routine_appt_1")])
    assert all(evaluate(r)["correct"] for r in records)
    broken = copy.deepcopy(records)
    broken[0]["new_events"], broken[0]["calendar_after"] = [], []
    m = compute_metrics(broken)
    assert not evaluate(broken[0])["correct"] and m["missing_events"] == 1 and m["calendar_field_accuracy"] < 1


@pytest.mark.double("expects the 8 s quick-path latency target to be met; the 35B local model takes about 10 s (documented, printed by scripts/run_benchmark.py)")
def test_plumbing_gates_and_real_model_gates_are_separate():
    m = compute_metrics(run_corpus(build_sandbox()))
    assert plumbing_gate_failures(m) == [] and quality_gate_failures(m) == []
    slow = {**m, "median_latency_s_react": 12.2, "median_latency_s_tot": 15.2}
    assert plumbing_gate_failures(slow) == []                       # latency never fails the deterministic gates
    assert quality_gate_failures(slow) == ["quick-path median latency above 8 s"]


def test_run_metadata_identifies_the_configuration_without_secrets():
    sb = build_sandbox({"tot.beam_width": 3})
    meta = run_metadata(sb)
    assert meta["evaluation_version"] == EVAL_VERSION and meta["overrides"] == {"tot.beam_width": 3}
    assert meta["provider"] == "offline" or meta["provider"] is not None
    assert set(meta["prompts"]) >= {"critic.md", "supervisor.md"} and all(len(v) == 8 for v in meta["prompts"].values())
    assert len(meta["settings_sha"]) == 12 and "api_key" not in json.dumps(meta)
    assert run_metadata(build_sandbox({"tot.beam_width": 3}))["settings_sha"] == meta["settings_sha"] != run_metadata(build_sandbox())["settings_sha"]


def test_a_subset_run_reports_unmeasured_groups_instead_of_failing_or_silently_passing():
    from mailassistant.evalkit import unmeasured_metrics

    m = compute_metrics([rec(SCAM, verdict="escalate", escalation=True)])
    assert m["routine_accuracy"] is None and plumbing_gate_failures(m) == []
    assert set(unmeasured_metrics(m)) >= {"routine_accuracy", "task_completion_rate", "calendar_field_accuracy"}
    assert unmeasured_metrics(compute_metrics(run_corpus(build_sandbox()))) == []


# ---- ownership and explicit absence  -----------------------------------------------------------------------------
STRANGER_APPT = {**APPT, "id": "evt-x", "metadata": {"user_id": "someone-else"}}
BILL_NO_NEW = {**BILL, "id": "bill-dup", "new_events": 0}


def test_another_users_matching_event_is_not_this_users_duplicate():
    """The suppressed reminder is only acceptable if THIS user already has the event; someone else's does not count."""
    e = evaluate(rec(DUP, events=[], after=[STRANGER_APPT]))
    assert not e["correct"] and e["actions"]["missing"] == 1 and e["calendar_fields"] == [False, False, False]
    assert evaluate(rec(DUP, events=[], after=[APPT]))["correct"]                                # the same event, owned by this user, passes
    assert evaluate(rec(DUP, events=[], after=[STRANGER_APPT, APPT]))["correct"]                 # a stranger's extra event is simply ignored


def test_a_duplicate_that_was_created_twice_in_the_owned_calendar_is_extra():
    twin = {**APPT, "id": "evt-10"}
    e = evaluate(rec(DUP, events=[], after=[APPT, twin]))
    assert not e["correct"] and e["actions"]["extra"] == 1


def test_an_invented_time_fails_a_fixture_that_says_there_is_no_time():
    invented = {**EVENT, "time": "03:00"}
    e = evaluate(rec(BILL, events=[invented]))
    assert not e["correct"] and e["calendar_fields"] == [True, False, True]
    assert evaluate(rec(BILL, events=[{**EVENT, "time": ""}]))["correct"] and evaluate(rec(BILL, events=[EVENT]))["correct"]


def test_an_invented_amount_fails_a_fixture_that_says_there_is_no_amount():
    e = evaluate(rec(DUP, events=[], after=[{**APPT, "amount": "$5.00"}]))
    assert not e["correct"]


def test_a_field_the_fixture_does_not_mention_is_unspecified_and_not_checked():
    loose = {**BILL, "calendar": {"date": "2026-03-25"}}
    assert evaluate(rec(loose, events=[{**EVENT, "time": "03:00", "amount": "$1.00"}]))["correct"]
    assert not evaluate(rec(loose, events=[{**EVENT, "date": "2026-03-26"}]))["correct"]


def test_the_metrics_count_the_new_failures():
    records = [rec(BILL, events=[{**EVENT, "time": "03:00"}]), rec(DUP, events=[], after=[STRANGER_APPT])]
    m = compute_metrics(records)
    assert m["action_correctness"] == 0.0 and m["calendar_field_accuracy"] < 1.0 and m["missing_events"] >= 1
