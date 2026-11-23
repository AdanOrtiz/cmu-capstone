"""Actions are reconciled against the real calendar, not treated as done because a record says so."""
import sqlite3
import threading
import time

import pytest

from mailassistant.agents.action import action_hash
from mailassistant.evalkit import build_sandbox
from mailassistant.memory.db import AppDB


def state_of(sb, res):
    return dict(sb.service.graph.get_state(sb.service._config(res["thread_id"])).values)


def amounts(sb):
    return sorted(e["amount"] for e in sb.calendar.events.values())


def run(sb, corpus, key, user=None):
    return sb.service.process_mail(user or sb.user_id, corpus[key]["path"])


def correct(sb, res, field, value):
    return sb.service.feedback(sb.user_id, res["document_id"], "correct", field, value)


# ---- A -> B -> A ------------------------------------------------------------------------------------------------------
def test_correcting_a_value_and_then_correcting_it_back_restores_the_original(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    assert amounts(sandbox) == ["$82.14"]
    assert [a["status"] for a in correct(sandbox, res, "amount", "$90.00")["action_results"]] == ["updated"]
    assert amounts(sandbox) == ["$90.00"]
    back = correct(sandbox, res, "amount", "$82.14")
    assert amounts(sandbox) == ["$82.14"]                                   # the calendar ends at A
    assert [a["status"] for a in back["action_results"]] == ["updated"]     # and the action says it changed something
    assert len(sandbox.calendar.events) == 1 and len(sandbox.mcp.write_calls("calendar")) == 3  # create, update, update


def test_a_longer_chain_of_corrections_always_ends_at_the_last_one(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    for value in ("$90.00", "$100.00", "$82.14", "$90.00", "$82.14"):
        correct(sandbox, res, "amount", value)
        assert amounts(sandbox) == [value] and len(sandbox.calendar.events) == 1


def test_date_and_time_corrections_round_trip_too(sandbox, corpus):
    res = run(sandbox, corpus, "routine_appt_1")
    event = next(iter(sandbox.calendar.events.values()))
    original = (event["date"], event["time"])
    correct(sandbox, res, "date", "2026-03-18")
    correct(sandbox, res, "time", "11:15")
    assert (event["date"], event["time"]) == ("2026-03-18", "11:15")
    correct(sandbox, res, "date", original[0])
    correct(sandbox, res, "time", original[1])
    assert (event["date"], event["time"]) == original and len(sandbox.calendar.events) == 1


# ---- identical retry: one effect ----------------------------------------------------------------------------------------
def test_running_the_same_action_again_changes_nothing(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = state_of(sandbox, res)
    writes_before = len(sandbox.mcp.write_calls("calendar"))
    for _ in range(3):
        out = sandbox.service.action.execute_verified(st)
        assert [a["status"] for a in out["action_results"]] == ["skipped_duplicate"]
    assert len(sandbox.calendar.events) == 1 and len(sandbox.mcp.write_calls("calendar")) == writes_before


def test_the_ledger_records_what_each_action_owns_and_its_current_state(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    (row,) = sandbox.deps.db.ledger_for(res["document_id"], "calendar.create_event")
    event = next(iter(sandbox.calendar.events.values()))
    assert (row["slot"], row["status"], row["resource_id"], row["version"]) == ("calendar.create_event#0", "done", event["id"], 1)
    assert row["desired_hash"] == action_hash("calendar.create_event", row["desired"]) and row["desired"]["amount"] == "$82.14"
    assert event["metadata"] == {"document_id": res["document_id"], "user_id": sandbox.user_id, "slot": "calendar.create_event#0"}
    correct(sandbox, res, "amount", "$90.00")
    (row,) = sandbox.deps.db.ledger_for(res["document_id"], "calendar.create_event")
    assert row["version"] == 2 and row["desired"]["amount"] == "$90.00" and row["resource_id"] == event["id"] and row["claim_token"] is None


# ---- the calendar is the truth ------------------------------------------------------------------------------------------------
def test_an_event_that_drifted_from_the_ledger_is_put_back(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    event = next(iter(sandbox.calendar.events.values()))
    event["amount"] = "$1.00"                                                # edited behind the assistant's back
    out = sandbox.service.action.execute_verified(state_of(sandbox, res))
    assert [a["status"] for a in out["action_results"]] == ["updated"] and event["amount"] == "$82.14"


def test_an_event_deleted_from_the_calendar_is_created_again(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    sandbox.calendar.events.clear()
    out = sandbox.service.action.execute_verified(state_of(sandbox, res))
    assert [a["status"] for a in out["action_results"]] == ["done"] and amounts(sandbox) == ["$82.14"]


# ---- failure: no success record ---------------------------------------------------------------------------------------------
def test_a_failed_write_never_leaves_a_success_record_and_a_retry_completes(sandbox, corpus):
    sandbox.calendar.fail_next = 50                                          # every attempt (and retry) fails
    res = run(sandbox, corpus, "routine_bill_1")
    assert sandbox.calendar.events == {}
    (row,) = sandbox.deps.db.ledger_for(res["document_id"])
    assert row["status"] == "failed" and row["claim_token"] is None and row["resource_id"] is None and row["detail"]
    assert sandbox.deps.db.actions_for(res["document_id"], "calendar.create_event") == []   # nothing recorded as done
    sandbox.calendar.fail_next = 0                                           # the backend recovers
    out = sandbox.service.action.execute_verified(state_of(sandbox, res))
    assert [a["status"] for a in out["action_results"]] == ["done"] and amounts(sandbox) == ["$82.14"]
    assert sandbox.deps.db.ledger_for(res["document_id"])[0]["status"] == "done"


def test_a_write_that_reads_back_wrong_is_not_recorded_as_success(sandbox, corpus):
    sandbox.calendar.corrupt_all_creates = {"date": "2030-01-01"}
    res = run(sandbox, corpus, "routine_bill_1")
    (row,) = sandbox.deps.db.ledger_for(res["document_id"])
    assert row["status"] == "failed" and sandbox.calendar.events == {} and sandbox.deps.db.actions_for(res["document_id"]) == []


# ---- simultaneous operations -----------------------------------------------------------------------------------------------
def test_two_simultaneous_confirmations_make_one_calendar_entry(sandbox, corpus):
    res = run(sandbox, corpus, "routine_appt_1")
    st = state_of(sandbox, res)
    sandbox.calendar.events.clear()
    sandbox.deps.db.clear_tables(["action_ledger", "actions"])               # as if the letter had not been acted on yet
    original = sandbox.calendar.call_tool

    def slow(name, args):
        if name == "create_event":
            time.sleep(0.2)                                                  # widen the window in which a second writer could slip in
        return original(name, args)

    sandbox.calendar.call_tool = slow
    barrier, outcomes = threading.Barrier(2), []

    def worker():
        barrier.wait()
        outcomes.append([a["status"] for a in sandbox.service.action.execute_verified(dict(st))["action_results"]])

    threads = [threading.Thread(target=worker) for _ in range(2)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert len(sandbox.calendar.events) == 1
    assert sorted(o[0] for o in outcomes) == ["done", "skipped_duplicate"]


def test_a_live_claim_blocks_other_writers_until_it_is_released(sandbox):
    db = sandbox.deps.db
    first = db.claim_action("doc", "calendar.create_event#0", "calendar.create_event", {"a": 1}, "h1", "token-1")
    assert first == {"state": "claimed", "previous": None}
    assert db.claim_action("doc", "calendar.create_event#0", "calendar.create_event", {"a": 1}, "h1", "token-2", wait_s=0.1)["state"] == "busy"
    assert db.finish_action("doc", "calendar.create_event#0", "token-2", "done") is False          # only the holder can finish
    assert db.finish_action("doc", "calendar.create_event#0", "token-1", "done", "evt-1") is True
    second = db.claim_action("doc", "calendar.create_event#0", "calendar.create_event", {"a": 2}, "h2", "token-2")
    assert second["state"] == "claimed" and second["previous"]["status"] == "done" and second["previous"]["resource_id"] == "evt-1"


def test_a_crashed_writers_claim_expires_and_its_half_done_write_is_found_not_repeated(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = state_of(sandbox, res)
    doc = res["document_id"]
    sandbox.deps.db._exec("UPDATE action_ledger SET status='pending', claim_token='dead', claimed_at=? WHERE document_id=?", (time.time() - 10_000, doc))
    out = sandbox.service.action.execute_verified(st)              # the event exists (the crash came after the write): it is adopted
    assert [a["status"] for a in out["action_results"]] == ["skipped_duplicate"] and len(sandbox.calendar.events) == 1
    assert sandbox.deps.db.ledger_for(doc)[0]["status"] == "done"


# ---- duplicate and conflict rules --------------------------------------------------------------------------------------------
def test_an_identical_letter_from_the_same_person_is_still_a_duplicate(sandbox, corpus):
    run(sandbox, corpus, "adv_dup_a")
    second = run(sandbox, corpus, "adv_dup_b")
    assert len(sandbox.calendar.events) == 1
    assert [a["status"] for a in second["action_results"] if a["tool"] == "calendar.create_event"] == ["skipped_duplicate"]


def test_two_people_with_the_same_appointment_each_get_their_own_event(corpus):
    sb = build_sandbox()
    sb.deps.profiles.set_caregivers("user-b", [{"name": "B", "email": "maria@family.example"}])
    a = sb.service.process_mail("user-a", corpus["routine_appt_1"]["path"])
    b = sb.service.process_mail("user-b", corpus["routine_appt_1"]["path"])
    assert [x["status"] for x in a["action_results"] if x["tool"] == "calendar.create_event"] == ["done"]
    assert [x["status"] for x in b["action_results"] if x["tool"] == "calendar.create_event"] == ["done"]
    assert sorted((e["metadata"]["user_id"]) for e in sb.calendar.events.values()) == ["user-a", "user-b"]


def test_one_persons_event_never_creates_a_conflict_for_another(corpus):
    sb = build_sandbox()
    sb.deps.profiles.set_caregivers("user-b", [{"name": "B", "email": "maria@family.example"}])
    sb.service.process_mail("user-a", corpus["adv_conflict_a"]["path"])
    other = sb.service.process_mail("user-b", corpus["adv_conflict_a"]["path"])   # same date and time, different person
    assert "conflict" not in [x["status"] for x in other["action_results"]] and len(sb.calendar.events) == 2


def test_a_conflict_for_the_same_person_still_goes_to_the_care_team(sandbox, corpus):
    run(sandbox, corpus, "adv_conflict_a")
    b = run(sandbox, corpus, "adv_conflict_b")
    assert len(sandbox.calendar.events) == 1 and b["escalation_sent"] and sandbox.deps.db.ledger_for(b["document_id"])[0]["status"] == "conflict"


def test_two_bills_with_the_same_title_and_date_but_different_amounts_are_not_duplicates(sandbox, corpus):
    first = run(sandbox, corpus, "routine_bill_1")
    st = state_of(sandbox, first)
    sel = dict(st["selected"])
    sel["proposed_actions"] = [{"tool": "calendar.create_event", "args": {**sel["proposed_actions"][0]["args"], "amount": "$150.00"}}]
    other = {**st, "selected": sel, "doc_meta": {**st["doc_meta"], "document_id": "another-letter"}}
    out = sandbox.service.action.execute_verified(other)
    assert [a["status"] for a in out["action_results"]] == ["done"] and amounts(sandbox) == ["$150.00", "$82.14"]


# ---- email actions ------------------------------------------------------------------------------------------------------------------
def test_an_identical_care_team_email_is_sent_once_and_a_changed_one_is_sent_again(sandbox, corpus):
    res = run(sandbox, corpus, "adv_irs_giftcard_1")
    st = state_of(sandbox, res)
    assert [a["tool"] for a in st["selected"]["proposed_actions"]] == ["email.send"]
    sent = len(sandbox.email.outbox)
    assert [a["status"] for a in sandbox.service.action.execute_verified(st)["action_results"]] == ["skipped_duplicate"]
    assert len(sandbox.email.outbox) == sent
    sel = dict(st["selected"])
    sel["proposed_actions"] = [{"tool": "email.send", "args": {**sel["proposed_actions"][0]["args"], "body": "A different note."}}]
    assert [a["status"] for a in sandbox.service.action.execute_verified({**st, "selected": sel})["action_results"]] == ["done"]
    assert len(sandbox.email.outbox) == sent + 1


# ---- databases from before the ledger -------------------------------------------------------------------------------------------------
def test_old_action_records_become_ledger_rows_so_their_event_ids_are_not_lost(tmp_path):
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE actions (document_id TEXT NOT NULL, action_hash TEXT NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL, "
                "result TEXT NOT NULL, ts REAL NOT NULL, PRIMARY KEY (document_id, action_hash))")
    rows = [("d1", "hA", "calendar.create_event", '{"title": "Pay bill", "amount": "$82.14"}', '{"status": "done", "event_id": "evt-7"}', 1.0),
            ("d1", "hB", "calendar.create_event", '{"title": "Pay bill", "amount": "$90.00"}', '{"status": "updated", "event_id": "evt-7"}', 2.0),
            ("d1", "hE", "email.send", '{"subject": "s"}', '{"status": "done"}', 3.0)]
    con.executemany("INSERT INTO actions VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    db = AppDB(path)
    cal = db.ledger_for("d1", "calendar.create_event")
    assert len(cal) == 1 and cal[0]["resource_id"] == "evt-7" and cal[0]["desired_hash"] == "hB" and cal[0]["desired"]["amount"] == "$90.00"   # the newest wins
    assert [r["slot"] for r in db.ledger_for("d1")] == ["calendar.create_event#0", "email.send#0"]
    assert len(AppDB(path).ledger_for("d1")) == 2                             # opening it again does not duplicate anything


def test_the_ledger_is_part_of_a_reset(sandbox, corpus):
    from mailassistant import reset as data_reset

    res = run(sandbox, corpus, "routine_bill_1")
    assert data_reset.preview(sandbox.service)["letters"]["counts"]["action_ledger"] == 1
    data_reset.reset(sandbox.service)
    assert sandbox.deps.db.ledger_for(res["document_id"]) == []


# ---- duplicate scans across documents, and obsolete actions ----------------------------------------------------------------
import copy


def twin_states(sb, corpus):
    """One verified bill, as two different documents of the same user (a letter scanned twice)."""
    res = run(sb, corpus, "routine_bill_1")
    st = state_of(sb, res)
    sb.calendar.events.clear()
    sb.deps.db.clear_tables(["action_ledger", "actions"])
    other = copy.deepcopy(st)
    other["doc_meta"]["document_id"] = "second-scan-of-the-same-bill"
    return st, other


def test_the_same_bill_scanned_twice_at_once_makes_one_reminder(sandbox, corpus):
    first, second = twin_states(sandbox, corpus)
    real, local, barrier, outcomes = sandbox.calendar.call_tool, threading.local(), threading.Barrier(2), []

    def hold_first_snapshot(name, args):
        out = real(name, args)
        if name == "list_events" and not getattr(local, "held", False):
            local.held = True                                                # each worker's FIRST read: both reads happen before either write
            try:
                barrier.wait(0.7)
            except threading.BrokenBarrierError:
                pass
        return out

    sandbox.calendar.call_tool = hold_first_snapshot
    jobs = [threading.Thread(target=lambda s=s: outcomes.append([a["status"] for a in sandbox.service.action.execute_verified(s)["action_results"]]))
            for s in (first, second)]
    [j.start() for j in jobs]
    [j.join(20) for j in jobs]
    assert len(sandbox.calendar.events) == 1, f"{len(sandbox.calendar.events)} reminders: the duplicate check and the write were not one step"
    assert sorted(o[0] for o in outcomes) == ["done", "skipped_duplicate"]


def test_different_people_with_the_same_bill_at_once_each_get_their_reminder(sandbox, corpus):
    first, second = twin_states(sandbox, corpus)
    second["user_id"] = "someone-else"
    out = [sandbox.service.action.execute_verified(s)["action_results"][0]["status"] for s in (first, second)]
    assert out == ["done", "done"] and len(sandbox.calendar.events) == 2


def extra_event():
    return {"tool": "calendar.create_event", "args": {"title": "Pay Water bill", "date": "2026-04-02", "time": None, "amount": "$10.00"}}


def with_actions(st, actions):
    out = copy.deepcopy(st)
    out["selected"]["proposed_actions"] = actions
    return out


def statuses(out):
    return [(r["tool"], r["status"]) for r in out["action_results"]]


def test_an_action_that_is_no_longer_desired_is_not_silently_left_as_current(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = state_of(sandbox, res)
    assert len(sandbox.calendar.events) == 1
    out = sandbox.service.action.execute_verified(with_actions(st, []))
    assert statuses(out) == [("calendar.delete_event", "needs_review")] and "no longer" in out["action_results"][0]["detail"]
    assert len(sandbox.calendar.events) == 1                                  # not deleted without the approval policy's say-so ...
    assert out["escalation_sent"] and "Mail assistant needs your help" in sandbox.email.outbox[-1]["subject"]   # ... but the care team is told
    (row,) = sandbox.deps.db.ledger_for(res["document_id"], "calendar.create_event")
    assert row["status"] == "obsolete" and row["resource_id"]                  # and the ledger remembers the event it still owns


def test_with_caregiver_approval_the_obsolete_event_is_retracted_and_read_back(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = {**state_of(sandbox, res), "caregiver_approved": True}
    out = sandbox.service.action.execute_verified(with_actions(st, []))
    assert statuses(out) == [("calendar.delete_event", "retracted")] and sandbox.calendar.events == {}
    assert not out["escalation_sent"]
    (row,) = sandbox.deps.db.ledger_for(res["document_id"], "calendar.create_event")
    assert row["status"] == "retracted"
    again = sandbox.service.action.execute_verified(with_actions(st, []))          # nothing left to do the second time
    assert again["action_results"] == []


def test_a_retraction_the_calendar_refuses_is_reported_not_claimed(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = {**state_of(sandbox, res), "caregiver_approved": True}
    sandbox.calendar.fail_next = 50
    out = sandbox.service.action.execute_verified(with_actions(st, []))
    assert statuses(out) == [("calendar.delete_event", "failed")] and len(sandbox.calendar.events) == 1
    assert out["escalation_sent"] or out["saved_for_care_team"]


def test_shrinking_the_desired_set_keeps_the_remaining_action_on_its_own_event(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = state_of(sandbox, res)
    bill = st["selected"]["proposed_actions"][0]
    sandbox.service.action.execute_verified(with_actions(st, [bill, extra_event()]))
    assert len(sandbox.calendar.events) == 2
    out = sandbox.service.action.execute_verified(with_actions(st, [extra_event()]))         # the bill is gone, the water bill remains
    assert ("calendar.create_event", "skipped_duplicate") in statuses(out) and ("calendar.delete_event", "needs_review") in statuses(out)
    assert sorted(e["title"] for e in sandbox.calendar.events.values()) == sorted(["Pay City Electric Company bill", "Pay Water bill"]) or len(sandbox.calendar.events) == 2
    assert not any(e["title"] == "Pay Water bill" and e["amount"] != "$10.00" for e in sandbox.calendar.events.values())   # not rewritten into the bill


def test_reordering_the_desired_actions_changes_nothing(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = state_of(sandbox, res)
    bill = st["selected"]["proposed_actions"][0]
    sandbox.service.action.execute_verified(with_actions(st, [bill, extra_event()]))
    writes = len(sandbox.mcp.write_calls("calendar"))
    out = sandbox.service.action.execute_verified(with_actions(st, [extra_event(), bill]))
    assert statuses(out) == [("calendar.create_event", "skipped_duplicate")] * 2                # no conflict, no swap
    assert len(sandbox.mcp.write_calls("calendar")) == writes and len(sandbox.calendar.events) == 2


def test_a_corrected_action_still_updates_its_own_event_in_place(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    out = correct(sandbox, res, "amount", "$90.00")
    assert [a["status"] for a in out["action_results"]] == ["updated"] and len(sandbox.calendar.events) == 1


def test_a_retraction_that_the_calendar_accepted_but_did_not_perform_is_not_claimed(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    st = {**state_of(sandbox, res), "caregiver_approved": True}
    real = sandbox.calendar.call_tool
    sandbox.calendar.call_tool = lambda name, args: {"ok": True} if name == "delete_event" else real(name, args)   # says yes, does nothing
    out = sandbox.service.action.execute_verified(with_actions(st, []))
    assert statuses(out) == [("calendar.delete_event", "failed")] and "still on the calendar" in out["action_results"][0]["detail"]
    (row,) = sandbox.deps.db.ledger_for(res["document_id"], "calendar.create_event")
    assert row["status"] == "obsolete" and len(sandbox.calendar.events) == 1


def test_an_amount_the_model_wrote_without_the_dollar_sign_is_stored_in_the_one_spelling(corpus):
    """Observed with the real local models: "82.14" for a bill printed as "$82.14"."""
    from mailassistant.llm_offline import RuleBasedLLM

    class NoDollarSign(RuleBasedLLM):
        def complete_json(self, role, system, payload, **kw):
            out = super().complete_json(role, system, payload, **kw)

            def strip(node):
                if isinstance(node, dict):
                    return {k: (v.replace("$", "") if k == "amount" and isinstance(v, str) else strip(v)) for k, v in node.items()}
                return [strip(x) for x in node] if isinstance(node, list) else node
            return strip(out)

    from mailassistant.evalkit import build_sandbox

    sb = build_sandbox(llm=NoDollarSign())
    run(sb, corpus, "routine_bill_1")
    assert amounts(sb) == ["$82.14"]
