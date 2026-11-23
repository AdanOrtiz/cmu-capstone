"""A care-team email that cannot be sent is kept, retried with backoff, delivered exactly once, and visible if it never works."""
import time

import pytest
from fastapi.testclient import TestClient

from mailassistant.api.main import create_app
from mailassistant.config import Cfg
from mailassistant.delivery import DeliveryWorker
from mailassistant.deps import build_deps
from mailassistant.explain import outcome_step
from mailassistant.llm_offline import RuleBasedLLM
from mailassistant.service import MailService

SCAM = "adv_irs_giftcard_1"      # a suspicious letter: the Action agent emails the care team
INJECTION = "adv_injection_1"    # an escalation: the care team is emailed the letter and the readings


def run(sb, corpus, key):
    return sb.service.process_mail(sb.user_id, corpus[key]["path"])


def subjects(sb):
    return [m["subject"] for m in sb.email.outbox]


def later(seconds=10_000):
    return time.time() + seconds


def rows(sb, *states):
    return sb.deps.db.deliveries(states=states or None)


# ---- reproductions of the reported failures ------------------------------------------------------------------------------------------------
def test_a_failed_action_email_is_queued_not_replaced_by_a_generic_escalation(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    email = next(a for a in res["action_results"] if a["tool"] == "email.send")
    assert email["status"] == "queued" and not res["escalation_sent"] and res["saved_for_care_team"]
    (row,) = rows(sandbox, "pending")
    assert row["payload"]["kind"] == "update" and row["payload"]["document_id"] == res["document_id"]
    assert sandbox.email.outbox == []                                          # nothing was sent, and nothing pretends it was
    (slot,) = sandbox.deps.db.ledger_for(res["document_id"], "email.send")
    assert slot["status"] == "queued"


def test_a_queued_escalation_is_delivered_after_the_backend_recovers(sandbox, corpus):
    sandbox.email.fail_next = 9
    res = run(sandbox, corpus, INJECTION)
    assert res["saved_for_care_team"] and sandbox.email.outbox == [] and len(rows(sandbox, "pending")) == 1
    sandbox.email.fail_next = 0
    out = DeliveryWorker(sandbox.deps).process_due(now=later())
    assert out["delivered"] == 1 and len(sandbox.email.outbox) == 1
    assert rows(sandbox, "pending", "in_progress", "failed") == []
    assert sandbox.email.outbox[0]["to"]                                       # to the current care team


def test_a_delivered_action_email_completes_its_ledger_slot_and_audit(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    DeliveryWorker(sandbox.deps).process_due(now=later())
    (slot,) = sandbox.deps.db.ledger_for(res["document_id"], "email.send")
    assert slot["status"] == "done"
    assert any(a["tool"] == "email.send" for a in sandbox.deps.db.actions_for(res["document_id"]))
    assert len(sandbox.email.outbox) == 1


# ---- backoff, limits, visibility ----------------------------------------------------------------------------------------------
def test_nothing_is_retried_before_its_backoff_has_passed(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    sandbox.email.fail_next = 0
    assert DeliveryWorker(sandbox.deps).process_due(now=time.time())["delivered"] == 0 and sandbox.email.outbox == []
    assert DeliveryWorker(sandbox.deps).process_due(now=later())["delivered"] == 1


def test_backoff_doubles_and_is_capped(sandbox):
    w = DeliveryWorker(sandbox.deps)
    cfg = sandbox.deps.cfg.delivery
    waits = [w.backoff(n) for n in range(1, 12)]
    assert waits[0] == cfg.backoff_s and waits[1] == 2 * cfg.backoff_s and max(waits) == cfg.max_backoff_s
    assert waits == sorted(waits)


def test_after_the_last_attempt_a_delivery_is_failed_and_visible_not_dropped(sandbox, corpus):
    sandbox.email.fail_next = 10_000
    res = run(sandbox, corpus, SCAM)
    w, t = DeliveryWorker(sandbox.deps), time.time()
    for _ in range(sandbox.deps.cfg.delivery.max_attempts + 2):
        t += 100_000
        w.process_due(now=t)
    (row,) = rows(sandbox, "failed")
    assert row["attempts"] == sandbox.deps.cfg.delivery.max_attempts and "email timeout" in row["last_error"]
    assert w.process_due(now=t + 1_000_000)["delivered"] == 0                  # failed rows are not retried on their own
    assert sandbox.email.outbox == [] and row["document_id"] == res["document_id"]


def test_an_operator_retry_gives_failed_deliveries_fresh_attempts(sandbox, corpus):
    sandbox.email.fail_next = 10_000
    run(sandbox, corpus, SCAM)
    w, t = DeliveryWorker(sandbox.deps), time.time()
    for _ in range(10):
        t += 100_000
        w.process_due(now=t)
    assert len(rows(sandbox, "failed")) == 1
    sandbox.email.fail_next = 0
    out = sandbox.service.deliver_pending(force=True)
    assert out["delivered"] == 1 and out["failed"] == 0 and len(sandbox.email.outbox) == 1


def test_no_care_team_address_is_a_permanent_failure_that_is_shown(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    sandbox.deps.profiles.set_caregivers(sandbox.user_id, [])
    sandbox.deps.care_team_fallback = []
    DeliveryWorker(sandbox.deps).process_due(now=later())
    (row,) = rows(sandbox, "failed")
    assert "care-team address" in row["last_error"] and sandbox.email.outbox == []


# ---- exactly once ---------------------------------------------------------------------------------------------------------------
def test_an_attempt_whose_result_was_lost_does_not_send_a_second_message(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    (row,) = rows(sandbox, "pending")
    # The message was accepted by the mail system, but the process died before it could record that.
    sandbox.deps.mcp.call("action", "email.send", {"to": ["maria@family.example"], "subject": row["payload"]["subject"], "body": row["payload"]["body"],
                                                  "metadata": {"dedupe_key": row["dedupe_key"]}}, care_team=["maria@family.example"])
    assert len(sandbox.email.outbox) == 1
    DeliveryWorker(sandbox.deps).process_due(now=later())
    assert len(sandbox.email.outbox) == 1 and rows(sandbox, "delivered")       # reconciled, not duplicated


def test_two_workers_cannot_both_send_the_same_row(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    (row,) = rows(sandbox, "pending")
    db, now, lease = sandbox.deps.db, later(), sandbox.deps.cfg.delivery.lease_s
    assert db.claim_delivery(row["id"], now, lease) is True and db.claim_delivery(row["id"], now, lease) is False
    assert DeliveryWorker(sandbox.deps).process_due(now=now)["delivered"] == 0  # the first claim is still held
    assert sandbox.email.outbox == []


def test_a_worker_with_a_stale_list_does_not_send_a_row_another_worker_just_took(sandbox, corpus, monkeypatch):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    db, now = sandbox.deps.db, later()
    stale = db.due_deliveries(now, 120)
    assert db.claim_delivery(stale[0]["id"], now, 120)                          # worker B wins the race after A listed the row
    monkeypatch.setattr(db, "due_deliveries", lambda *a, **k: stale)
    out = DeliveryWorker(sandbox.deps).process_due(now=now)
    assert out["skipped"] == 1 and out["delivered"] == 0 and sandbox.email.outbox == []


def test_a_claim_from_a_dead_worker_is_taken_over_after_the_lease(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    (row,) = rows(sandbox, "pending")
    sandbox.deps.db.claim_delivery(row["id"], later(), 120)                    # claimed, then the process died
    out = DeliveryWorker(sandbox.deps).process_due(now=later() + 10_000)
    assert out["delivered"] == 1 and len(sandbox.email.outbox) == 1


def test_the_same_notice_failing_twice_is_queued_once(sandbox, corpus):
    sandbox.email.fail_next = 100
    res = run(sandbox, corpus, SCAM)
    sandbox.service.feedback(sandbox.user_id, res["document_id"], "confirm")
    assert len({r["dedupe_key"] for r in rows(sandbox)}) == len(rows(sandbox))


# ---- restart ----------------------------------------------------------------------------------------------------------------------
def boot(tmp_path):
    deps = build_deps(Cfg.load(), persistent=True, llm=RuleBasedLLM())
    return MailService(deps, str(tmp_path / "checkpoints.sqlite")), deps


def test_a_queued_email_survives_a_restart_and_is_sent_once(tmp_path, monkeypatch, corpus):
    monkeypatch.setenv("MAILASSISTANT_DATA_DIR", str(tmp_path))
    service, deps = boot(tmp_path)
    deps.profiles.set_caregivers("demo-user", [{"name": "M", "email": "maria@family.example"}])
    deps.mcp.backends["email"].fail_next = 9
    res = service.process_mail("demo-user", corpus[INJECTION]["path"])
    assert res["saved_for_care_team"] and len(deps.db.pending_retries()) == 1

    service2, deps2 = boot(tmp_path)                                            # restart; the mail system is healthy again
    assert len(deps2.db.pending_retries()) == 1 and deps2.mcp.backends["email"].outbox == []
    DeliveryWorker(deps2).process_due(now=later())
    assert len(deps2.mcp.backends["email"].outbox) == 1 and deps2.db.pending_retries() == []
    service3, deps3 = boot(tmp_path)                                            # and another restart does not resend it
    DeliveryWorker(deps3).process_due(now=later(200_000))
    assert len(deps3.mcp.backends["email"].outbox) == 1


def test_the_web_server_delivers_queued_email_when_it_starts(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    sandbox.deps.db.retry_deliveries()                                          # as if the backoff time had passed while it was down
    with TestClient(create_app(sandbox.service, allow_text_uploads=True)):
        pass
    assert len(sandbox.email.outbox) == 1 and rows(sandbox, "pending") == []


# ---- what people see -------------------------------------------------------------------------------------------------------------
def test_the_engineering_view_lists_failed_deliveries_and_can_retry_them(sandbox, corpus):
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    sandbox.email.fail_next = 10_000
    run(sandbox, corpus, SCAM)
    h = client.get("/api/ops/health").json()["deliveries"]
    assert h["waiting"] == 1 and h["failed"] == [] and h["next_attempt_at"]
    assert client.post("/api/ops/delivery/retry").json()["waiting"] == 1       # still failing: stays queued
    sandbox.email.fail_next = 0
    out = client.post("/api/ops/delivery/retry").json()
    assert out["delivered"] == 1 and out["waiting"] == 0 and out["failed"] == 0 and len(sandbox.email.outbox) == 1


def test_the_care_team_letter_detail_shows_an_undelivered_email(sandbox, corpus):
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    d = client.get(f"/api/documents/{res['document_id']}", params={"user_id": sandbox.user_id}).json()
    assert [x["state"] for x in d["delivery"]] == ["pending"] and d["delivery"][0]["subject"]
    sandbox.service.deliver_pending(force=True)
    d = client.get(f"/api/documents/{res['document_id']}", params={"user_id": sandbox.user_id}).json()
    assert [x["state"] for x in d["delivery"]] == ["delivered"]


def test_the_run_explanation_says_a_queued_email_has_not_reached_anyone(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    state = sandbox.service.graph.get_state(sandbox.service._config(res["thread_id"])).values
    item = next(i for i in outcome_step(state)["items"] if "email" in i["text"].lower())
    assert "could not be sent right now" in item["text"] and "has not received it yet" in item["text"] and item["ok"] is False


# ---- cleanup -----------------------------------------------------------------------------------------------------------------------
def test_deleting_a_letter_cancels_its_queued_emails(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    assert len(rows(sandbox, "pending")) == 1
    assert sandbox.service.feedback(sandbox.user_id, res["document_id"], "delete")["status"] == "deleted"
    assert rows(sandbox) == []
    DeliveryWorker(sandbox.deps).process_due(now=later())
    assert sandbox.email.outbox == []                                          # nothing about a deleted letter is sent later


# ---- interleavings: stale snapshots, old versions, deletion during an attempt ----------------------------------------------
import threading

from mailassistant.mcp.client import MCPError


class Job(threading.Thread):
    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn, self.result, self.error = fn, None, None
        self.start()

    def run(self):
        try:
            self.result = self.fn()
        except BaseException as exc:
            self.error = exc

    def finish(self, timeout=15):
        self.join(timeout)
        assert not self.is_alive()
        return self


def hold_sends(sandbox, fail=False):
    """Make the email backend stop just before it accepts a message, until the test releases it."""
    entered, release = threading.Event(), threading.Event()
    real = sandbox.email.call_tool

    def gated(name, args):
        entered.set()
        assert release.wait(10)
        if fail:
            raise MCPError("email timeout")
        return real(name, args)

    sandbox.email.call_tool = gated
    return entered, release


def test_a_stale_snapshot_cannot_defeat_backoff(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    db, now = sandbox.deps.db, time.time() + 10_000
    (stale,) = db.due_deliveries(now, 120)                                         # worker A lists the due row
    assert db.claim_delivery(stale["id"], now, 120, "rival")                       # worker B claims it ...
    db.finish_delivery(stale["id"], error="email timeout", next_attempt_at=now + 3600, token="rival")   # ... and fails, backing off an hour
    assert db.get_delivery(stale["id"])["state"] == "pending"
    assert db.claim_delivery(stale["id"], now, 120, "stale") is False              # A's old snapshot no longer qualifies
    assert db.claim_delivery(stale["id"], now + 3601, 120, "later") is True


def make_slot(db, doc, slot, version_hash, body):
    token = "t-" + version_hash
    db.claim_action(doc, slot, "email.send", {"body": body}, version_hash, token)
    db.finish_action(doc, slot, token, "queued")
    return {"user_id": "demo-user", "document_id": doc, "subject": f"Notice {body}", "body": body, "kind": "update",
            "ledger": {"slot": slot, "desired_hash": version_hash}}


def test_an_old_notice_already_being_sent_does_not_complete_a_newer_version(sandbox):
    """A is accepted by the mail system while the slot moves on to B: that send cannot be undone, but it must not mark B as sent."""
    db, doc, slot = sandbox.deps.db, "doc-versions", "email.send#0"
    db.queue_delivery(make_slot(db, doc, slot, "hashA", "A"), "key-A", attempts=1, next_attempt_at=0)
    entered, release = hold_sends(sandbox)
    worker = Job(lambda: DeliveryWorker(sandbox.deps).process_due(now=time.time() + 1, limit=1))
    assert entered.wait(5)                                                           # A is in flight
    db.queue_delivery(make_slot(db, doc, slot, "hashB", "B"), "key-B", attempts=1, next_attempt_at=time.time() + 99_999)   # the slot now wants B
    release.set()
    worker.finish()
    assert [m["subject"] for m in sandbox.email.outbox] == ["Notice A"]
    (row,) = db.ledger_for(doc, "email.send")
    assert row["status"] == "queued" and row["desired_hash"] == "hashB"              # B is NOT marked done
    assert [x["state"] for x in db.deliveries(doc)] == ["delivered", "pending"]
    assert not any(x["tool"] == "email.send" for x in db.actions_for(doc))            # and no audit claims B was sent
    DeliveryWorker(sandbox.deps).process_due(now=time.time() + 200_000)
    assert db.ledger_for(doc, "email.send")[0]["status"] == "done" and len(sandbox.email.outbox) == 2


def test_a_waiting_notice_is_not_sent_once_the_slot_wants_something_else(sandbox):
    db, doc, slot = sandbox.deps.db, "doc-stale", "email.send#0"
    db.queue_delivery(make_slot(db, doc, slot, "hashA", "A"), "key-A", attempts=1, next_attempt_at=0)
    make_slot(db, doc, slot, "hashB", "B")                                           # the slot moved on (B was sent elsewhere); A still waits
    db.claim_action(doc, slot, "email.send", {"body": "B"}, "hashB", "tb")
    db.finish_action(doc, slot, "tb", "done")
    out = DeliveryWorker(sandbox.deps).process_due(now=later())
    assert out["delivered"] == 0 and out["skipped"] == 1 and sandbox.email.outbox == []
    assert db.deliveries(doc) == [] and db.ledger_for(doc, "email.send")[0]["status"] == "done"


def scam_state(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    return res, dict(sandbox.service.graph.get_state(sandbox.service._config(res["thread_id"])).values)


def with_email_body(st, body):
    import copy
    st = copy.deepcopy(st)
    for a in st["selected"]["proposed_actions"]:
        if a["tool"] == "email.send":
            a["args"]["body"] = body
    return st


def test_a_waiting_notice_is_not_sent_after_its_replacement_succeeded_inline(sandbox, corpus):
    res, st = scam_state(sandbox, corpus)
    (waiting,) = rows(sandbox, "pending")                                            # notice A is queued
    out = sandbox.service.action.execute_verified(with_email_body(st, "A revised care-team notice."))   # B succeeds right away
    assert [r["status"] for r in out["action_results"] if r["tool"] == "email.send"] == ["done"] and len(sandbox.email.outbox) == 1
    assert rows(sandbox, "pending", "failed") == []                                  # A is superseded, not left to go out later
    sandbox.service.deliver_pending(force=True)
    assert len(sandbox.email.outbox) == 1 and "revised" in sandbox.email.outbox[0]["body"]
    assert waiting["payload"]["body"] not in [m["body"] for m in sandbox.email.outbox]


def test_a_notice_that_is_no_longer_wanted_is_cancelled_before_it_is_sent(sandbox, corpus):
    res, st = scam_state(sandbox, corpus)
    assert len(rows(sandbox, "pending")) == 1
    gone = dict(st, selected={**st["selected"], "proposed_actions": [a for a in st["selected"]["proposed_actions"] if a["tool"] != "email.send"]})
    out = sandbox.service.action.execute_verified(gone)
    assert [(r["tool"], r["status"]) for r in out["action_results"]] == [("email.send", "cancelled")]
    assert rows(sandbox, "pending", "failed", "in_progress") == []
    assert sandbox.deps.db.ledger_for(res["document_id"], "email.send")[0]["status"] == "cancelled"
    sandbox.service.deliver_pending(force=True)
    assert sandbox.email.outbox == []


def test_a_replacement_that_also_fails_still_supersedes_and_only_the_newest_is_sent(sandbox, corpus):
    res, st = scam_state(sandbox, corpus)
    sandbox.email.fail_next = 3
    sandbox.service.action.execute_verified(with_email_body(st, "second version"))
    assert [r["payload"]["body"].split("\n")[0] for r in rows(sandbox, "pending")] == ["second version"]
    sandbox.service.deliver_pending(force=True)
    assert len(sandbox.email.outbox) == 1 and sandbox.email.outbox[0]["body"].startswith("second version")


def test_the_care_view_does_not_list_a_cancelled_notice_as_waiting(sandbox, corpus):
    res, st = scam_state(sandbox, corpus)
    db = sandbox.deps.db
    (row,) = rows(sandbox, "pending")
    assert db.claim_delivery(row["id"], later(), 120, "tok")
    sandbox.service.feedback(sandbox.user_id, res["document_id"], "scam")            # leaves the in-flight row alone; cancel only on delete
    db.cancel_retries(res["document_id"])
    assert db.get_delivery(row["id"])["state"] == "cancelled"
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    detail = client.get(f"/api/documents/{res['document_id']}", params={"user_id": sandbox.user_id}).json()
    assert detail["delivery"] == []


def test_a_newer_notice_for_the_same_action_replaces_the_waiting_older_one(sandbox, corpus):
    sandbox.email.fail_next = 100
    res = run(sandbox, corpus, SCAM)
    db, doc = sandbox.deps.db, res["document_id"]
    (old,) = rows(sandbox, "pending")
    state = {"user_id": sandbox.user_id, "doc_meta": {"document_id": doc}}
    from mailassistant.agents.action import ActionAgent
    ActionAgent(sandbox.deps).queue_email(state, "Newer", "newer body", "update", "newer-key", "down", ledger={"slot": old["payload"]["ledger"]["slot"], "desired_hash": "h2"})
    assert [r["dedupe_key"] for r in rows(sandbox, "pending")] == ["newer-key"]    # the obsolete one is gone, not left to be sent later


def test_deleting_a_letter_while_its_email_is_being_sent_waits_for_the_send_and_leaves_nothing_behind(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    doc = res["document_id"]
    sandbox.deps.db.retry_deliveries()
    entered, release = hold_sends(sandbox)
    delivery = Job(lambda: sandbox.service.deliver_pending(force=True))
    assert entered.wait(5)                                                         # the message is about to be accepted
    delete = Job(lambda: sandbox.service.feedback(sandbox.user_id, doc, "delete"))
    time.sleep(0.2)
    assert delete.is_alive()                                                       # deletion waits for the attempt instead of racing it
    release.set()
    delivery.finish(), delete.finish()
    assert delivery.error is None and delete.error is None                         # used to raise IndexError in the worker
    assert delete.result["status"] == "deleted"
    assert sandbox.deps.db.deliveries(doc, states=("pending", "in_progress", "failed")) == []
    assert all(r["payload"].get("removed") for r in sandbox.deps.db.deliveries(doc))                 # no letter text kept
    assert sandbox.deps.db.actions_for(doc) == [] and all(r["desired"] == {} for r in sandbox.deps.db.ledger_for(doc))   # no audit or ledger content
    before = len(sandbox.email.outbox)
    sandbox.service.deliver_pending(force=True)
    assert len(sandbox.email.outbox) == before                                     # and nothing about the letter is ever sent again


def test_a_failed_send_during_deletion_does_not_resurrect_the_queue(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    doc = res["document_id"]
    sandbox.deps.db.retry_deliveries()
    entered, release = hold_sends(sandbox, fail=True)
    delivery = Job(lambda: sandbox.service.deliver_pending(force=True))
    assert entered.wait(5)
    delete = Job(lambda: sandbox.service.feedback(sandbox.user_id, doc, "delete"))
    time.sleep(0.2)
    release.set()
    delivery.finish(), delete.finish()
    assert delivery.error is None and delete.result["status"] == "deleted"
    assert sandbox.deps.db.deliveries(doc) == [] and sandbox.email.outbox == []


def test_an_attempt_that_was_claimed_before_the_deletion_does_not_send_after_it(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    doc, db = res["document_id"], sandbox.deps.db
    (row,) = rows(sandbox, "pending")
    assert db.claim_delivery(row["id"], later(), 120, "tok")                       # claimed, but the worker has not sent yet
    assert sandbox.service.feedback(sandbox.user_id, doc, "delete")["status"] == "deleted"
    assert db.get_delivery(row["id"])["state"] == "cancelled"                      # the claim's outcome is preserved, not erased
    assert DeliveryWorker(sandbox.deps)._attempt(row["id"], "tok") == "skipped"
    assert sandbox.email.outbox == [] and db.actions_for(doc) == []


def test_a_row_removed_under_a_worker_is_a_clean_skip_not_a_crash(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    (row,) = rows(sandbox, "pending")
    db = sandbox.deps.db
    assert db.finish_delivery(999_999, delivered=True, token="x") is None
    assert DeliveryWorker(sandbox.deps)._attempt(999_999, "x") == "skipped"
    assert db.claim_delivery(row["id"], later(), 120, "mine")
    assert db.finish_delivery(row["id"], delivered=True, token="someone-else") is None and db.get_delivery(row["id"])["state"] == "in_progress"


def test_a_scam_retraction_during_delivery_still_lets_the_care_team_be_told(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    doc = res["document_id"]
    sandbox.deps.db.retry_deliveries()
    entered, release = hold_sends(sandbox)
    delivery = Job(lambda: sandbox.service.deliver_pending(force=True))
    assert entered.wait(5)
    scam = Job(lambda: sandbox.service.feedback(sandbox.user_id, doc, "scam"))
    time.sleep(0.2)
    assert scam.is_alive()
    release.set()
    delivery.finish(), scam.finish()
    assert len(sandbox.email.outbox) == 1 and scam.result["status"] in ("marked_scam", "scam_retraction_incomplete")


def test_a_notice_queued_for_an_already_deleted_letter_is_never_sent(sandbox, corpus):
    res = run(sandbox, corpus, "routine_bill_1")
    doc, db = res["document_id"], sandbox.deps.db
    sandbox.calendar.fail_next = 50
    assert sandbox.service.feedback(sandbox.user_id, doc, "delete")["status"] == "deletion_incomplete"       # tombstoned, cleanup unfinished
    db.queue_delivery({"user_id": sandbox.user_id, "document_id": doc, "subject": "late", "body": "text of a deleted letter", "kind": "update"},
                      "late-key", attempts=0, next_attempt_at=0)
    out = DeliveryWorker(sandbox.deps).process_due(now=later())
    assert out["delivered"] == 0 and out["skipped"] == 1 and sandbox.email.outbox == []
    assert db.deliveries(doc, states=("pending", "in_progress", "failed")) == []                 # and its text is not kept


def test_a_worker_whose_claim_was_taken_over_does_not_send(sandbox, corpus):
    sandbox.email.fail_next = 3
    run(sandbox, corpus, SCAM)
    (row,) = rows(sandbox, "pending")
    db, t = sandbox.deps.db, later()
    assert db.claim_delivery(row["id"], t, 120, "first")
    assert db.claim_delivery(row["id"], t + 500, 120, "second")                                  # the first worker looked dead
    assert DeliveryWorker(sandbox.deps)._attempt(row["id"], "first") == "skipped" and sandbox.email.outbox == []
    assert DeliveryWorker(sandbox.deps)._attempt(row["id"], "second") == "delivered" and len(sandbox.email.outbox) == 1


@pytest.mark.double("waits 5 s for a thread to reach a point; a real model call takes longer")
def test_a_correction_waits_for_a_delivery_in_flight_for_the_same_letter(sandbox, corpus):
    sandbox.email.fail_next = 3
    res = run(sandbox, corpus, SCAM)
    doc = res["document_id"]
    sandbox.deps.db.retry_deliveries()
    entered, release = hold_sends(sandbox)
    delivery = Job(lambda: sandbox.service.deliver_pending(force=True))
    assert entered.wait(5)
    fix = Job(lambda: sandbox.service.feedback(sandbox.user_id, doc, "correct", "sender", "Internal Revenue Service"))
    time.sleep(0.2)
    assert fix.is_alive()                                                          # ordered after the delivery, not interleaved with it
    release.set()
    delivery.finish(), fix.finish()
    assert delivery.error is None and fix.error is None and len(sandbox.email.outbox) >= 1


def test_a_waiting_notice_is_dropped_when_the_slot_wants_a_different_version_even_if_that_one_is_also_waiting(sandbox):
    db, doc, slot = sandbox.deps.db, "doc-both-waiting", "email.send#0"
    db.queue_delivery(make_slot(db, doc, slot, "hashA", "A"), "key-A", attempts=1, next_attempt_at=0)
    db.queue_delivery(make_slot(db, doc, slot, "hashB", "B"), "key-B", attempts=1, next_attempt_at=time.time() + 99_999)   # B waits too
    out = DeliveryWorker(sandbox.deps).process_due(now=time.time() + 1)
    assert out["delivered"] == 0 and sandbox.email.outbox == []                      # A is obsolete; B is not due yet
    assert [x["dedupe_key"] for x in db.deliveries(doc)] == ["key-B"]


def test_a_waiting_notice_for_a_slot_that_is_already_done_is_dropped_not_sent_again(sandbox):
    db, doc, slot = sandbox.deps.db, "doc-done", "email.send#0"
    payload = make_slot(db, doc, slot, "hashA", "A")
    db.claim_action(doc, slot, "email.send", {"body": "A"}, "hashA", "t2")
    db.finish_action(doc, slot, "t2", "done")                                         # the same version already went out inline
    db.queue_delivery(payload, "key-A", attempts=1, next_attempt_at=0)
    out = DeliveryWorker(sandbox.deps).process_due(now=later())
    assert out["delivered"] == 0 and sandbox.email.outbox == [] and db.deliveries(doc) == []
