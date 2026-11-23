"""Processing, questions, feedback, recovery and reset are coordinated; races are driven with barriers, not sleeps."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

from mailassistant import reset as data_reset
from mailassistant.api.main import create_app
from mailassistant.coordination import Busy, Coordinator, InFlight
from mailassistant.evalkit import build_sandbox
from mailassistant.llm_offline import RuleBasedLLM

USER = "demo-user"


class Gate(RuleBasedLLM):
    """Holds the model call for one role until the test lets it go, so an operation can be frozen half way."""

    def __init__(self):
        super().__init__()
        self.role = None
        self.entered, self.release = threading.Event(), threading.Event()
        self.waiting = 0
        self._guard = threading.Lock()
        self.max_waiting = 0

    def arm(self, role):
        self.role = role
        self.entered.clear()
        self.release.clear()

    def complete_json(self, role, *args, **kw):
        if role == self.role and not self.release.is_set():
            with self._guard:
                self.waiting += 1
                self.max_waiting = max(self.max_waiting, self.waiting)
            self.entered.set()
            try:
                assert self.release.wait(15), "the test never released the gate"
            finally:
                with self._guard:
                    self.waiting -= 1
        return super().complete_json(role, *args, **kw)


class Job(threading.Thread):
    def __init__(self, fn):
        super().__init__(daemon=True)
        self.fn, self.result, self.error = fn, None, None
        self.start()

    def run(self):
        try:
            self.result = self.fn()
        except BaseException as exc:  # reported to the test, not lost in the thread
            self.error = exc

    def finish(self, timeout=15):
        self.join(timeout)
        assert not self.is_alive(), "operation did not finish"
        return self


def wait_until(cond, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture
def rig(corpus):
    gate = Gate()
    sb = build_sandbox(llm=gate)
    return sb, gate, corpus


def empty(sb):
    return (sb.deps.db.list_documents(USER) == [] and sb.calendar.events == {} and sb.email.outbox == []
            and sb.deps.db.list_questions(USER) == [])


# ---- reset versus work that is already running ---------------------------------------------------------------------------------------------
def test_a_forced_reset_waits_for_the_running_letter_so_it_cannot_repopulate_the_stores(rig):
    sb, gate, corpus = rig
    gate.arm("extract")
    letter = Job(lambda: sb.service.process_mail(USER, corpus["routine_appt_1"]["path"]))
    assert gate.entered.wait(5)                                                   # the letter is now frozen inside the intake model
    reset = Job(lambda: data_reset.reset(sb.service, force=True, enabled=True))
    assert wait_until(lambda: sb.deps.coordinator.closed)                         # the gate is shut: reset has begun waiting
    assert reset.is_alive()                                                       # and has NOT cleared anything yet
    gate.release.set()
    letter.finish()
    reset.finish()
    assert letter.error is None and reset.error is None and reset.result["ok"]
    assert empty(sb) and sb.deps.chroma.count_all() == 0 if hasattr(sb.deps.chroma, "count_all") else empty(sb)
    assert sb.deps.coordinator.active == 0 and sb.deps.coordinator.closed is None


def test_work_arriving_during_a_reset_is_refused_not_raced(rig):
    sb, gate, corpus = rig
    gate.arm("extract")
    letter = Job(lambda: sb.service.process_mail(USER, corpus["routine_appt_1"]["path"]))
    assert gate.entered.wait(5)
    reset = Job(lambda: data_reset.reset(sb.service, force=True, enabled=True))
    assert wait_until(lambda: sb.deps.coordinator.closed)
    with pytest.raises(Busy):
        sb.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    with pytest.raises(Busy):
        sb.service.ask(USER, "what bills are due?")
    with pytest.raises(Busy):
        sb.service.feedback(USER, "any-document", "confirm")
    with pytest.raises(Busy):
        sb.service.resume_pending_ops()
    with pytest.raises(Busy):
        sb.service.deliver_pending()
    gate.release.set()
    letter.finish(), reset.finish()
    assert empty(sb)                                                              # nothing the refused calls could have written
    sb.service.process_mail(USER, corpus["routine_bill_1"]["path"])               # and the gate is open again afterwards
    assert not empty(sb)


def test_an_unforced_reset_is_refused_while_work_runs_and_changes_nothing(rig):
    sb, gate, corpus = rig
    gate.arm("extract")
    letter = Job(lambda: sb.service.process_mail(USER, corpus["routine_appt_1"]["path"]))
    assert gate.entered.wait(5)
    with pytest.raises(data_reset.ResetRefused) as exc:
        data_reset.reset(sb.service, enabled=True)
    assert exc.value.status == 409 and "being processed" in str(exc.value)
    assert sb.deps.coordinator.closed is None                                     # a refused reset leaves the gate open
    gate.release.set()
    letter.finish()
    assert not empty(sb)


def test_a_forced_reset_that_cannot_drain_in_time_deletes_nothing_and_reopens(rig, monkeypatch):
    sb, gate, corpus = rig
    sb.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    monkeypatch.setattr(data_reset, "DRAIN_TIMEOUT_S", 0.2)
    gate.arm("extract")
    letter = Job(lambda: sb.service.process_mail(USER, corpus["routine_appt_1"]["path"]))
    assert gate.entered.wait(5)
    with pytest.raises(data_reset.ResetRefused) as exc:
        data_reset.reset(sb.service, force=True, enabled=True)
    assert exc.value.status == 409 and "nothing was deleted" in str(exc.value)
    assert sb.deps.coordinator.closed is None and sb.deps.db.list_documents(USER)  # the earlier letter is still there
    gate.release.set()
    letter.finish()
    assert len(sb.deps.db.list_documents(USER)) == 2


def test_feedback_that_is_running_holds_a_reset_and_cannot_recreate_data_after_it(rig):
    sb, gate, corpus = rig
    res = sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    gate.arm("interpret_react")
    fix = Job(lambda: sb.service.feedback(USER, res["document_id"], "correct", "time", "15:30"))
    assert gate.entered.wait(5)                                                   # the correction is re-running the interpreter
    reset = Job(lambda: data_reset.reset(sb.service, force=True, enabled=True))
    assert wait_until(lambda: sb.deps.coordinator.closed) and reset.is_alive()
    gate.release.set()
    fix.finish(), reset.finish()
    assert fix.error is None and reset.error is None
    assert empty(sb)                                                              # the correction's calendar write was cleared, not left behind


def test_two_resets_at_once_do_not_both_run(rig):
    sb, gate, corpus = rig
    gate.arm("extract")
    letter = Job(lambda: sb.service.process_mail(USER, corpus["routine_appt_1"]["path"]))
    assert gate.entered.wait(5)
    first = Job(lambda: data_reset.reset(sb.service, force=True, enabled=True))
    assert wait_until(lambda: sb.deps.coordinator.closed)
    with pytest.raises(data_reset.ResetRefused) as exc:
        data_reset.reset(sb.service, force=True, enabled=True)
    assert exc.value.status == 409 and "already running" in str(exc.value)
    gate.release.set()
    letter.finish(), first.finish()
    assert first.error is None


# ---- the HTTP surface ------------------------------------------------------------------------------------------------------------------------
def test_the_api_tells_clients_to_retry_while_a_reset_is_in_progress(rig):
    sb, gate, corpus = rig
    client = TestClient(create_app(sb.service, allow_text_uploads=True))
    gate.arm("extract")
    letter = Job(lambda: sb.service.process_mail(USER, corpus["routine_appt_1"]["path"]))
    assert gate.entered.wait(5)
    reset = Job(lambda: client.post("/api/ops/reset", json={"confirm": "RESET", "force": True}))
    assert wait_until(lambda: sb.deps.coordinator.closed)
    data = client.get("/api/ops/data").json()
    assert data["active_runs"] == 1 and "reset" in data["maintenance"]
    r = client.post("/mail", data={"user_id": USER}, files={"image": ("l.txt", b"Dentist appointment on 2026-03-12 at 10:00 AM", "text/plain")})
    assert r.status_code == 503 and r.headers["Retry-After"] == "5" and r.json()["error"] == "maintenance"
    assert client.post("/ask", json={"user_id": USER, "question": "bills?"}).status_code == 503
    assert client.post("/feedback", json={"user_id": USER, "document_id": "x", "kind": "confirm"}).status_code == 503
    gate.release.set()
    letter.finish(), reset.finish()
    assert reset.result.status_code == 200 and empty(sb)


# ---- feedback versus feedback, and versus deletion --------------------------------------------------------------------------------------------
def test_simultaneous_corrections_to_one_letter_are_applied_one_after_the_other(rig):
    sb, gate, corpus = rig
    res = sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    gate.arm("interpret_react")
    first = Job(lambda: sb.service.feedback(USER, res["document_id"], "correct", "time", "15:30"))
    assert gate.entered.wait(5)
    second = Job(lambda: sb.service.feedback(USER, res["document_id"], "correct", "sender", "Riverside Family Clinic"))
    time.sleep(0.2)
    assert gate.waiting == 1 and second.is_alive()                                # the second waits its turn; it is not interleaved
    gate.release.set()
    first.finish(), second.finish()
    assert first.error is None and second.error is None and gate.max_waiting == 1
    state = sb.service.graph.get_state(sb.service._config(res["thread_id"])).values
    assert state["corrections"] == {"time": "15:30", "sender": "Riverside Family Clinic"}   # neither correction overwrote the other
    assert state["run_generation"] == 2
    assert len(sb.calendar.events) == 1 and next(iter(sb.calendar.events.values()))["time"] == "15:30"


def test_a_deletion_that_arrives_during_a_correction_is_applied_after_it_and_nothing_comes_back(rig):
    sb, gate, corpus = rig
    res = sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    gate.arm("interpret_react")
    fix = Job(lambda: sb.service.feedback(USER, res["document_id"], "correct", "time", "15:30"))
    assert gate.entered.wait(5)
    delete = Job(lambda: sb.service.feedback(USER, res["document_id"], "delete"))
    time.sleep(0.2)
    assert delete.is_alive()
    gate.release.set()
    fix.finish(), delete.finish()
    assert delete.result["status"] == "deleted"
    assert sb.calendar.events == {} and sb.deps.db.list_documents(USER) == []     # the corrected entry was removed, not resurrected


def test_a_correction_after_a_deletion_is_not_found_instead_of_recreating_the_letter(rig):
    sb, gate, corpus = rig
    res = sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    assert sb.service.feedback(USER, res["document_id"], "delete")["status"] == "deleted"
    with pytest.raises(KeyError):
        sb.service.feedback(USER, res["document_id"], "correct", "time", "15:30")
    assert sb.calendar.events == {}


def test_operations_on_different_letters_do_not_block_each_other(rig):
    sb, gate, corpus = rig
    a = sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    b = sb.service.process_mail(USER, corpus["routine_bill_1"]["path"])
    gate.arm("interpret_react")
    fix = Job(lambda: sb.service.feedback(USER, a["document_id"], "correct", "time", "15:30"))
    assert gate.entered.wait(5)
    assert sb.service.feedback(USER, b["document_id"], "delete")["status"] == "deleted"   # not held up by the other letter
    gate.release.set()
    fix.finish()


# ---- compound updates ---------------------------------------------------------------------------------------------------------------------------
def test_concurrent_profile_updates_do_not_lose_each_other(sandbox):
    db = sandbox.deps.db
    original = db.save_profile

    def slow_save(user_id, profile):
        time.sleep(0.02)                                                          # widen the read-modify-write window
        original(user_id, profile)

    db.save_profile = slow_save
    senders = [f"Sender {i}" for i in range(10)]
    jobs = [Job(lambda s=s: sandbox.deps.profiles.record_verified(USER, s, "bank_statement")) for s in senders]
    [j.finish() for j in jobs]
    profile = sandbox.deps.profiles.load(USER)
    assert set(senders) <= set(profile["known_senders"]) and set(senders) <= set(profile["banks"])


def test_concurrent_blocklist_and_verify_updates_both_survive(sandbox):
    db = sandbox.deps.db
    original = db.save_profile
    db.save_profile = lambda u, p: (time.sleep(0.02), original(u, p))[1]
    jobs = [Job(lambda: sandbox.deps.profiles.add_to_blocklist(USER, "Bad Sender")), Job(lambda: sandbox.deps.profiles.record_verified(USER, "Good Sender", "bill")),
            Job(lambda: sandbox.deps.profiles.set_caregivers(USER, [{"name": "M", "email": "m@family.example"}]))]
    [j.finish() for j in jobs]
    p = sandbox.deps.profiles.load(USER)
    assert "Bad Sender" in p["blocklist"] and "Good Sender" in p["known_senders"] and p["caregivers"][0]["email"] == "m@family.example"


def test_concurrent_session_turns_are_all_recorded(sandbox):
    db = sandbox.deps.db
    original = db.save_session

    def slow_save(*a, **k):
        time.sleep(0.02)
        original(*a, **k)

    db.save_session = slow_save
    jobs = [Job(lambda i=i: sandbox.deps.session.update("shared-session", f"turn {i}")) for i in range(6)]
    [j.finish() for j in jobs]
    summary, turns = db.get_session("shared-session")
    assert turns == 6 and all(f"turn {i}" in summary for i in range(6))


# ---- the coordinator itself --------------------------------------------------------------------------------------------------------------------
def test_a_failing_operation_still_releases_its_admission():
    c = Coordinator()
    with pytest.raises(RuntimeError):
        with c.admit("x"):
            raise RuntimeError("boom")
    assert c.active == 0
    with c.exclusive(wait=False, timeout=0.1):
        pass


def test_admission_is_reentrant_for_operations_that_call_each_other():
    c = Coordinator()
    with c.admit("outer"):
        with c.admit("inner"):
            assert c.active == 1
        assert c.active == 1
    assert c.active == 0


def test_an_operation_that_is_already_running_may_finish_its_nested_calls_while_a_reset_waits():
    c = Coordinator()
    inside, go, done = threading.Event(), threading.Event(), threading.Event()

    def op():
        with c.admit("outer"):
            inside.set()
            go.wait(5)
            with c.admit("nested"):          # the gate is shut by now, but this operation is already in
                done.set()

    t = Job(op)
    assert inside.wait(5)
    cleared = []

    def maintenance():
        with c.exclusive(wait=True, timeout=5):
            cleared.append(done.is_set())      # the reset runs only after the nested call finished

    r = Job(maintenance)
    assert wait_until(lambda: c.closed)
    go.set()
    t.finish()
    r.finish()
    assert done.is_set() and t.error is None and r.error is None and cleared == [True]


def test_a_reset_cannot_be_started_from_inside_a_running_operation():
    c = Coordinator()
    with c.admit("op"):
        with pytest.raises(RuntimeError):
            with c.exclusive(wait=True, timeout=0.1):
                pass


def test_exclusive_reports_how_much_work_is_running():
    c = Coordinator()
    release = threading.Event()
    def work():
        with c.admit("a"):
            release.wait(5)

    job = Job(work)
    assert wait_until(lambda: c.active == 1)
    with pytest.raises(InFlight) as exc:
        with c.exclusive(wait=False, timeout=0.1):
            pass
    assert exc.value.active == 1 and not exc.value.timed_out
    release.set()
    job.finish()


def test_document_locks_are_released_and_forgotten():
    c = Coordinator()
    with c.document("d1"):
        with c.document("d1"):
            pass
    assert c._docs == {}


def test_startup_recovery_and_a_repeated_delete_never_run_the_same_cleanup_at_once(rig):
    sb, gate, corpus = rig
    res = sb.service.process_mail(USER, corpus["routine_appt_1"]["path"])
    sb.calendar.fail_next = 50
    assert sb.service.feedback(USER, res["document_id"], "delete")["status"] == "deletion_incomplete"
    sb.calendar.fail_next = 0
    original, inside, release, running, peak = sb.service._step, threading.Event(), threading.Event(), [0], [0]
    guard = threading.Lock()

    def slow_step(name, op):
        with guard:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        inside.set()
        release.wait(5)
        try:
            return original(name, op)
        finally:
            with guard:
                running[0] -= 1

    sb.service._step = slow_step
    recovery = Job(sb.service.resume_pending_ops)
    assert inside.wait(5)
    again = Job(lambda: sb.service.feedback(USER, res["document_id"], "delete"))
    time.sleep(0.2)
    assert again.is_alive() and running[0] == 1                                    # the second request waits for the first cleanup
    release.set()
    recovery.finish(), again.finish()
    assert peak[0] == 1 and again.result["status"] == "deleted" and sb.calendar.events == {}
