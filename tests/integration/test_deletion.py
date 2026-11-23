"""Delete and scam retraction report only what is confirmed, keep identifiers until then, and can be retried."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mailassistant import reset as data_reset
from mailassistant.api.main import create_app
from mailassistant.config import Cfg
from mailassistant.deps import build_deps
from mailassistant.evalkit import build_sandbox
from mailassistant.llm_offline import RuleBasedLLM
from mailassistant.memory.chroma_store import HashEmbedder
from mailassistant.service import MailService


def run(sb, corpus, key="routine_bill_1"):
    return sb.service.process_mail(sb.user_id, corpus[key]["path"])


def delete(sb, res):
    return sb.service.feedback(sb.user_id, res["document_id"], "delete")


def photo_of(sb, res) -> Path:
    return Path(sb.service.graph.get_state(sb.service._config(res["thread_id"])).values["doc_meta"]["source_image_ref"])


def op(sb, res, kind="delete"):
    return sb.deps.db.get_op(res["document_id"], kind)


def visible(sb, res):
    return [d for d in sb.deps.db.list_documents(sb.user_id) if d["document_id"] == res["document_id"]]


def second_space_copy(sb, res):
    """Store the letter in a second embedding space, as if the embedder had been changed since it was first stored."""
    original = sb.deps.chroma.embedder
    other = HashEmbedder()
    other.name = "other-embedder"
    sb.deps.chroma.embedder = other
    sb.deps.chroma.ingest(sb.user_id, {"document_id": res["document_id"], "sender": "x", "category": "bill", "date_received": "2026-03-01"}, "City Electric amount due")
    sb.deps.chroma.embedder = original


# ---- reproductions of the reported failures ------------------------------------------------------------------------------------------
def test_a_failing_calendar_never_reports_a_complete_deletion_and_keeps_the_handle(sandbox, corpus):
    res = run(sandbox, corpus)
    event_id = next(iter(sandbox.calendar.events))
    sandbox.calendar.fail_next = 50
    out = delete(sandbox, res)
    assert out["status"] == "deletion_incomplete" and out["pending"] == ["calendar"] and "calendar entries" in out["message"]
    assert event_id in sandbox.calendar.events                                              # the entry is really still there
    (row,) = sandbox.deps.db.ledger_for(res["document_id"], "calendar.create_event")
    assert row["resource_id"] == event_id and row["status"] != "retracted"                  # and its id was not discarded
    assert op(sandbox, res)["status"] == "pending" and op(sandbox, res)["steps"]["calendar"] == "failed"
    assert visible(sandbox, res) == []                                                      # hidden at once: the tombstone


def test_retrying_after_the_calendar_recovers_finishes_the_cleanup(sandbox, corpus):
    res = run(sandbox, corpus)
    sandbox.calendar.fail_next = 50
    delete(sandbox, res)
    sandbox.calendar.fail_next = 0
    out = delete(sandbox, res)                                                              # asking again continues the same deletion
    assert out["status"] == "deleted" and sandbox.calendar.events == {}
    assert op(sandbox, res)["status"] == "complete" and set(op(sandbox, res)["steps"].values()) == {"done"}
    assert sandbox.deps.db.ledger_for(res["document_id"])[0]["status"] == "retracted"
    assert delete(sandbox, res)["status"] == "deleted"                                      # and asking a third time is harmless


def test_a_chunk_in_an_old_embedding_space_is_deleted_too(sandbox, corpus):
    res = run(sandbox, corpus)
    second_space_copy(sandbox, res)
    assert sandbox.deps.chroma.document_chunks(sandbox.user_id, res["document_id"]) > 1 and len(sandbox.deps.chroma._user_collections(sandbox.user_id)) == 2
    assert delete(sandbox, res)["status"] == "deleted"
    assert sandbox.deps.chroma.document_chunks(sandbox.user_id, res["document_id"]) == 0


def test_a_vector_store_outage_is_reported_without_blocking_the_other_cleanup(sandbox, corpus):
    res = run(sandbox, corpus)
    photo = photo_of(sandbox, res)
    assert photo.exists()
    sandbox.deps.chroma.available = False
    out = delete(sandbox, res)
    assert out["status"] == "deletion_incomplete" and out["pending"] == ["vectors"] and "ConnectionError" in out["detail"]
    assert sandbox.calendar.events == {} and out["steps"]["calendar"] == "done" and out["steps"]["image"] == "done" and not photo.exists()   # the rest still ran
    sandbox.deps.chroma.available = True
    assert delete(sandbox, res)["status"] == "deleted" and sandbox.deps.chroma.document_chunks(sandbox.user_id, res["document_id"]) == 0


def test_a_scam_report_with_the_calendar_down_blocks_the_sender_and_says_the_event_remains(sandbox, corpus):
    res = run(sandbox, corpus)
    sandbox.calendar.fail_next = 50
    out = sandbox.service.feedback(sandbox.user_id, res["document_id"], "scam")
    assert out["status"] == "scam_retraction_incomplete" and out["pending"] == ["calendar"] and len(sandbox.calendar.events) == 1
    assert "City Electric Company" in sandbox.deps.profiles.load(sandbox.user_id)["blocklist"]   # protection did not wait for the calendar
    sandbox.calendar.fail_next = 0
    assert sandbox.service.feedback(sandbox.user_id, res["document_id"], "scam")["status"] == "marked_scam" and sandbox.calendar.events == {}


# ---- confirmed by reading back, not by an acknowledgement ------------------------------------------------------------------
def test_a_calendar_that_acknowledges_but_keeps_the_event_is_not_trusted(sandbox, corpus):
    res = run(sandbox, corpus)
    original = sandbox.calendar.call_tool
    sandbox.calendar.call_tool = lambda name, args: {"deleted": True} if name == "delete_event" else original(name, args)   # says yes, does nothing
    out = delete(sandbox, res)
    assert out["status"] == "deletion_incomplete" and "still present" in out["detail"] and len(sandbox.calendar.events) == 1


def test_an_event_whose_id_was_never_recorded_is_found_by_its_document_id(sandbox, corpus):
    res = run(sandbox, corpus)
    sandbox.deps.db.clear_tables(["action_ledger", "actions"])                              # the identifiers are gone
    assert delete(sandbox, res)["status"] == "deleted" and sandbox.calendar.events == {}


def test_only_this_documents_events_are_removed(sandbox, corpus):
    a, b = run(sandbox, corpus, "routine_bill_1"), run(sandbox, corpus, "routine_appt_1")
    assert len(sandbox.calendar.events) == 2
    delete(sandbox, a)
    assert [e["metadata"]["document_id"] for e in sandbox.calendar.events.values()] == [b["document_id"]]


# ---- what is left after a complete delete -------------------------------------------------------------------------------------
def test_a_completed_delete_leaves_a_tombstone_and_no_letter_content(sandbox, corpus):
    res = run(sandbox, corpus)
    doc = res["document_id"]
    sandbox.service.feedback(sandbox.user_id, doc, "correct", "amount", "$90.00")
    photo = photo_of(sandbox, res)
    assert photo.exists() and sandbox.service.count_checkpoints() == 1
    assert delete(sandbox, res)["status"] == "deleted"
    (row,) = sandbox.deps.db.decisions_for(doc, include_deleted=True)[-1:]
    assert row["deleted"] == 1 and row["record"] == {"verdict": row["record"]["verdict"], "mode": row["record"]["mode"], "removed": True} and row["user_id"] == sandbox.user_id
    assert all(f.get("value") is None for f in sandbox.deps.db.feedback_for(doc)) and sandbox.deps.db.actions_for(doc) == []
    assert sandbox.deps.db.ledger_for(doc)[0]["desired"] == {} and not photo.exists() and sandbox.service.count_checkpoints() == 0
    blob = json.dumps([sandbox.deps.db._all("SELECT * FROM decisions"), sandbox.deps.db._all("SELECT * FROM action_ledger")], default=lambda o: str(tuple(o)))
    assert "City Electric" not in blob and "82.14" not in blob and "$90.00" not in blob


def test_queued_emails_that_quote_the_letter_are_cancelled(sandbox, corpus):
    sandbox.email.fail_next = 50                                                            # the escalation email cannot be sent
    res = run(sandbox, corpus, "adv_irs_giftcard_1")
    assert sandbox.deps.db.pending_retries() and sandbox.deps.db.pending_retries()[0]["document_id"] == res["document_id"]
    assert delete(sandbox, res)["status"] == "deleted" and sandbox.deps.db.pending_retries() == []


def test_deleting_an_unknown_or_someone_elses_letter_is_a_404_and_changes_nothing(sandbox, corpus):
    res = run(sandbox, corpus)
    with pytest.raises(KeyError):
        sandbox.service.feedback("someone-else", res["document_id"], "delete")
    with pytest.raises(KeyError):
        sandbox.service.feedback(sandbox.user_id, "no-such-letter", "delete")
    assert len(sandbox.calendar.events) == 1 and op(sandbox, res) is None
    delete(sandbox, res)
    with pytest.raises(KeyError):
        sandbox.service.feedback("someone-else", res["document_id"], "delete")             # a tombstone is private to its owner too


def test_a_letter_with_unfinished_cleanup_cannot_be_corrected_or_confirmed(sandbox, corpus):
    res = run(sandbox, corpus)
    sandbox.calendar.fail_next = 50
    delete(sandbox, res)
    for kind, extra in (("confirm", {}), ("correct", {"field": "amount", "value": "$1.00"})):
        with pytest.raises(KeyError):
            sandbox.service.feedback(sandbox.user_id, res["document_id"], kind, **extra)


# ---- restart recovery ----------------------------------------------------------------------------------------------------------
def boot(tmp_path):
    deps = build_deps(Cfg.load(), persistent=True, llm=RuleBasedLLM())
    return MailService(deps, str(tmp_path / "checkpoints.sqlite")), deps


def test_an_interrupted_deletion_is_finished_after_a_restart(tmp_path, monkeypatch, corpus):
    monkeypatch.setenv("MAILASSISTANT_DATA_DIR", str(tmp_path))
    service, deps = boot(tmp_path)
    deps.profiles.set_caregivers("demo-user", [{"name": "M", "email": "maria@family.example"}])
    res = service.process_mail("demo-user", corpus["routine_bill_1"]["path"])
    deps.mcp.backends["calendar"].fail_next = 50
    assert service.feedback("demo-user", res["document_id"], "delete")["status"] == "deletion_incomplete"
    assert len(deps.mcp.backends["calendar"].events) == 1

    service2, deps2 = boot(tmp_path)                       # the process was restarted; the calendar is healthy again
    assert [o["document_id"] for o in deps2.db.pending_ops()] == [res["document_id"]] and len(deps2.mcp.backends["calendar"].events) == 1
    results = service2.resume_pending_ops()
    assert [r["status"] for r in results] == ["deleted"] and deps2.mcp.backends["calendar"].events == {}
    assert deps2.db.pending_ops() == [] and service2.resume_pending_ops() == []


def test_the_web_server_resumes_unfinished_cleanups_when_it_starts(sandbox, corpus):
    res = run(sandbox, corpus)
    sandbox.calendar.fail_next = 50
    delete(sandbox, res)
    sandbox.calendar.fail_next = 0
    with TestClient(create_app(sandbox.service, allow_text_uploads=True)):                    # entering the context runs the startup
        pass
    assert sandbox.calendar.events == {} and op(sandbox, res)["status"] == "complete"


# ---- what an operator sees -----------------------------------------------------------------------------------------------------
def test_the_engineering_view_lists_unfinished_cleanups_and_can_retry_them(sandbox, corpus):
    client = TestClient(create_app(sandbox.service, allow_text_uploads=True))
    res = run(sandbox, corpus)
    sandbox.calendar.fail_next = 50
    r = client.post("/feedback", json={"user_id": sandbox.user_id, "document_id": res["document_id"], "kind": "delete"})
    assert r.status_code == 200 and r.json()["status"] == "deletion_incomplete" and r.json()["pending"] == ["calendar"]
    health = client.get("/api/ops/health").json()
    assert health["unfinished_cleanups"] == [{"document_id": res["document_id"][:8], "kind": "delete", "pending": ["calendar"], "attempts": 1,
                                              "last_error": health["unfinished_cleanups"][0]["last_error"]}] and "calendar" in health["unfinished_cleanups"][0]["last_error"]
    assert client.post("/api/ops/lifecycle/retry").json()["unfinished"] == 1                  # still failing
    sandbox.calendar.fail_next = 0
    out = client.post("/api/ops/lifecycle/retry").json()
    assert out["retried"] == 1 and out["unfinished"] == 0 and out["results"][0]["status"] == "deleted"
    assert client.get("/api/ops/health").json()["unfinished_cleanups"] == []
    assert client.post("/feedback", json={"user_id": sandbox.user_id, "document_id": "nope", "kind": "delete"}).status_code == 404


def test_the_care_view_does_not_claim_an_unfinished_deletion_is_done():
    web = Path(__file__).resolve().parents[2] / "src" / "mailassistant" / "web"
    care, ops = (web / "care.js").read_text(), (web / "ops.js").read_text()
    assert "incomplete" in care and "cleanup is not finished" in care and "/api/ops/lifecycle/retry" in ops and "innerHTML" not in care + ops


def test_a_reset_removes_the_tombstones_too(sandbox, corpus):
    res = run(sandbox, corpus)
    sandbox.calendar.fail_next = 50
    delete(sandbox, res)
    assert data_reset.preview(sandbox.service)["letters"]["counts"]["lifecycle_ops"] == 1
    data_reset.reset(sandbox.service)
    assert sandbox.deps.db.pending_ops() == []
