"""Delivery of care-team emails that could not be sent when they were first attempted.

State machine for a queued email (table `retry_queue`):

    pending ──claim──▶ in_progress ──sent──▶ delivered
       ▲                    │
       └──── failed attempt ┴──▶ pending (next_attempt_at = backoff) ──▶ failed (attempts used up: visible, manual retry)

Every attempt carries the row's dedupe key to the email backend, so an attempt whose result is unknown (the process died
after the message was accepted) is safe to repeat: the backend returns the earlier message instead of sending another.
"""
from __future__ import annotations

import time
import uuid
from typing import Optional

from .mcp.client import MCPError, ToolNotAllowed
from .observability import log
from .safety import policy


class DeliveryWorker:
    def __init__(self, deps):
        self.deps = deps

    @property
    def cfg(self):
        return self.deps.cfg.delivery

    def backoff(self, attempts_so_far: int) -> float:
        """Seconds to wait after the given number of failed attempts: doubles each time, up to a ceiling."""
        return min(self.cfg.backoff_s * (2 ** max(attempts_so_far - 1, 0)), self.cfg.max_backoff_s)

    def process_due(self, *, now: Optional[float] = None, limit: int = 50) -> dict:
        """Try every delivery that is due. Safe to call from several places at once: each row is claimed atomically, and an attempt
        runs under the same per-letter lock as delete / scam / correction, so a letter's deletion and its email cannot overlap."""
        db, now = self.deps.db, now if now is not None else time.time()
        out = {"delivered": 0, "retry": 0, "failed": 0, "skipped": 0}
        for row in db.due_deliveries(now, self.cfg.lease_s, limit):
            token = uuid.uuid4().hex
            if not db.claim_delivery(row["id"], now, self.cfg.lease_s, token):
                out["skipped"] += 1  # another worker took it, or it is no longer due
                continue
            with self.deps.coordinator.document(row["document_id"] or f"delivery-{row['id']}"):
                result = self._attempt(row["id"], token)
            out[result] += 1
        return out

    def _attempt(self, delivery_id: int, token: str) -> str:
        d, db = self.deps, self.deps.db
        row = db.get_delivery(delivery_id)  # re-read under the lock: it may have been cancelled while this worker waited
        if row is None or row["state"] != "in_progress" or row["claim_token"] != token:
            return "skipped"
        payload = row["payload"]
        if payload.get("document_id") and db.document_deleted(payload["document_id"]):
            db.cancel_retries(payload["document_id"])  # the letter was deleted: nothing about it may be sent or recorded
            return "skipped"
        ledger = payload.get("ledger") or {}
        if ledger.get("slot") and ledger.get("desired_hash") and payload.get("document_id"):
            # A notice that no longer matches what the slot wants (a newer version was sent or queued, or the notice was removed) is
            # obsolete: it is dropped before any external call, so a waiting A never goes out after B.
            current = next((r for r in db.ledger_for(payload["document_id"], "email.send") if r["slot"] == ledger["slot"]), None)
            if current is None or current["desired_hash"] != ledger["desired_hash"] or current["status"] not in ("queued", "pending"):
                db.drop_delivery(row["id"], token)
                return "skipped"
        care = policy.care_team_emails(d.profiles.load(payload.get("user_id") or ""), d.care_team_fallback)
        if not care:
            return self._fail(row, token, "no care-team address is configured for this user", permanent=True)
        body = {"to": care, "subject": payload.get("subject", "Mail update"), "body": payload.get("body", ""),
                "metadata": {"document_id": payload.get("document_id"), "kind": payload.get("kind", "update"),
                             "dedupe_key": row["dedupe_key"] or f"queue-{row['id']}", "delivery_attempt": row["attempts"] + 1}}
        try:
            res = d.mcp.call("action", "email.send", body, care_team=care)
        except ToolNotAllowed as exc:  # a rule, not an outage: retrying cannot help
            return self._fail(row, token, f"not allowed: {exc}", permanent=True)
        except MCPError as exc:
            return self._fail(row, token, str(exc))
        if db.finish_delivery(row["id"], delivered=True, message_id=res.get("message_id"), token=token) is None:
            log.warning({"event": "delivery_claim_lost", "id": row["id"]})  # sent, but another attempt now owns the bookkeeping
            return "skipped"
        if ledger.get("slot") and payload.get("document_id"):
            # only the slot's current version is completed; an older notice that finally went out must not mark a newer one as sent
            if db.mark_ledger_delivered(payload["document_id"], ledger["slot"], ledger.get("desired_hash")):
                db.record_action(payload["document_id"], row["dedupe_key"] or f"queue-{row['id']}", "email.send",
                                 {"to": care, "subject": body["subject"], "delivered_late": True}, {"message_id": res.get("message_id")})
        log.info({"event": "delivery_succeeded", "id": row["id"], "attempts": row["attempts"] + 1, "deduplicated": bool(res.get("deduplicated"))})
        return "delivered"

    def _fail(self, row: dict, token: str, error: str, *, permanent: bool = False) -> str:
        done = self.deps.db.finish_delivery(
            row["id"], error=error, permanent=permanent, max_attempts=self.cfg.max_attempts,
            next_attempt_at=time.time() + self.backoff(row["attempts"] + 1), token=token)
        if done is None:
            return "skipped"
        log.warning({"event": "delivery_failed", "id": row["id"], "attempts": done["attempts"], "state": done["state"], "error": error[:120]})
        return "failed" if done["state"] == "failed" else "retry"
