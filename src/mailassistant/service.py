"""Application service: runs the graph for a photo and applies caregiver feedback."""
from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from .agents.action import ActionAgent
from .agents.retrieval import RetrievalAgent
from .agents.supervisor import SupervisorAgent
from .deps import Deps
from .graph import build_graph
from . import telemetry
from .observability import log
from .validation import validate_correction

FEEDBACK_KINDS = {"confirm", "correct", "delete", "scam"}
# What must be confirmed gone before a document is reported deleted (or its calendar entries reported retracted).
OP_STEPS = {"delete": ("calendar", "vectors", "image", "retries", "checkpoint"), "scam": ("calendar",)}
STEP_LABELS = {"calendar": "calendar entries", "vectors": "stored letter memory", "image": "the photo", "retries": "queued emails",
               "checkpoint": "saved processing state"}


class MailService:
    def __init__(self, deps: Deps, checkpoint_path: str = ":memory:"):
        self.deps = deps
        self._conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.graph = build_graph(deps, self.checkpointer)
        self.retrieval = RetrievalAgent(deps)
        self.action = ActionAgent(deps)
        self.supervisor = SupervisorAgent(deps)

    # ---- data reset ----------------------------------------------------------------------------------------
    def count_checkpoints(self) -> int:
        with self.checkpointer.cursor(transaction=False) as cur:
            return cur.execute("SELECT COUNT(DISTINCT thread_id) FROM checkpoints").fetchone()[0]

    def clear_checkpoints(self) -> int:
        """Forget every saved graph state (the per-letter history that 'correct' and 'confirm' resume from)."""
        n = self.count_checkpoints()
        with self.checkpointer.cursor() as cur:
            cur.execute("DELETE FROM writes")
            cur.execute("DELETE FROM checkpoints")
        for sql in ("VACUUM", "PRAGMA wal_checkpoint(TRUNCATE)"):  # the deleted states must not linger in the write-ahead log
            try:
                self._conn.execute(sql)
            except sqlite3.Error:
                pass
        return n

    # ---- helpers ------------------------------------------------------------------------------------------
    def _config(self, thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.deps.cfg.limits.recursion_limit}

    def _post_run(self, state: dict) -> None:
        """Retrieval-agent bookkeeping after a verified verdict (Chroma stays behind the Retrieval agent)."""
        sel, meta = state.get("selected"), state.get("doc_meta")
        if state.get("verdict") == "verified" and sel and meta:
            try:
                self.retrieval.mark_verified(state["user_id"], meta["document_id"], sel["category"])
            except Exception as exc:
                log.warning({"event": "mark_verified_failed", "error": type(exc).__name__})

    @staticmethod
    def _summary(state: dict) -> dict:
        meta = state.get("doc_meta") or {}
        return {
            "document_id": meta.get("document_id"),
            "thread_id": state.get("thread_id"),
            "voice_response": state.get("voice_response", ""),
            "verdict": state.get("verdict"),
            "mode": state.get("mode"),
            "needs_user_clarification": bool(state.get("needs_user_clarification")),
            "escalation_sent": bool(state.get("escalation_sent")),
            "saved_for_care_team": bool(state.get("saved_for_care_team")),
            "action_results": state.get("action_results", []),
            "provider_failure": {k: state["provider_failure"].get(k) for k in ("role", "kind")} if state.get("provider_failure") else None,
        }

    # ---- main flow ----------------------------------------------------------------------------------------
    def process_mail(self, user_id: str, image_path: str, question: Optional[str] = None,
                     session_id: Optional[str] = None) -> dict:
        with self.deps.coordinator.admit("letter"):  # refused (Busy) while a data reset is running
            return self._process_mail(user_id, image_path, question, session_id)

    def _process_mail(self, user_id: str, image_path: str, question: Optional[str], session_id: Optional[str]) -> dict:
        session_id = session_id or uuid.uuid4().hex
        thread_id = f"{session_id}:{uuid.uuid4().hex}"
        started = self.deps.clock()
        with self.deps.telemetry.run("letter", thread_id, user_id, (question or "").strip() or "picture of a letter") as run:
            state = self.graph.invoke(
                {"user_id": user_id, "session_id": session_id, "thread_id": thread_id, "image_path": image_path,
                 "user_question": question},
                self._config(thread_id),
            )
            self._post_run(state)
            out = self._summary(state)
            out["duration_s"] = self._elapsed(started)
            outcome = ("retake" if out["needs_user_clarification"] else "escalated" if out["verdict"] != "verified"
                       else "verified")
            run.update(outcome=outcome, mode=out["mode"], duration_s=out["duration_s"], document_id=out["document_id"])
        # Every picture is logged next to the questions so the care team sees how long the elder waited.
        self.deps.db.record_question(
            user_id, session_id, (question or "").strip() or "Sent a picture of a letter", out["voice_response"],
            {"kind": "photo", "document_id": out["document_id"], "outcome": outcome, "duration_s": out["duration_s"],
             "asked": bool((question or "").strip()),
             "confident": outcome == "verified", "mode": out["mode"] or outcome, "sources": []})
        return out

    def _elapsed(self, started: float) -> float:
        return round(max(0.0, self.deps.clock() - started), 1)

    # ---- questions about earlier mail ---------------------------------------------------------------------
    MAX_QUESTION_CHARS = 500

    def ask(self, user_id: str, question: str, session_id: Optional[str] = None) -> dict:
        """The older adult asks about mail seen earlier ("what bills are due?", "what is my balance?")."""
        with self.deps.coordinator.admit("question"):
            return self._ask(user_id, question, session_id)

    def _ask(self, user_id: str, question: str, session_id: Optional[str]) -> dict:
        question = " ".join((question or "").split())[: self.MAX_QUESTION_CHARS]
        if not question:
            raise ValueError("question is empty")
        d = self.deps
        started = d.clock()
        session_id = session_id or uuid.uuid4().hex
        with d.telemetry.run("question", f"q:{session_id}:{uuid.uuid4().hex[:8]}", user_id, question) as run:
            with telemetry.node_scope("retrieval_recall"):
                knowledge = self.retrieval.knowledge(user_id, question)
            with telemetry.node_scope("supervisor_answer"):
                result = self.supervisor.answer(question, knowledge, d.session.load(session_id))
            run.update(outcome="answered" if result["confident"] else "unanswered", mode=result["mode"],
                       duration_s=self._elapsed(started))
        by_ref = {x["ref"]: x for x in knowledge["documents"]}
        events = {x["ref"]: x for x in knowledge["events"]}
        sources = []
        for ref in (result["source_refs"] if result["confident"] else [])[:5]:  # no sources for an unanswered question
            if ref in by_ref:
                x = by_ref[ref]
                sources.append({"kind": "letter", "ref": ref, "document_id": x["document_id"], "sender": x["sender"],
                                "category": x["category"], "received": x["letter_date"] or x["scanned_on"]})
            elif ref in events:
                x = events[ref]
                origin = by_ref.get(x.get("from_document") or "")  # the letter this calendar entry was created from
                sources.append({"kind": "calendar", "ref": ref, "title": x["title"], "date": x["date"],
                                "document_id": origin["document_id"] if origin else None})
        d.session.update(session_id, f"Asked: {question[:120]}")
        duration = run["duration_s"]
        d.db.record_question(user_id, session_id, question, result["answer"],
                             {"kind": "question", "sources": sources, "confident": result["confident"],
                              "mode": result["mode"], "duration_s": duration})
        return {"question": question, "answer": result["answer"], "sources": sources, "confident": result["confident"],
                "mode": result["mode"], "session_id": session_id, "duration_s": duration}

    # ---- caregiver feedback -------------------------------------------------------------------------------
    def _thread(self, user_id: str, document_id: str) -> tuple[str, dict]:
        rec = self.deps.db.latest_decision(document_id)
        if rec is None or rec["user_id"] != user_id:
            raise KeyError(document_id)
        return rec["thread_id"], rec

    def feedback(self, user_id: str, document_id: str, kind: str, field: Optional[str] = None,
                 value: Optional[str] = None) -> dict:
        # Admitted like any other work (so a reset waits for it), and one operation at a time per letter, in the order they arrive.
        with self.deps.coordinator.admit("feedback"), self.deps.coordinator.document(document_id):
            return self._feedback(user_id, document_id, kind, field, value)

    def _feedback(self, user_id: str, document_id: str, kind: str, field: Optional[str], value: Optional[str]) -> dict:
        if kind not in FEEDBACK_KINDS:
            raise ValueError(f"unknown feedback kind {kind!r}")
        if kind == "correct":
            if not field or value is None:
                raise ValueError("'correct' feedback needs field and value")
            field, value = validate_correction(field, value)  # a real date/time/amount, or ValueError (HTTP 422) before anything is recorded
        if kind == "delete":
            pending = self.deps.db.get_op(document_id, "delete")
            if pending is not None:  # asked again: continue the deletion that is already under way (or confirm it finished)
                if pending["user_id"] != user_id:
                    raise KeyError(document_id)
                return self._run_op(document_id, "delete")
        thread_id, _ = self._thread(user_id, document_id)
        cfg = self._config(thread_id)
        snap = self.graph.get_state(cfg).values
        if kind == "confirm" and any(f["kind"] == "scam" for f in self.deps.db.feedback_for(document_id)):
            # A scam mark is final: sender blocklisted, calendar entry retracted. Saying "confirmed" would tell the care team the opposite.
            return {"status": "marked_scam_unchanged", "document_id": document_id,
                    "message": "This letter was marked as a scam, so confirming it changes nothing. If that was a mistake, scan the letter again."}
        self.deps.db.record_feedback(document_id, kind, {"field": field, "value": value})
        meta = snap.get("doc_meta") or {}

        if kind == "delete":
            return self._begin_op(user_id, document_id, "delete", thread_id, meta)

        if kind == "scam":
            if meta.get("sender"):
                self.deps.profiles.add_to_blocklist(user_id, meta["sender"])  # protection first; the calendar cleanup may need retries
            return self._begin_op(user_id, document_id, "scam", thread_id, meta)

        if kind == "confirm":
            return self._confirm(user_id, document_id, thread_id, snap)

        if not field or value is None:
            raise ValueError("'correct' feedback needs field and value")
        return self._correct(thread_id, snap, field, value)

    # ---- delete / scam retraction as tracked operations ---------------------------------------------------
    def _begin_op(self, user_id: str, document_id: str, kind: str, thread_id: str, meta: dict) -> dict:
        d = self.deps
        d.db.start_op(document_id, kind, user_id, thread_id, meta.get("source_image_ref"), list(OP_STEPS[kind]))
        if kind == "delete":
            d.db.flag_deleted(document_id)  # the tombstone: the letter disappears from the apps at once, while cleanup is confirmed
        return self._run_op(document_id, kind)

    def _step(self, name: str, op: dict) -> Optional[str]:
        """Run one cleanup step; returns None when it is confirmed done, else the reason it is not. Always safe to repeat."""
        d, doc, user = self.deps, op["document_id"], op["user_id"]
        if name == "calendar":
            r = self.action.retract_events(doc)
            return None if r["ok"] else "; ".join(r["errors"] or [f"{len(r['failed'])} calendar entry(ies) still present"])
        if name == "vectors":
            d.chroma.delete_document_everywhere(user, doc)  # every embedding space; raises if any chunk remains
        elif name == "image":
            paths = {Path(op["image_path"])} if op.get("image_path") else set()
            paths |= set(Path(d.images_dir).glob(f"{doc}.*"))
            for p in paths:
                p.unlink(missing_ok=True)
            if any(p.exists() for p in paths):
                return "the photo could not be removed"
        elif name == "retries":
            d.db.cancel_retries(doc)
        elif name == "checkpoint":
            if op.get("thread_id"):
                self.checkpointer.delete_thread(op["thread_id"])
        return None

    def _run_op(self, document_id: str, kind: str) -> dict:
        with self.deps.coordinator.document(document_id):
            return self._run_op_locked(document_id, kind)

    def _run_op_locked(self, document_id: str, kind: str) -> dict:
        """Do every step that is not yet confirmed. A step that fails is recorded and the others still run, so one broken
        backend never blocks the rest and nothing is reported complete that is not."""
        d = self.deps
        op = d.db.get_op(document_id, kind)
        steps, errors = dict(op["steps"]), []
        for name in OP_STEPS[kind]:
            if steps.get(name) == "done":
                continue
            try:
                problem = self._step(name, op)
            except Exception as exc:  # a store being down is a state to report and retry, not a reason to stop half way
                problem = f"{type(exc).__name__}: {exc}"[:200]
            steps[name] = "done" if problem is None else "failed"
            if problem:
                errors.append(f"{STEP_LABELS[name]}: {problem}")
                log.warning({"event": "op_step_failed", "kind": kind, "step": name, "error": problem[:160]})
        op = d.db.update_op(document_id, kind, steps, "; ".join(errors) or None)
        if op["status"] == "complete" and kind == "delete":
            d.db.scrub_document(document_id)
        done = op["status"] == "complete"
        pending = [n for n, v in steps.items() if v != "done"]
        label = {"delete": ("deleted", "deletion_incomplete"), "scam": ("marked_scam", "scam_retraction_incomplete")}[kind]
        out = {"status": label[0] if done else label[1], "document_id": document_id, "steps": steps}
        if not done:
            out.update(pending=pending, detail="; ".join(errors),
                       message=f"Not finished: {', '.join(STEP_LABELS[n] for n in pending)} could not be cleaned up yet. "
                               "This is saved and will be retried; ask again to retry now.")
        return out

    def deliver_pending(self, *, force: bool = False) -> dict:
        """Send every queued care-team email that is due (all of them when `force`, which also re-opens failed ones)."""
        from .delivery import DeliveryWorker

        with self.deps.coordinator.admit("delivery"):
            if force:
                self.deps.db.retry_deliveries()
            out = DeliveryWorker(self.deps).process_due()
        return {**out, **self.delivery_summary()}

    def delivery_summary(self) -> dict:
        db = self.deps.db
        return {"waiting": len(db.pending_retries()), "failed": len(db.failed_deliveries())}

    def resume_pending_ops(self) -> list[dict]:
        """Retry every delete/scam operation that did not finish (called at startup and from the engineering view)."""
        with self.deps.coordinator.admit("recovery"):
            return [self._run_op(op["document_id"], op["kind"]) for op in self.deps.db.pending_ops()]

    def _confirm(self, user_id: str, document_id: str, thread_id: str, snap: dict) -> dict:
        meta, gen = snap.get("doc_meta") or {}, snap.get("run_generation", 0)
        sel = snap.get("selected")
        if sel is None:  # escalated: the caregiver confirms the strongest interpretation
            pool = [c for c in snap.get("candidates", [])
                    if c.get("generation", 0) == gen and not c.get("hard_reject") and c.get("score") is not None]
            sel = max(pool, key=lambda c: c["score"], default=None)
        if sel is None:
            return {"status": "nothing_to_confirm", "document_id": document_id}
        self.deps.profiles.record_verified(user_id, meta.get("sender"), sel["category"])
        try:
            self.retrieval.mark_verified(user_id, document_id, sel["category"])
        except Exception as exc:
            log.warning({"event": "mark_verified_failed", "error": type(exc).__name__})
        if snap.get("verdict") == "verified":
            return {"status": "confirmed", "document_id": document_id}
        # Escalated case: explicit caregiver approval lets the Action agent execute the confirmed candidate.
        cfg = self._config(thread_id)
        self.graph.update_state(cfg, {"selected": sel, "verdict": "verified", "caregiver_approved": True,
                                      "verdict_reasons": snap.get("verdict_reasons", []) + ["confirmed by caregiver"]},
                                as_node="critic")
        state = self.graph.invoke(None, cfg)
        return {"status": "confirmed_and_executed", **self._summary(state)}

    def _correct(self, thread_id: str, snap: dict, field: str, value: str) -> dict:
        """Re-run from the interpreter with the corrected field; the Action agent amends the earlier event."""
        corrections = {**(snap.get("corrections") or {}), field: value}
        meta = dict(snap.get("doc_meta") or {})
        if field.lower() == "sender":
            meta["sender"] = value
        text = snap.get("extracted_text", "") + f"\n\nCaregiver correction: {field} = {value}"
        cfg = self._config(thread_id)
        self.graph.update_state(cfg, {
            "corrections": corrections, "extracted_text": text, "doc_meta": meta, "revision_count": 0,
            "run_generation": snap.get("run_generation", 0) + 1, "verdict": None, "selected": None,
            "active_beam": [], "caregiver_approved": True, "escalation_sent": False, "saved_for_care_team": False,
            "action_results": [], "needs_user_clarification": False,
        }, as_node="retrieval")
        state = self.graph.invoke(None, cfg)
        self._post_run(state)
        return {"status": "corrected", **self._summary(state)}
