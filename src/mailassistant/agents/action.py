"""Action / MCP execution agent: the only agent with MCP write tools. Deterministic; no LLM."""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Optional

from ..config import public_url
from ..deps import Deps
from ..mcp.client import MCPError, ToolNotAllowed
from ..observability import log, traced
from ..safety import policy
from ..safety.scam_signals import parse_amount
from ..state import MailState
from ..validation import normalize_money

ALL_DATES = {"start": "0000-01-01", "end": "9999-12-31"}


def action_hash(tool: str, args: dict) -> str:
    return hashlib.sha256(json.dumps({"tool": tool, "args": args}, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _money(amount):
    """The one spelling on the calendar (`$82.14`): the real models sometimes drop the `$` or the thousands comma. Anything that is not a
    plain amount is left as given."""
    try:
        return normalize_money(amount) if amount is not None else None
    except ValueError:
        return amount


class ActionAgent:
    def __init__(self, deps: Deps):
        self.deps = deps

    def care_team(self, state: MailState) -> list[str]:
        return policy.care_team_emails(state.get("user_profile"), self.deps.care_team_fallback)

    def _call_tool(self, tool: str, args: dict, care_team: Optional[list] = None) -> dict:
        """MCP call with retry + exponential backoff (max `actions.retries` retries)."""
        cfg = self.deps.cfg.actions
        for attempt in range(cfg.retries + 1):
            try:
                return self.deps.mcp.call("action", tool, args, care_team=care_team)
            except MCPError:
                if attempt == cfg.retries:
                    raise
                self.deps.sleep(cfg.backoff_s * 2 ** attempt)
        raise AssertionError("unreachable")

    def _call(self, state: MailState, tool: str, args: dict) -> dict:
        return self._call_tool(tool, args, self.care_team(state))

    def _list_events(self) -> list[dict]:
        return self._call_tool("calendar.list_events", ALL_DATES)["events"]

    # ---- email --------------------------------------------------------------------------------------------
    def queue_email(self, state: MailState, subject: str, body: str, kind: str, dedupe_key: str, error: str,
                    ledger: Optional[dict] = None) -> int:
        """Keep an email that could not be sent so the delivery worker retries it (with backoff, bounded, visibly)."""
        doc_id = (state.get("doc_meta") or {}).get("document_id")
        cfg = self.deps.cfg.delivery
        payload = {"user_id": state.get("user_id"), "document_id": doc_id, "subject": subject, "body": body, "kind": kind,
                   "to": self.care_team(state), "error": error, "dedupe_key": dedupe_key, **({"ledger": ledger} if ledger else {})}
        if ledger and doc_id:
            self.deps.db.supersede_deliveries(doc_id, ledger["slot"], dedupe_key)
        return self.deps.db.queue_delivery(payload, dedupe_key, attempts=1, next_attempt_at=self.deps.clock_time() + cfg.backoff_s, error=error[:300])

    def _send_email(self, state: MailState, subject: str, body: str, kind: str = "update", dedupe_key: Optional[str] = None) -> bool:
        """True if sent now; otherwise the email is queued for retry and False is returned."""
        to = self.care_team(state)
        doc_id = (state.get("doc_meta") or {}).get("document_id")
        digest = hashlib.sha256(f"{subject}\n{body}".encode()).hexdigest()[:12]
        key = dedupe_key or f"{doc_id}:{kind}:{digest}"
        meta = {"document_id": doc_id, "kind": kind, "dedupe_key": key}
        try:
            self._call(state, "email.send", {"to": to, "subject": subject, "body": body, "metadata": meta})
            return True
        except (MCPError, ToolNotAllowed) as exc:
            self.queue_email(state, subject, body, kind, key, str(exc))
            return False

    def _image_link(self, state: MailState) -> str:
        """Deep link into the care-team web app when MAILASSISTANT_PUBLIC_URL is set, else the stored image path."""
        meta = state.get("doc_meta") or {}
        base = public_url(self.deps.cfg)
        if base and meta.get("document_id"):
            return f"{base}/care#letter-{meta['document_id']}"
        return meta.get("source_image_ref", "")

    # ---- calendar -----------------------------------------------------------------------------------------
    @staticmethod
    def _same_money(a, b) -> bool:
        return parse_amount(a) == parse_amount(b)

    def _matches(self, event: dict, fields: dict) -> bool:
        """Does the event on the calendar say what we want it to say? Title, date, time and amount, compared as values."""
        return (event.get("title") == fields["title"] and event.get("date") == fields["date"]
                and (event.get("time") or None) == (fields["time"] or None) and self._same_money(event.get("amount"), fields["amount"]))

    def _owner_of(self, event: dict) -> Optional[str]:
        """Who an event belongs to: recorded on newer events, else the owner of the letter that created it."""
        meta = event.get("metadata") or {}
        if meta.get("user_id"):
            return meta["user_id"]
        rows = self.deps.db.decisions_for(meta["document_id"], include_deleted=True) if meta.get("document_id") else []
        return rows[0]["user_id"] if rows else None

    def _event_ok(self, state: MailState, event_id: str, fields: dict) -> bool:
        """ReAct observe step: read the event back and compare it with what was meant to be written."""
        events = self._call(state, "calendar.list_events", ALL_DATES)["events"]
        ev = next((e for e in events if e["id"] == event_id), None)
        return bool(ev) and self._matches(ev, fields)

    def _calendar(self, state: MailState, args: dict, slot: str, previous: Optional[dict]) -> dict:
        """Make the calendar match what this action wants *now*.

        The ledger says which event this action owns, but the calendar is the truth: an event whose fields differ (an earlier
        correction, or someone editing it) is updated back, one that no longer exists is created again, and one that already
        matches is left alone. Duplicate and conflict checks only look at the same owner's events, and compare amount too."""
        user_id = state.get("user_id")
        # The duplicate/conflict check and the write are one step per person and day, whichever document they come from: two scans of
        # the same letter, handled at once, would otherwise both see an empty calendar and both create the reminder.
        with self.deps.coordinator.effect(f"calendar:{user_id}:{args.get('date')}"):
            return self._calendar_locked(state, args, slot, previous)

    def _calendar_locked(self, state: MailState, args: dict, slot: str, previous: Optional[dict]) -> dict:
        meta = state.get("doc_meta") or {}
        doc_id, user_id = meta.get("document_id"), state.get("user_id")
        ref = self._image_link(state)
        fields = {
            "title": args["title"], "date": args["date"], "time": args.get("time"), "amount": _money(args.get("amount")),
            "description": (args.get("notes", "") + f"\nLetter image: {ref}").strip(), "source_image_ref": ref,
            "metadata": {"document_id": doc_id, "user_id": user_id, "slot": slot},
        }
        events = self._call(state, "calendar.list_events", ALL_DATES)["events"]
        known_id = (previous or {}).get("resource_id")
        own = next((e for e in events if (e.get("metadata") or {}).get("document_id") == doc_id
                    and (e.get("metadata") or {}).get("slot") == slot), None) or next((e for e in events if known_id and e["id"] == known_id), None)
        same_day = [e for e in events if e["date"] == fields["date"] and (own is None or e["id"] != own["id"])
                    and self._owner_of(e) in (None, user_id)]

        if own is not None and self._matches(own, fields):
            return {"status": "skipped_duplicate", "event_id": own["id"], "detail": "the calendar entry already matches"}
        if own is None:
            twin = next((e for e in same_day if self._matches(e, fields)), None)
            if twin is not None:  # the same entry already exists for this person (for example from an identical letter)
                return {"status": "skipped_duplicate", "detail": "identical event already on calendar", "duplicate_of": twin["id"]}
        if fields["time"] and any(e.get("time") == fields["time"] for e in same_day):
            return {"status": "conflict", "detail": "another event is at the same time",
                    "conflicts_with": [e["id"] for e in same_day if e.get("time") == fields["time"]]}

        if own is not None:  # a correction (or a drifted entry): amend this action's own event rather than adding a second one
            for _ in range(2):
                self._call(state, "calendar.update_event", {"event_id": own["id"], **fields})
                if self._event_ok(state, own["id"], fields):
                    return {"status": "updated", "event_id": own["id"]}
            return {"status": "readback_failed", "event_id": own["id"], "detail": "updated event did not match"}

        event_id = None
        for _ in range(2):  # fix once: delete the bad write and retry
            event_id = self._call(state, "calendar.create_event", fields)["event_id"]
            if self._event_ok(state, event_id, fields):
                return {"status": "done", "event_id": event_id}
            self._call(state, "calendar.delete_event", {"event_id": event_id})
        return {"status": "readback_failed", "detail": "created event never matched the source"}

    # ---- nodes --------------------------------------------------------------------------------------------
    def _record(self, state: MailState, update: dict) -> None:
        meta = state.get("doc_meta") or {}
        self.deps.db.record_decision(meta.get("document_id", ""), state.get("user_id", ""), state.get("thread_id"), {
            "verdict": state.get("verdict"), "mode": state.get("mode"), "reasons": state.get("verdict_reasons"),
            "doc_meta": {k: meta.get(k) for k in ("sender", "category", "date_received")},
            "amounts": (state.get("extraction") or {}).get("amounts", []),
            "extraction": {k: (state.get("extraction") or {}).get(k)
                           for k in ("amounts", "due_dates", "date_on_document", "account_hints")},
            "extracted_text": (state.get("extracted_text") or "")[:8000],
            "candidates": state.get("candidates"), "selected": state.get("selected"),
            "action_results": update.get("action_results"), "escalation_sent": update.get("escalation_sent"),
            "caregiver_review_required": state.get("caregiver_review_required"),
        })

    @traced("action_execute")
    def execute_verified(self, state: MailState) -> dict:
        d = self.deps
        if state.get("verdict") != "verified" or not state.get("selected"):  # defense in depth
            raise PermissionError("Action agent invoked without a verified verdict")
        sel, meta = state["selected"], state["doc_meta"]
        doc_id, results, failed, problems = meta["document_id"], [], False, []
        slots = self._assign_slots(doc_id, sel["proposed_actions"], state)
        used: set = set()

        for index, action in enumerate(sel["proposed_actions"]):
            tool, args = action["tool"], dict(action["args"])
            entry = {"tool": tool, "args": args}
            violation = policy.violation(action, self.care_team(state))
            approval = policy.requires_approval(action, state, d.cfg)
            if violation or approval:
                results.append({**entry, "status": "blocked", "detail": violation or approval})
                continue
            slot = slots[index]  # this action's stable identity within the document
            used.add(slot)
            key, token = action_hash(tool, args), uuid.uuid4().hex
            claim = d.db.claim_action(doc_id, slot, tool, args, key, token)  # atomic: one writer per action
            if claim["state"] == "busy":
                results.append({**entry, "status": "busy", "detail": "another operation is changing this action right now"})
                problems.append(f"{tool}: busy - another operation is changing this action")
                break
            previous = claim["previous"]
            try:
                if tool == "calendar.create_event":
                    res = self._calendar(state, args, slot, previous)
                elif previous and previous["status"] == "done" and previous["desired_hash"] == key:
                    res = {"status": "skipped_duplicate", "detail": "already sent"}  # an identical email the care team already has
                else:
                    body = args.get("body", "") + f"\n\nLetter image: {self._image_link(state)}"
                    res = {"status": "done", **self._call(
                        state, "email.send", {"to": self.care_team(state), "subject": args.get("subject", "Mail update"), "body": body,
                                              "metadata": {"document_id": doc_id, "kind": "update", "dedupe_key": f"{doc_id}:{slot}:{key}"}})}
            except (MCPError, ToolNotAllowed) as exc:
                if tool == "email.send" and isinstance(exc, MCPError):
                    # the notice is not lost: it is queued and retried, and the letter's own handling carries on
                    body = args.get("body", "") + f"\n\nLetter image: {self._image_link(state)}"
                    self.queue_email(state, args.get("subject", "Mail update"), body, "update", f"{doc_id}:{slot}:{key}", str(exc),
                                     ledger={"slot": slot, "desired_hash": key})
                    d.db.finish_action(doc_id, slot, token, "queued", detail=str(exc)[:200])
                    results.append({**entry, "status": "queued", "detail": str(exc)})
                    continue
                d.db.finish_action(doc_id, slot, token, "failed", detail=str(exc)[:200])  # a failed write never leaves a success record
                results.append({**entry, "status": "failed", "detail": str(exc)})
                failed = True
                break
            except Exception:
                d.db.finish_action(doc_id, slot, token, "failed", detail="unexpected error")
                raise
            results.append({**entry, **res})
            ok = res["status"] in ("done", "updated", "skipped_duplicate")
            d.db.finish_action(doc_id, slot, token, "done" if ok else ("conflict" if res["status"] == "conflict" else "failed"),
                               res.get("event_id"), res.get("detail"))
            if ok:
                if tool == "email.send":  # this version of the notice is now sent: older versions still waiting are obsolete
                    d.db.supersede_deliveries(doc_id, slot, f"{doc_id}:{slot}:{key}")
                d.db.record_action(doc_id, key, tool, args, res)  # append-only audit of effects that were verified
            else:
                problems.append(f"{tool}: {res['status']} - {res.get('detail', '')}")
                break  # do not send "all done" notices for a half-handled letter

        if not failed and not any(r["status"] == "busy" for r in results):
            self._reconcile_removed(state, used, results, problems)
        failed = failed or any(r["status"] == "failed" for r in results)

        escalated, saved = False, False
        if failed or problems:
            what = "; ".join(problems) or "; ".join(r.get("detail", "") for r in results if r["status"] == "failed")
            escalated = self._send_email(
                state, "Mail assistant needs your help",
                f"I could not safely finish handling a letter ({meta.get('sender') or 'unknown sender'}).\n"
                f"Problem: {what}\nLetter image: {self._image_link(state)}\n\n{state.get('extracted_text', '')}",
                kind="escalation")
            saved = not escalated
        else:
            self._update_profile(state, sel, results)
        queued = any(r["status"] == "queued" for r in results)
        update = {"action_results": results, "escalation_sent": escalated, "saved_for_care_team": saved or queued}
        self._record(state, update)
        return update

    def _assign_slots(self, doc_id: str, actions: list, state: MailState) -> dict:
        """Which ledger slot each proposed action owns. An action that says exactly what a slot already says keeps that slot (so
        reordering changes nothing); the others take the remaining slots of their tool in order (so a correction amends the
        existing entry), then new ones."""
        existing: dict = {}
        for row in self.deps.db.ledger_for(doc_id):
            existing.setdefault(row["tool"], {})[row["slot"]] = row
        eligible = [(i, a) for i, a in enumerate(actions)
                    if not policy.violation(a, self.care_team(state)) and not policy.requires_approval(a, state, self.deps.cfg)]
        out: dict = {}
        taken: set = set()
        for i, a in eligible:  # first: same content, same slot
            match = next((s for s, r in sorted(existing.get(a["tool"], {}).items()) if s not in taken and r["desired_hash"] == action_hash(a["tool"], dict(a["args"]))), None)
            if match:
                out[i] = match
                taken.add(match)
        for i, a in eligible:  # then: the lowest slot of that tool that nobody has taken
            if i in out:
                continue
            n = 0
            while f"{a['tool']}#{n}" in taken:
                n += 1
            out[i] = f"{a['tool']}#{n}"
            taken.add(out[i])
        return out

    def _reconcile_removed(self, state: MailState, used: set, results: list, problems: list) -> None:
        """A calendar entry this letter created whose action is no longer wanted must not stay as if it were current: it is retracted
        (read back) when the approval policy allows, and otherwise reported to the care team."""
        d, doc_id = self.deps, state["doc_meta"]["document_id"]
        for row in d.db.ledger_for(doc_id, "email.send"):  # a notice that is no longer wanted must not go out later
            if row["slot"] not in used and row["status"] in ("queued", "pending"):
                d.db.supersede_deliveries(doc_id, row["slot"], "")
                d.db.set_ledger_status(doc_id, row["slot"], "cancelled", "no longer wanted before it was delivered")
                results.append({"tool": "email.send", "args": {"slot": row["slot"]}, "status": "cancelled", "detail": "this notice is no longer wanted"})
        for row in d.db.ledger_for(doc_id, "calendar.create_event"):
            if row["slot"] in used or not row["resource_id"] or row["status"] in ("retracted", "pending"):
                continue
            entry = {"tool": "calendar.delete_event", "args": {"event_id": row["resource_id"], "slot": row["slot"]}}
            reason = policy.requires_approval({"tool": "calendar.delete_event", "args": {}}, state, d.cfg)
            if not reason and state.get("corrections"):  # a correction approves a corrected value, never the removal of the entry
                reason = "a correction was made, which is not a request to remove it"
            if reason:
                d.db.set_ledger_status(doc_id, row["slot"], "obsolete", "no longer wanted; waiting for caregiver approval to remove it")
                results.append({**entry, "status": "needs_review", "detail": f"the calendar entry for {row['slot']} is no longer wanted by this letter, "
                                                                           f"but removing it needs a caregiver ({reason})"})
                problems.append(f"calendar entry {row['resource_id']} is no longer wanted and needs a caregiver to remove it")
                continue
            try:
                self._call(state, "calendar.delete_event", {"event_id": row["resource_id"]})
                gone = all(e["id"] != row["resource_id"] for e in self._list_events())
            except (MCPError, ToolNotAllowed) as exc:
                gone, why = False, str(exc)
            else:
                why = "the entry was still on the calendar afterwards"
            if gone:
                d.db.set_ledger_status(doc_id, row["slot"], "retracted", "removed: no longer wanted")
                results.append({**entry, "status": "retracted"})
            else:
                d.db.set_ledger_status(doc_id, row["slot"], "obsolete", why[:200])
                results.append({**entry, "status": "failed", "detail": why})

    def _update_profile(self, state: MailState, sel: dict, results: list) -> None:
        """Profile learns only from verified documents."""
        appt = next((r["args"] for r in results if r["tool"] == "calendar.create_event"
                     and r["status"] in ("done", "updated")), None)
        self.deps.profiles.record_verified(
            state["user_id"], (state.get("doc_meta") or {}).get("sender"), sel["category"],
            {"title": appt["title"], "date": appt["date"]} if appt and sel["category"] == "medical_appointment" else None)

    def retract_events(self, document_id: str) -> dict:
        """Delete every calendar event this letter owns, and prove it by reading the calendar back.

        Targets are the ledger's resource ids plus any event carrying the document's id (so an event whose id was never
        recorded is still found). An id stays in the ledger until its event is confirmed gone; anything the calendar
        refuses, or still shows afterwards, is returned in `failed` for a retry instead of being reported as deleted."""
        db = self.deps.db
        ledger = db.ledger_for(document_id, "calendar.create_event")
        recorded = {r["resource_id"] for r in ledger if r["resource_id"] and r["status"] != "retracted"}
        found = {e["id"] for e in self._list_events() if (e.get("metadata") or {}).get("document_id") == document_id}
        targets, errors = sorted(recorded | found), []
        for event_id in targets:
            try:
                self._call_tool("calendar.delete_event", {"event_id": event_id})
            except (MCPError, ToolNotAllowed) as exc:
                errors.append(f"{event_id}: {exc}")
        remaining = {e["id"] for e in self._list_events()}
        removed = [e for e in targets if e not in remaining]
        db.mark_retracted(document_id, removed)
        failed = [e for e in targets if e in remaining]
        return {"ok": not failed, "removed": removed, "failed": failed, "errors": errors}

    @traced("action_escalate")
    def escalate_to_caregiver(self, state: MailState) -> dict:
        """Email the care team. Never writes to the calendar."""
        meta, gen = state.get("doc_meta") or {}, state.get("run_generation", 0)
        cands = [c for c in state.get("candidates", []) if c.get("generation", 0) == gen and c.get("score") is not None]
        best_per_category: dict = {}
        for c in sorted(cands, key=lambda c: -c["score"]):
            best_per_category.setdefault(c["category"], c)
        top = list(best_per_category.values())[:3]
        lines = [f"  - {c['branch_id']}: {c['category']} ({c['score']:.0f}/100): {c['interpretation']}" for c in top]
        if state.get("caregiver_review_required") and top:
            actions = json.dumps([a for a in top[0]["proposed_actions"]], default=str)
            question = f"Do you approve these proposed actions? {actions}"
        else:
            question = (f"Is this letter from {meta.get('sender') or 'an unknown sender'} genuine, and what should "
                        "be done with it? Reply CONFIRM, SCAM, or CORRECT <field>=<value>.")
        failure = state.get("provider_failure")
        if failure:
            question = ("The automatic check could not run, so nothing has been verified. Please read the letter and decide: "
                        "reply CONFIRM, SCAM, or CORRECT <field>=<value>.")
        body = "\n".join([
            ("The automatic check of this letter could not be completed" + (" because a model service was unavailable" if failure["kind"] == "unavailable"
             else " because a model returned an unusable answer") + f" (step: {failure['role']}). I did not take any action."
             if failure else "I was not sure about this letter, so I did not take any action."), "",
            f"Letter image: {self._image_link(state)}", "", "Extracted text:", state.get("extracted_text", "(none)"), "",
            "Top interpretations:", *(lines or ["  (none passed validation)"]), "",
            "Why I escalated:", *[f"  - {r}" for r in state.get("verdict_reasons", [])], "", f"Question: {question}",
        ])
        sent = self._send_email(state, "Please review a letter" + (" (automatic check unavailable)" if failure else ""), body, kind="escalation")
        update = {
            "action_results": [{"tool": "email.send", "status": "done" if sent else "queued"}],
            "escalation_sent": sent, "saved_for_care_team": not sent,
        }
        log.info({"event": "escalated", "sent": sent})
        self._record(state, update)
        return update
