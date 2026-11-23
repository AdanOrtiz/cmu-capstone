"""Which proposed actions are permitted at all, and which need caregiver approval first."""
from __future__ import annotations

import re
from typing import Optional

from ..config import Cfg
from ..validation import is_hhmm, is_iso_date, valid_amount
from .scam_signals import parse_amount

# Only these tools may be *proposed* by the Interpreter. Update/delete are issued by the Action Agent
# itself when a caregiver correction amends an earlier event.
PROPOSABLE_TOOLS = {"calendar.create_event", "email.send"}


def care_team_emails(profile: Optional[dict], fallback: Optional[list[str]] = None) -> list[str]:
    emails = [c["email"].lower() for c in (profile or {}).get("caregivers", []) if c.get("email")]
    return emails or [e.lower() for e in (fallback or [])]


def allowed(action: dict, state: dict, care_team: list[str]) -> bool:
    return violation(action, care_team) is None


def violation(action: dict, care_team: list[str]) -> Optional[str]:
    tool, args = action.get("tool"), action.get("args") or {}
    if tool not in PROPOSABLE_TOOLS:
        return f"tool_not_permitted:{tool}"
    if tool == "calendar.create_event":
        if not args.get("title"):
            return "calendar_event_missing_title_or_date"
        if not is_iso_date(args.get("date")):  # a real calendar date, not just the right shape (2026-99-99)
            return "calendar_event_missing_title_or_date" if not args.get("date") else "calendar_event_bad_date"
        if args.get("time") and not is_hhmm(args["time"]):
            return "calendar_event_bad_time"
        if args.get("amount") not in (None, "") and not valid_amount(args["amount"]):
            return "calendar_event_bad_amount"
    if tool == "email.send":
        to = args.get("to") or []
        if isinstance(to, str):
            to = [to]
        if any(addr.lower() not in care_team for addr in to):
            return "email_recipient_not_in_care_team"
    return None


def requires_approval(action: dict, state: dict, cfg: Cfg) -> Optional[str]:
    """Reason string if a caregiver must approve before execution, else None."""
    if state.get("caregiver_approved"):
        return None
    tool, args = action.get("tool"), action.get("args") or {}
    if tool in {"calendar.update_event", "calendar.delete_event"} and cfg.safety.approval.calendar_changes:
        return "calendar_change_to_existing_event"
    amount = parse_amount(args.get("amount"))
    if tool == "calendar.create_event" and amount is not None \
            and amount > cfg.safety.approval.payment_reminder_over_usd:
        return f"payment_reminder_over_{cfg.safety.approval.payment_reminder_over_usd}_usd"
    return None
