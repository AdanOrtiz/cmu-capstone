"""Per-document status and summaries derived from decision records (shared by the web API and Q&A)."""
from __future__ import annotations

from datetime import date, datetime, timezone

PROBLEM_STATUSES = {"conflict", "readback_failed", "failed", "blocked"}
RESOLVING_FEEDBACK = {"confirm", "scam", "delete"}


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def doc_status(record: dict, decision_ts: float, feedback: list[dict]) -> str:
    """handled | needs_review | scam, derived from the latest decision and later caregiver feedback."""
    if any(f["kind"] == "scam" for f in feedback):
        return "scam"
    results = record.get("action_results") or []
    problem = (record.get("verdict") != "verified" or record.get("escalation_sent")
               or record.get("caregiver_review_required")
               or any(r.get("status") in PROBLEM_STATUSES for r in results))
    resolved = any(f["kind"] in RESOLVING_FEEDBACK and f["ts"] >= decision_ts for f in feedback)
    return "needs_review" if problem and not resolved else "handled"


def summarize(row: dict, feedback: list[dict]) -> dict:
    rec = row["record"]
    meta = rec.get("doc_meta") or {}
    sel = rec.get("selected") or {}
    cands = [c for c in rec.get("candidates") or [] if c.get("score") is not None]
    top = max(cands, key=lambda c: c["score"], default=None)
    results = rec.get("action_results") or []
    return {
        "document_id": row["document_id"],
        "ts": iso(row["ts"]),
        "sender": meta.get("sender"),
        "category": sel.get("category") or (top or {}).get("category") or meta.get("category"),
        "verdict": rec.get("verdict"),
        "mode": rec.get("mode"),
        "status": doc_status(rec, row["ts"], feedback),
        "summary": sel.get("interpretation") or (top or {}).get("interpretation") or "",
        "amounts": rec.get("amounts") or [],
        "calendar_added": any(r.get("tool") == "calendar.create_event" and r.get("status") in ("done", "updated")
                              for r in results),
        "escalated": bool(rec.get("escalation_sent")) or rec.get("verdict") == "escalate",
        "reason": (rec.get("reasons") or [""])[-1] if rec.get("verdict") != "verified" else "",
    }


def spoken_date(iso: str) -> str:
    try:
        d = date.fromisoformat(iso)
        return f"{d.strftime('%B')} {d.day}, {d.year}"
    except (TypeError, ValueError):
        return str(iso)


def spoken_time(hhmm: str) -> str:
    try:
        h, m = map(int, hhmm.split(":"))
        return f"{(h % 12) or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"
    except (TypeError, ValueError):
        return str(hhmm)
