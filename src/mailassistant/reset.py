"""Flush stored data and start again from zero (engineering view "Data" tab, POST /api/ops/reset, scripts/reset_data.py).

Data lives in several places, so it is removed by *group*. Each group is independent: a failure in one is reported for
that group and does not stop the others. `preview()` counts what exists without changing anything; `reset()` removes it.
Nothing outside the app's own stores is touched (no settings, prompts or code), and nothing is recoverable afterwards.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Callable, Optional

from .coordination import Busy, InFlight
from .observability import log

CONFIRM_WORD = "RESET"
DRAIN_TIMEOUT_S = 30.0  # how long a forced reset waits for running work to finish before giving up (nothing is deleted then)


class ResetRefused(Exception):
    """The reset was not allowed to start (disabled, or letters are being processed). `status` is the HTTP code."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def _mcp_backend(service, name: str):
    return getattr(service.deps.mcp, "backends", {}).get(name)


def _image_files(service) -> list[Path]:
    d = Path(service.deps.images_dir)
    return [p for p in d.iterdir() if p.is_file()] if d.is_dir() else []


# Each group: (label, what is removed, counter() -> {item: n}, remover() -> {item: n})
def _groups(service) -> dict[str, dict]:
    db, deps = service.deps.db, service.deps

    def telemetry_count():
        return db.count_rows(("runs", "llm_calls", "node_timings")) | {"mcp_audit_entries": len(deps.mcp.calls)}

    def telemetry_clear():
        out = db.clear_tables(("runs", "llm_calls", "node_timings")) | {"mcp_audit_entries": len(deps.mcp.calls)}
        deps.mcp.calls.clear()
        return out

    def letters_count():
        return db.count_rows(("decisions", "actions", "action_ledger", "lifecycle_ops", "feedback", "retry_queue")) | {
            "saved_graph_states": service.count_checkpoints(), "photos": len(_image_files(service))}

    def letters_clear():
        out = db.clear_tables(("decisions", "actions", "action_ledger", "lifecycle_ops", "feedback", "retry_queue"))
        out["saved_graph_states"] = service.clear_checkpoints()
        files = _image_files(service)
        for f in files:
            f.unlink(missing_ok=True)
        out["photos"] = len(files)
        return out

    def memory_count():
        return deps.chroma.stats()

    def memory_clear():
        return deps.chroma.clear_all()

    def calendar_count():
        cal = _mcp_backend(service, "calendar")
        return {"calendar_events": max(db.count_rows(("calendar_events",))["calendar_events"], len(getattr(cal, "events", {}) or {}))}

    def calendar_clear():
        out = calendar_count()
        db.clear_tables(("calendar_events",))
        cal = _mcp_backend(service, "calendar")
        if cal is not None and hasattr(cal, "events"):
            cal.events.clear()
            cal._ids = itertools.count(1)
        return out

    def emails_count():
        mail = _mcp_backend(service, "email")
        return {"emails": max(db.count_rows(("outbox",))["outbox"], len(getattr(mail, "outbox", []) or []))}

    def emails_clear():
        out = emails_count()
        db.clear_tables(("outbox",))
        mail = _mcp_backend(service, "email")
        if mail is not None and hasattr(mail, "outbox"):
            mail.outbox.clear()
            mail._ids = itertools.count(1)
        return out

    def questions_count():
        c = db.count_rows(("questions", "sessions"))
        return {"questions": c["questions"], "conversation_summaries": c["sessions"]}

    def questions_clear():
        c = db.clear_tables(("questions", "sessions"))
        return {"questions": c["questions"], "conversation_summaries": c["sessions"]}

    def profiles_count():
        return {"user_profiles": db.count_rows(("user_profile",))["user_profile"]}

    def profiles_clear():
        return {"user_profiles": db.clear_tables(("user_profile",))["user_profile"]}

    return {
        "letters": {"label": "Letters", "count": letters_count, "clear": letters_clear,
                    "what": "Every processed letter: the decision records and audit log, executed-action records, caregiver feedback, "
                            "the email retry queue, saved graph states (what “correct” and “confirm” resume from) and the uploaded photos."},
        "memory": {"label": "Letter memory", "count": memory_count, "clear": memory_clear,
                   "what": "The vector store (Chroma) that lets the assistant recall earlier letters, for every user."},
        "calendar": {"label": "Calendar", "count": calendar_count, "clear": calendar_clear,
                     "what": "All entries in the sandbox calendar."},
        "emails": {"label": "Emails", "count": emails_count, "clear": emails_clear,
                   "what": "All messages in the sandbox outbox (the care-team emails)."},
        "questions": {"label": "Elder questions", "count": questions_count, "clear": questions_clear,
                      "what": "The log of questions the elder asked, with answers and timings, and the rolling conversation summaries."},
        "telemetry": {"label": "Engineering telemetry", "count": telemetry_count, "clear": telemetry_clear,
                      "what": "Everything on the other tabs: runs, model calls, agent timings and the tool-call audit trail."},
        "profiles": {"label": "Profiles", "count": profiles_count, "clear": profiles_clear,
                     "what": "What the assistant learned about each user: known senders, banks, providers, blocklist and the care-team "
                             "addresses stored in the profile (the CARE_TEAM_EMAILS environment variable is not affected)."},
    }


GROUP_ORDER = ("letters", "memory", "calendar", "emails", "questions", "telemetry", "profiles")


def allowed(cfg, environ: Optional[dict] = None) -> bool:
    """Reset can be switched off with `ops.allow_reset: false` in settings.yaml or MAILASSISTANT_ALLOW_RESET=0."""
    import os

    env = (os.environ if environ is None else environ).get("MAILASSISTANT_ALLOW_RESET")
    if env is not None and env != "":
        return env.strip().lower() not in {"0", "false", "no", "off"}
    return bool(getattr(cfg.ops, "allow_reset", True))


def resolve_groups(requested) -> list[str]:
    """`None`, an empty list or ["all"] means every group; otherwise each name must be a known group."""
    if not requested or "all" in requested:
        return list(GROUP_ORDER)
    unknown = [g for g in requested if g not in GROUP_ORDER]
    if unknown:
        raise ValueError(f"unknown group(s): {', '.join(unknown)}; choose from: all, {', '.join(GROUP_ORDER)}")
    return [g for g in GROUP_ORDER if g in requested]


def preview(service) -> dict:
    """What exists right now, per group, without changing anything."""
    out = {}
    for name, g in _groups(service).items():
        try:
            counts = g["count"]()
            out[name] = {"label": g["label"], "what": g["what"], "counts": counts, "total": sum(counts.values()), "error": None}
        except Exception as exc:  # e.g. the vector store is unavailable: still show the other groups
            out[name] = {"label": g["label"], "what": g["what"], "counts": {}, "total": 0, "error": f"{type(exc).__name__}: {exc}"[:200]}
    return {name: out[name] for name in GROUP_ORDER}


def reset(service, groups=None, *, dry_run: bool = False, force: bool = False, enabled: Optional[bool] = None,
          after: Optional[Callable[[], None]] = None) -> dict:
    """Remove the data of `groups` (all by default).

    The system's admission gate is closed for the whole reset: requests that arrive meanwhile are refused (HTTP 503), so nothing can
    write while data is being cleared. Without `force` the reset is refused (409) if work is running. With `force` it waits up to
    DRAIN_TIMEOUT_S for the running work to finish first (so that work cannot recreate what was cleared) and refuses, deleting
    nothing, if it does not finish in time."""
    chosen = resolve_groups(groups)
    if enabled is None:
        enabled = allowed(service.deps.cfg)
    if dry_run:
        return {"dry_run": True, "ok": True, "groups": {g: {"removed": v["counts"], "ok": v["error"] is None, "error": v["error"]}
                                                         for g, v in preview(service).items() if g in chosen}}
    if not enabled:
        raise ResetRefused("data reset is switched off (ops.allow_reset / MAILASSISTANT_ALLOW_RESET)", 403)
    try:
        with service.deps.coordinator.exclusive(wait=force, timeout=DRAIN_TIMEOUT_S):
            return _clear(service, chosen, after)
    except InFlight as exc:
        if exc.timed_out:
            raise ResetRefused(f"{exc.active} letter(s) or question(s) were still being processed after {DRAIN_TIMEOUT_S:.0f} s; "
                               "nothing was deleted. Try again when they have finished.", 409)
        raise ResetRefused(f"{exc.active} letter(s), question(s) or update(s) are being processed right now; wait for them to finish "
                           "or pass force=true (which waits for them, then resets)", 409)
    except Busy as exc:
        raise ResetRefused(str(exc), 409)


def _clear(service, chosen: list, after: Optional[Callable[[], None]]) -> dict:
    spec, results = _groups(service), {}
    for name in chosen:
        try:
            results[name] = {"removed": spec[name]["clear"](), "ok": True, "error": None}
        except Exception as exc:  # keep going: report this group as failed, reset the rest
            results[name] = {"removed": {}, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
    if any(g in chosen for g in ("letters", "calendar", "emails", "questions", "telemetry", "profiles")):
        service.deps.db.vacuum()
    if after:
        after()
    ok = all(r["ok"] for r in results.values())
    log.warning({"event": "data_reset", "groups": chosen, "ok": ok, "removed": {g: sum(r["removed"].values()) for g, r in results.items()}})
    return {"dry_run": False, "ok": ok, "groups": results}
