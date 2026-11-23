"""Weighted rubric, hard rejects and prune/keep gates for candidate scoring."""
from __future__ import annotations

import re
from typing import Optional

from ..config import Cfg
from ..safety import policy
from ..state import Candidate


def weights(cfg: Cfg) -> dict:
    return cfg.scoring_weights.to_dict() if hasattr(cfg.scoring_weights, "to_dict") else dict(cfg.scoring_weights)


def total(sub: dict, w: dict) -> float:
    """Subscores are in [0, 1]; result is 0-100."""
    return 100.0 * sum(w[k] * sub[k] for k in w)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def quote_in_source(quote: str, state: dict) -> bool:
    """A quote must appear verbatim (whitespace/case-insensitive) in the letter or a retrieved chunk.

    Models often elide with "..." / "…": each remaining fragment must then appear verbatim."""
    q = norm(quote).strip("\"'“”‘’ ")
    if not q:
        return False
    chunks = state.get("retrieved_chunks") or []
    if any(q == norm(c["chunk_id"]) for c in chunks):
        return True
    sources = [norm(state.get("extracted_text", ""))] + [norm(c["text"]) for c in chunks]
    fragments = [f.strip(" .,;:") for f in re.split(r"\.\.\.|…", q)]
    fragments = [f for f in fragments if len(f) >= 3]
    return bool(fragments) and all(any(f in src for src in sources) for f in fragments)


CALENDAR_CATEGORIES = {"medical_appointment", "bill"}  # the only kinds of letter that earn a calendar entry
TIME_RE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s?m\b\.?|\b([01]?\d|2[0-3]):([0-5]\d)\b", re.I)


def times_in_text(text: str) -> set[str]:
    """Every clock time written in the letter, as 24-hour HH:MM (10:30 AM, 10:30am, 3 pm, 15:00 ...)."""
    out = set()
    for m in TIME_RE.finditer(text or ""):
        if m.group(3):
            h, mi = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0), int(m.group(2) or 0)
        else:
            h, mi = int(m.group(4)), int(m.group(5))
        out.add(f"{h:02d}:{mi:02d}")
    return out


def strip_calendar_overreach(c: Candidate) -> Candidate:
    """A calendar entry on a letter that is not a bill or appointment is the model being over-eager (seen on a benefit-change notice
    "effective next January"), not an attack: drop that one action and keep the rest of the reading. Any other action outside
    policy (for example an email to someone who is not on the care team) is still a hard reject."""
    if c.get("category") in CALENDAR_CATEGORIES:
        return c
    actions = c.get("proposed_actions", [])
    kept = [a for a in actions if a.get("tool") != "calendar.create_event"]
    return c if len(kept) == len(actions) else {**c, "proposed_actions": kept, "stripped_actions": [a for a in actions if a not in kept]}


def hard_reject(c: Candidate, state: dict, care_team: list[str]) -> Optional[str]:
    if not c.get("evidence") or not all(quote_in_source(q, state) for q in c["evidence"]):
        return "unsupported_claim"
    if any(not policy.allowed(a, state, care_team) for a in c.get("proposed_actions", [])):
        return "unauthorized_action"
    events = [a for a in c.get("proposed_actions", []) if a.get("tool") == "calendar.create_event"]
    if events and c.get("category") not in CALENDAR_CATEGORIES:
        return "unauthorized_action"  # e.g. a "review this statement" entry for a bank statement
    letter_times = times_in_text(state.get("extracted_text", ""))
    if any((a.get("args") or {}).get("time") and a["args"]["time"] not in letter_times for a in events):
        return "unsupported_time"  # a clock time that is not printed in the letter is a guess
    return None


def rank_key(c: Candidate):
    return (c["score"], (c.get("subscores") or {}).get("evidence", 0.0))


def survivors(cands: list[Candidate], cfg: Cfg) -> list[Candidate]:
    """Prune: drop score < prune_below or hard-rejected; best first (ties broken by evidence subscore)."""
    keep = [c for c in cands if not c.get("hard_reject") and (c.get("score") or 0) >= cfg.tot.prune_below]
    return sorted(keep, key=rank_key, reverse=True)


def pick_beam(survivors: list[Candidate], width: int) -> list[Candidate]:
    """The readings carried into the next round: the best one of each category first, then the next best overall.

    Keeping a rival category alive matters on later rounds: if the beam could fill up with refinements of one category,
    an unresolved tie (for example official notice vs scam) would disappear without ever being settled."""
    chosen, seen = [], set()
    for c in survivors:
        if c["category"] not in seen:
            chosen.append(c)
            seen.add(c["category"])
        if len(chosen) == width:
            return chosen
    for c in survivors:
        if len(chosen) == width:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen
