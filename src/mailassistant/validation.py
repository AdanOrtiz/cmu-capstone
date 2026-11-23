"""Strict validation of domain values that reach calendar storage, corrections and prompts.

A pattern such as ``\\d{4}-\\d{2}-\\d{2}`` only checks shape: ``2026-99-99`` and ``29:99`` match it. Everything here parses the
value for real, so an impossible date or time is rejected where it enters the system (model output, proposed actions,
caregiver corrections) instead of being written to the calendar.
"""
from __future__ import annotations

import re
from datetime import date, time
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HHMM_RE = re.compile(r"^\d{2}:\d{2}$")
CORRECTABLE_FIELDS = ("date", "time", "amount", "sender")
MAX_AMOUNT_USD = 10_000_000
MAX_SENDER_CHARS = 120
CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
MIN_YEAR, MAX_YEAR = 1900, 2200  # a real letter date, not 0001 or 9999 produced by a bad read


def parse_iso_date(value: Any) -> Optional[date]:
    """The calendar date for a strict ``YYYY-MM-DD`` string, or None (wrong shape, impossible day or month, absurd year)."""
    if not isinstance(value, str) or not ISO_DATE_RE.match(value):
        return None
    try:
        d = date.fromisoformat(value)
    except ValueError:
        return None
    return d if MIN_YEAR <= d.year <= MAX_YEAR else None


def parse_hhmm(value: Any) -> Optional[time]:
    """The time for a strict 24-hour ``HH:MM`` string, or None (``29:99``, ``9:30``, ``24:00``)."""
    if not isinstance(value, str) or not HHMM_RE.match(value):
        return None
    hh, mm = int(value[:2]), int(value[3:])
    return time(hh, mm) if hh < 24 and mm < 60 else None


def is_iso_date(value: Any) -> bool:
    return parse_iso_date(value) is not None


def is_hhmm(value: Any) -> bool:
    return parse_hhmm(value) is not None


MONEY_RE = re.compile(r"^\$?\s?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?$")


def parse_money(value: Any) -> Optional[Decimal]:
    """The dollar amount for a WHOLE value such as ``$82.14``, ``1,234.50`` or ``82``, or None. No sign, no exponent, at most two
    decimals, correctly grouped thousands, finite and within range. (Finding amounts inside prose is a different job:
    ``safety.scam_signals.parse_amount`` does that, and would read "-$82.14" as 82.14.)"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            d = Decimal(str(value))
        except InvalidOperation:
            return None
        return d if d.is_finite() and d >= 0 and d == d.quantize(Decimal("0.01")) and d <= MAX_AMOUNT_USD else None
    if not isinstance(value, str):
        return None
    m = MONEY_RE.match(value.strip())
    if not m:
        return None
    d = Decimal(m.group(1).replace(",", "") + ("." + m.group(2) if m.group(2) else ""))
    return d if d <= MAX_AMOUNT_USD else None


def valid_amount(value: Any) -> bool:
    return parse_money(value) is not None


def normalize_money(value: Any) -> str:
    """The one spelling stored for an amount: ``$1,234.50``. Raises ValueError for anything that is not a whole, valid amount."""
    d = parse_money(value)
    if d is None:
        raise ValueError(f"{value!r} is not a valid amount; use a figure such as $82.14 (no sign, at most two decimals)")
    return f"${d:,.2f}"


def clean_text(value: Any, field: str, max_chars: int) -> str:
    """A bounded single-line string: trimmed, no control characters (a newline would let a value pose as another line)."""
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    if CONTROL_CHARS_RE.search(text):
        raise ValueError(f"{field} must not contain control characters or line breaks")
    if len(text) > max_chars:
        raise ValueError(f"{field} is too long (at most {max_chars} characters)")
    return text


def validate_correction(field: Any, value: Any) -> tuple[str, str]:
    """Check a caregiver correction before anything is re-run: the field must be one the assistant can correct and the
    value must be a real date, time, amount or sender name. Returns the cleaned (field, value); raises ValueError."""
    name = str(field or "").strip().lower()
    if name not in CORRECTABLE_FIELDS:
        raise ValueError(f"cannot correct {field!r}; choose one of: {', '.join(CORRECTABLE_FIELDS)}")
    raw = "" if value is None else str(value).strip()
    if name == "date":
        if not is_iso_date(raw):
            raise ValueError(f"{raw!r} is not a real date; use YYYY-MM-DD, for example 2026-03-25")
    elif name == "time":
        if not is_hhmm(raw):
            raise ValueError(f"{raw!r} is not a real time; use 24-hour HH:MM, for example 15:30")
    elif name == "amount":
        raw = normalize_money(raw)
    else:
        raw = clean_text(raw, "sender", MAX_SENDER_CHARS)
    return name, raw


CORRECTABLE_ACTION_FIELDS = ("date", "time", "amount")


def apply_corrections(actions: list, corrections: Optional[dict], earlier: Optional[list] = None) -> list:
    """A caregiver's correction is authoritative: it overrides the matching field of every calendar entry the assistant proposes, whether
    or not the model took it into account (a real model re-reads the letter and often proposes what the letter says). The values were
    validated and normalised when they were submitted. If the model proposed no calendar entry at all on the rerun but the correction is
    about one the letter already has (`earlier`: the calendar actions already recorded for it), that entry is carried forward with the
    correction applied, instead of the correction silently dropping it. Returns new action dicts; the input is not modified."""
    fields = {k.lower(): v for k, v in (corrections or {}).items() if k.lower() in CORRECTABLE_ACTION_FIELDS}
    if fields and earlier and not any(a.get("tool") == "calendar.create_event" for a in actions or []):
        actions = [*(actions or []), *({"tool": "calendar.create_event", "args": dict(e)} for e in earlier)]
    out = []
    for action in actions or []:
        action = {**action, "args": dict(action.get("args") or {})}
        if action.get("tool") == "calendar.create_event":
            action["args"].update(fields)
        out.append(action)
    return out
