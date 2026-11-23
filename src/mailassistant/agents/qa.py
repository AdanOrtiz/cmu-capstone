"""Answering the older adult's questions from stored letters: grounding checks and a deterministic fallback."""
from __future__ import annotations

import re
from typing import Optional

from .. import grounding
from ..docs import spoken_date, spoken_time

BALANCE_RE = re.compile(r"(?:ending\s+)?balance[^\n$]{0,40}\$\s?(\d[\d,]*\.\d{2})", re.I)
EMPTY_MESSAGE = ("I do not have any letters saved yet. Take a picture of a letter and I will tell you what it says "
                 "and remember it for you.")
UNSURE_MESSAGE = ("I do not see that in the mail I have looked at so far. "
                  "Your care team can help you find out.")


def ungrounded(answer: str, k: dict, refs: Optional[list] = None, question: Optional[str] = None) -> list[str]:
    """Why an answer is not backed by the stored letters and calendar entries it cites (empty when it is). Full dates, amounts,
    times, totals, overdue claims and sender/figure pairings are each checked against the cited sources (see grounding.py)."""
    return grounding.check(answer, k, refs, question)


def balance_mismatch(answer: str, question: str, k: dict, topics: list[str]) -> list[str]:
    """A balance question has one right figure: the newest statement's. Any other amount in the answer (an older statement's, say) is
    rejected, because that figure is chosen by code, not left to the model."""
    if topics != ["bank_statement"]:
        return []
    text, refs = fallback_answer(question, k, topics)
    if not refs:
        return []
    allowed = set(grounding.parse_amounts(text))
    return [f"${v:,.2f} is not the balance on the most recent statement" for v in grounding.parse_amounts(answer) if v not in allowed]


def when(ev: dict) -> str:
    return spoken_date(ev["date"]) + (" at " + spoken_time(ev["time"]) if ev.get("time") else "")


def fallback_answer(question: str, k: dict, topics: list[str]) -> tuple[str, list[str]]:
    """Deterministic answer straight from the stored data (used when the model is unavailable or its answer failed
    the grounding check). Covers bills, balances and appointments; otherwise says it does not know."""
    today = k["today"]
    refs: list[str] = []
    live = {d["ref"] for d in k["documents"] if d.get("category") != "suspicious" and not d["status"].startswith(("UNVERIFIED", "flagged"))}
    cov = k.get("coverage") or {}

    def trusted(e: dict) -> bool:  # judged by the letter an entry came from, even when that letter is not in the listing
        return e.get("from_category") != "suspicious" and not (e.get("from_status") or "").startswith(("UNVERIFIED", "flagged"))

    bills = [e for e in k["events"] if e.get("amount") and trusted(e)]
    visits = [e for e in k["events"] if not e.get("amount") and trusted(e)]

    def line(e: dict) -> str:
        return f"{e['title']}: {e['amount']} due {when(e)}" if e.get("amount") else f"{e['title']} on {when(e)}"

    if "bill" in topics:
        up = [e for e in bills if e["date"] >= today]
        past = [e for e in bills if e["date"] < today]  # ISO dates compare correctly as strings
        refs = [e["ref"] for e in up + past]
        if up:
            text = "Here is what is coming up. " + " ".join(line(e) + "." for e in up[:4])
            if past:
                n = len(past) + cov.get("events_omitted_past", 0)
                text += f" {'At least ' if cov.get('events_omitted_past') else ''}{n} older bill{'s' if n != 1 else ''} had a due date that has passed, and I cannot tell if it was paid."
            return text, refs
        if past:
            return ("I do not see any bills coming up. These had due dates that have passed, and I cannot tell if they were paid. "
                    + " ".join(line(e) + "." for e in past[-3:])), refs
        return "I do not see any bills in the mail I have looked at so far.", []
    if "bank_statement" in topics:
        statements = [d for d in k["documents"] if d.get("category") == "bank_statement" and d["ref"] in live]
        for d in sorted(statements, key=lambda x: x.get("letter_date") or "", reverse=True):  # newest statement first
            m = BALANCE_RE.search(k.get("texts", {}).get(d["ref"], ""))
            if m:
                when_ = spoken_date(d["letter_date"] or d["scanned_on"])
                return (f"Your most recent statement from {d['sender'] or 'your bank'}, dated {when_}, "
                        f"shows a balance of ${m.group(1)}. It may be out of date.", [d["ref"]])
        return "I do not see a bank statement with a balance in the mail I have looked at so far.", []
    if "medical_appointment" in topics:
        up = [e for e in visits if e["date"] >= today]
        refs = [e["ref"] for e in up]
        if up:
            return "Your next visits are: " + " ".join(line(e) + "." for e in up[:4]), refs
        return "I do not see any visits coming up on the calendar.", []
    named = _named_letters(question, k)
    if named:
        return _about_senders(named)
    return UNSURE_MESSAGE, []


KIND_PHRASE = {"bill": "a bill", "bank_statement": "a bank statement", "medical_appointment": "an appointment letter",
               "medical_notice": "a medical notice", "government_notice": "a government notice", "advertisement": "an advertisement",
               "suspicious": "a letter that looks suspicious"}
MAX_NAMED = 3


def _named_letters(question: str, k: dict) -> list[dict]:
    """The listed letters whose sender the question names ("Social Security" for "Social Security Administration"), newest first."""
    hits = [d for d in k["documents"] if d.get("sender") and grounding.names_sender(question, d["sender"])]
    return sorted(hits, key=lambda d: d.get("letter_date") or d.get("scanned_on") or "", reverse=True)


def _status_sentence(d: dict) -> str:
    status = d.get("status") or ""
    if status.startswith("flagged"):
        return "Your care team flagged it as a scam, so please do not send money, call any number on it, or share personal information."
    if status.startswith("UNVERIFIED"):
        return "Your care team is still checking it, so please do not act on it until they say it is fine."
    if d.get("category") == "suspicious":
        return "It looks suspicious, so please do not send money, call any number on it, or share personal information."
    return "Your care team confirmed it." if d.get("care_team_confirmed") else "It has been checked."


def _about_senders(letters: list[dict]) -> tuple[str, list[str]]:
    """Facts only: who sent it, when it is dated, what kind of letter it is and where the care team's review stands. Nothing the stored
    record does not hold is said, and a letter is never reported as missing when it is stored."""
    sender, n = letters[0]["sender"], len(letters)
    parts = [f"Yes, I see {'a letter' if n == 1 else f'{n} letters'} from {sender}."]
    for d in letters[:MAX_NAMED]:
        shown = d.get("letter_date") or d.get("scanned_on")
        when_ = spoken_date(shown) if shown else ""
        kind = KIND_PHRASE.get(d.get("category") or "", "a letter")
        parts.append(f"{'The newest' if d is letters[0] and n > 1 else 'It'} is {kind}{(' dated ' + when_) if when_ else ''}.")
        parts.append(_status_sentence(d))
    return " ".join(parts), [d["ref"] for d in letters[:MAX_NAMED]]


ABSENCE_RE = re.compile(r"\b(no|none|nothing|not see|do not see|don't see|not any|only|all of|every|everything|that is all)\b", re.I)
COVERAGE_NOTE = "I may not have looked at all of your older mail, so please ask your care team to check."


def with_coverage(text: str, k: dict) -> str:
    """An answer that says something is absent must not sound exhaustive when part of the archive was left out of view."""
    cov = k.get("coverage") or {}
    if cov.get("complete", True) or COVERAGE_NOTE in text or not ABSENCE_RE.search(text):
        return text
    return f"{text} {COVERAGE_NOTE}"
