"""Checks that every amount, date and time in a spoken answer can be traced to the letters or calendar entries it is ABOUT.

The model's wording is free, but its facts are not. Every figure the answer states is read out as a claim and must be supported by
a source the answer cites:

* Claims are recognised in every common spoken form: ``$82.14``, ``82.14 dollars``, ``ninety-nine dollars``; ``March 25, 2026``,
  ``25 March 2026``, ``the 25th of March``, ``2026-03-25``, ``3/25/2026``, ``March twenty-fifth, twenty twenty-six``;
  ``10:30 AM``, ``14:05``, ``noon``, ``ten o'clock``, ``half past ten``.
* **Unknown forms fail closed.** Any other figure left in the text (a stray number, a bare year, "15 days" that no cited entry
  supports) rejects the answer; "no claim recognised" never means "no claim made".
* **Each claim is bound to its subject, not to the union of the citations.** The nearest sender or topic words ("City Electric",
  "bill", "visit", "balance") decide which cited sources may vouch for it, so adding an unrelated valid citation cannot authorise a date
  that belongs to something else.
* A total is accepted only when asked for and equal to the sum of at most three cited amounts; "overdue" needs a cited calendar entry
  that is really in the past, and a past date is never "coming up"; letters that are unverified or flagged as scams never support an
  amount.

Limit: this is a precise, conservative check on stated figures, not an understanding of the sentence. When it cannot be sure, the answer
is replaced by the deterministic one built from the stored data.
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Iterable, Optional

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
MONTH_NUM = {m: i for i, m in enumerate(MONTHS, 1)} | {m[:3]: i for i, m in enumerate(MONTHS, 1)} | {"sept": 9}

ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
                                   "seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
ORDINALS = {w: i for i, w in enumerate("_ first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth "
                                      "fifteenth sixteenth seventeenth eighteenth nineteenth".split()) if w != "_"} | {"twentieth": 20, "thirtieth": 30}
_NUMWORD = "|".join(sorted([*ONES, *TENS, "hundred", "thousand"], key=len, reverse=True))
NUMWORDS = rf"(?:(?:{_NUMWORD})(?:[\s-]+(?:and\s+)?(?:{_NUMWORD}))*)"
_UNIT_ORD = "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth"
_UNIT_CARD = "one|two|three|four|five|six|seven|eight|nine"
DAYWORDS = (rf"(?:(?:twenty|thirty)[\s-](?:{_UNIT_ORD}|{_UNIT_CARD})|{'|'.join(sorted(ORDINALS, key=len, reverse=True))}|"
            rf"{'|'.join(sorted([w for w in ONES if w != 'zero'], key=len, reverse=True))}|twenty|thirty)")
YEARWORDS = (rf"(?:two\s+thousand(?:\s+and)?(?:[\s-]+(?:{_NUMWORD}))*|(?:nineteen|twenty)\s+(?:oh[\s-]+)?(?:{_NUMWORD})(?:[\s-]+(?:{_NUMWORD}))?)")
_MONTH = "|".join(sorted([*MONTH_NUM], key=len, reverse=True))
MONTH_RE = rf"(?:{_MONTH})\.?"
DAYTOK = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?|{DAYWORDS})"
YEARTOK = rf"(?:\d{{4}}|{YEARWORDS})"

REF_RE = re.compile(r"\s*[\(\[]\s*(?:[DE]\d+\s*[,;]?\s*)+[\)\]]|\b[DE]\d{1,2}\b")
AMT_SYMBOL = re.compile(r"\$\s?(\d[\d,]*(?:\.\d{1,2})?)")
AMT_DOLLARS = re.compile(r"\b(\d[\d,]*(?:\.\d{1,2})?)\s*(?:dollars?|bucks|usd|us dollars)\b", re.I)
AMT_WORDS = re.compile(rf"\b((?:a\s+)?{NUMWORDS})\s+(?:dollars?|bucks)\b(?:\s+and\s+({NUMWORDS})\s+cents?)?", re.I)
DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
DATE_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b")
DATE_MONTH_FIRST = re.compile(rf"\b({MONTH_RE})\s+(?:the\s+)?({DAYTOK})\b(?:\s*,?\s*({YEARTOK})\b)?", re.I)
DATE_DAY_FIRST = re.compile(rf"\b(?:the\s+)?({DAYTOK})\s+(?:of\s+)?({MONTH_RE})\b(?:\s*,?\s*({YEARTOK})\b)?", re.I)
TIME12 = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b\.?", re.I)
TIME24 = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b(?!\s*[ap]\.?m)", re.I)
_HOURW = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
_MINW = (r"(?:(?:twenty|thirty|forty|fifty)(?:[\s-](?:one|two|three|four|five|six|seven|eight|nine))?|ten|eleven|twelve|thirteen|fourteen|"
         r"fifteen|sixteen|seventeen|eighteen|nineteen|(?:oh[\s-]+)?(?:one|two|three|four|five|six|seven|eight|nine))")
TIME_WORDS = re.compile(rf"\b({_HOURW})(?:\s+({_MINW}))?\s+(o'?clock|(?:in the\s+)?(?:morning|afternoon|evening)|a\.?m\b\.?|p\.?m\b\.?)", re.I)
TIME_HALF = re.compile(rf"\b(half past|quarter past|quarter to)\s+({_HOURW}|\d{{1,2}})\b", re.I)
TIME_NOON = re.compile(r"\b(noon|midnight)\b", re.I)
REL_DAYS = re.compile(rf"\b(\d{{1,3}}|{NUMWORDS})\s+(days?|weeks?)\b", re.I)
PAST_REL = re.compile(r"\b(?:ago|overdue|late|passed|past due|since|was due|were due)\b", re.I)
_NOUNS = "bills?|letters?|visits?|appointments?|items?|statements?|messages?|payments?|events?|notices?"
COUNT_CLAIM = re.compile(rf"\b(\d{{1,3}}|{NUMWORDS})\s+((?:(?:older|more|other|new|upcoming|unpaid|total|past|overdue)\s+)*)({_NOUNS})\b", re.I)
NOUN_TOPIC = {"bill": "bill", "payment": "bill", "statement": "statement", "visit": "visit", "appointment": "visit"}
PAID_RE = re.compile(r"\b(?:has|have|had|was|were|is|are|been|already|got|be)\s+(?:been\s+|already\s+)?(?:paid|settled|cleared)\b|\bunpaid\b|"
                     r"\bpaid\s+(?:off|in full|already)\b", re.I)
PAID_RE_NEG = re.compile(r"\b(?:is|are|was|were|has|have|had|been|be)\s+(?:not|never)\s+(?:yet\s+|been\s+)*(?:paid|settled|cleared)\b|"
                         r"\b(?:isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't)\s+(?:yet\s+)?(?:been\s+)?(?:paid|settled|cleared)\b|"
                         r"\bnot\s+(?:yet\s+)?(?:been\s+)?paid\b|\bstill\s+(?:owe[sd]?|outstanding)\b|\boutstanding\b", re.I)
PAID_RE_EXTRA = re.compile(r"\b(?:you|i|we|they)\s+(?:have\s+|already\s+)?paid\b|\bpayment\s+(?:was|has been|had been)\s+(?:received|made)\b", re.I)
PAID_HEDGE_BEFORE = re.compile(r"(?:\b(?:cannot|can't|can not|could not|couldn't|do not|don't|not able to|unable to|not sure|unsure|no way)\b|\b(?:if|whether)\b)"
                               r"(?:(?!\band\b|\bbut\b|\bwhile\b)[^.;,]){0,60}$", re.I)
CLAUSE_SPLIT = re.compile(r"\s*(?:;|[\u2014\u2013()]|\s-\s|:\s|,\s*(?:while|but|whereas|though|although|yet|and|or|so|then|however)\b|"
                          r"\s+(?:while|whereas|but)\b)\s*", re.I)
REL_REF = re.compile(r"^\s*(after|before|from|since|following|prior to|until|past|beyond|of)\s+(?!now\b|today\b)", re.I)
REL_AFTER_PAST = re.compile(r"^\W{0,3}(?:ago|late|overdue|past due|earlier|since)\b", re.I)
REL_BEFORE_PAST = re.compile(r"\b(?:overdue|late|past due|passed|since|was due|were due)\W+(?:by\W+)?(?:about\W+)?(?:over\W+)?$", re.I)
SENDER_AFTER = re.compile(r"^\s*(?:from|by|of)\s+", re.I)
PAID_HEDGE = re.compile(r"\b(?:cannot|can't|can not|could not|couldn't|do not|don't|not able to|unable to|not sure|unsure|no way)\b[^.;]{0,50}\b(?:paid|payment|unpaid)\b|"
                        r"\b(?:if|whether)\b[^.;]{0,40}\b(?:paid|unpaid)\b", re.I)
TODAY_BEFORE = re.compile(r"\b(?:today|right now|current date|date today)\b[^.;]{0,20}$", re.I)
IS_TODAY_AFTER = re.compile(r"^[^.;]{0,30}?\b(?:which is|that is|being|i\.e\.)\s+today\b", re.I)
LEFTOVER_FIGURE = re.compile(r"\d[\d,]*(?:\.\d+)?")
LEFTOVER_MONEY_WORDS = re.compile(rf"\b{NUMWORDS}\s+(?:dollars?|bucks|cents?)\b", re.I)
DUE_CTX = re.compile(r"\b(?:due|deadline|payable|pay by|pay before)\b[^.;]{0,25}$", re.I)
DAYS_AFTER = re.compile(r"^\s*(?:more\s+)?(days?|weeks?)\b", re.I)
COUNT_AFTER = re.compile(r"^\s*(?:(?:older|more|other|new|upcoming|unpaid|total)\s+)*(?:bills?|letters?|visits?|appointments?|items?|statements?|"
                         r"messages?|payments?|events?|notices?)\b", re.I)
OVERDUE_RE = re.compile(r"\b(?:already|has|have)\s+passed\b|\boverdue\b|\bpast due\b|\bwas due\b|\bwere due\b", re.I)
FUTURE_RE = re.compile(r"\b(coming up|upcoming|is due|are due|will be|is scheduled|next)\b", re.I)
TOTAL_RE = re.compile(r"\b(total|altogether|in all|combined|sum|add(?:ed)? up|all together)\b", re.I)
TODAY_RE = re.compile(r"\b(today|right now|current date)\b", re.I)
SUFFIXES = {"company", "co", "inc", "corp", "corporation", "llc", "ltd", "the"}
KIND_WORDS = {
    "bill": re.compile(r"\b(bills?|owe[ds]?|payments?|pay(?:ing)?|amount|due|electric\w*|water|utility|gas|invoice)\b", re.I),
    "statement": re.compile(r"\b(balance|statements?|bank|account|deposits?)\b", re.I),
    "visit": re.compile(r"\b(visits?|appointments?|doctor|dentist|clinic|check-?up|medical)\b", re.I),
}
CATEGORY_KIND = {"bill": "bill", "bank_statement": "statement", "medical_appointment": "visit", "medical_notice": "visit"}


# ---- reading figures out of text ---------------------------------------------------------------------------------------------------
def to_float(text) -> Optional[float]:
    try:
        return round(float(str(text).replace("$", "").replace(",", "").replace(" ", "")), 2)
    except ValueError:
        return None


def words_to_int(text: str) -> Optional[int]:
    """"ninety-nine" -> 99, "one hundred and five" -> 105, "a thousand" -> 1000; None when it is not a plain number."""
    total = current = 0
    seen = False
    for w in re.split(r"[\s-]+", text.lower().strip()):
        if w in ("", "a", "and"):
            continue
        seen = True
        if w in ONES:
            current += ONES[w]
        elif w in TENS:
            current += TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w == "thousand":
            total, current = total + (current or 1) * 1000, 0
        else:
            return None
    return total + current if seen else None


def day_to_int(token: str) -> Optional[int]:
    token = token.lower().strip()
    if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?", token):
        return int(re.match(r"\d+", token).group())
    parts = re.split(r"[\s-]+", token)
    if len(parts) == 1:
        return ORDINALS.get(parts[0]) or ONES.get(parts[0]) or TENS.get(parts[0])
    if len(parts) == 2 and parts[0] in ("twenty", "thirty"):
        unit = ORDINALS.get(parts[1]) or ONES.get(parts[1])
        return TENS[parts[0]] + unit if unit else None
    return None


def year_to_int(token: Optional[str]) -> Optional[int]:
    if token is None:
        return None
    token = token.strip()
    if token.isdigit():
        return int(token)
    words = re.split(r"[\s-]+", token.lower())
    if words[:2] == ["two", "thousand"]:
        rest = words_to_int(" ".join(words[2:])) if words[2:] else 0
        return 2000 + rest if rest is not None else None
    if words[0] in ("nineteen", "twenty"):
        rest_words = [w for w in words[1:] if w != "oh"]
        rest = words_to_int(" ".join(rest_words))
        return (19 if words[0] == "nineteen" else 20) * 100 + rest if rest is not None and rest < 100 else None
    return None


Span = tuple[int, int]


def _free(span: Span, used: list[Span]) -> bool:
    return not any(span[0] < b and a < span[1] for a, b in used)


def extract(text: str) -> dict:
    """Every amount, date and time claim in the text, with its position. `bad` lists date or amount phrases that were recognised as
    such but could not be read (an unreadable year, for example), which are rejections in their own right."""
    text = text or ""
    used: list[Span] = []
    out: dict = {"dates": [], "amounts": [], "times": [], "bad": [], "rels": [], "counts": []}

    def take(m: re.Match) -> bool:
        if not _free(m.span(), used):
            return False
        used.append(m.span())
        return True

    for m in AMT_SYMBOL.finditer(text):
        if take(m) and (v := to_float(m.group(1))) is not None:
            out["amounts"].append((v, m.start()))
    for m in AMT_DOLLARS.finditer(text):
        if take(m) and (v := to_float(m.group(1))) is not None:
            out["amounts"].append((v, m.start()))
    for m in AMT_WORDS.finditer(text):
        if not take(m):
            continue
        dollars = words_to_int(m.group(1))
        cents = words_to_int(m.group(2)) if m.group(2) else 0
        if dollars is None or cents is None or cents > 99:
            out["bad"].append(m.group(0))
        else:
            out["amounts"].append((round(dollars + cents / 100, 2), m.start()))
    for m in DATE_ISO.finditer(text):
        if take(m):
            out["dates"].append(((int(m.group(1)), int(m.group(2)), int(m.group(3))), m.start()))
    for m in DATE_SLASH.finditer(text):
        if take(m):
            y = int(m.group(3))
            out["dates"].append(((y + 2000 if y < 100 else y, int(m.group(1)), int(m.group(2))), m.start()))
    for rx, order in ((DATE_MONTH_FIRST, "md"), (DATE_DAY_FIRST, "dm")):
        for m in rx.finditer(text):
            month_tok, day_tok = (m.group(1), m.group(2)) if order == "md" else (m.group(2), m.group(1))
            mo, d, y = MONTH_NUM.get(month_tok.lower().rstrip(".")), day_to_int(day_tok), year_to_int(m.group(3))
            if m.group(3) is not None and y is None:
                if take(m):
                    out["bad"].append(m.group(0))
                continue
            if mo is None or d is None or not take(m):
                continue
            out["dates"].append(((y, mo, d), m.start()))
    for m in TIME12.finditer(text):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if 1 <= h <= 12 and mi < 60 and take(m):
            out["times"].append(({(h % 12 + (12 if m.group(3).lower() == "p" else 0), mi)}, m.start()))
    for m in TIME24.finditer(text):
        if take(m):
            out["times"].append(({(int(m.group(1)), int(m.group(2)))}, m.start()))
    for m in TIME_WORDS.finditer(text):
        h = words_to_int(m.group(1))
        mi = words_to_int(m.group(2)) if m.group(2) else 0
        if h is None or mi is None or not take(m):
            continue
        marker = m.group(3).lower()
        if marker.startswith("o"):
            opts = {(h % 12, mi), (h % 12 + 12, mi)}
        elif "morning" in marker or marker.startswith("a"):
            opts = {(h % 12, mi)}
        else:
            opts = {(h % 12 + 12, mi)}
        out["times"].append((opts, m.start()))
    for m in TIME_HALF.finditer(text):
        h = words_to_int(m.group(2)) if not m.group(2).isdigit() else int(m.group(2))
        if h is None or not 1 <= h <= 12 or not take(m):
            continue
        kind = m.group(1).lower()
        base, mi = ((h - 1) % 12 or 12, 45) if kind == "quarter to" else (h, 30 if kind == "half past" else 15)
        out["times"].append(({(base % 12, mi), (base % 12 + 12, mi)}, m.start()))
    for m in TIME_NOON.finditer(text):
        if take(m):
            out["times"].append(({(12, 0)} if m.group(1).lower() == "noon" else {(0, 0)}, m.start()))
    for m in REL_DAYS.finditer(text):
        n = int(m.group(1)) if m.group(1).isdigit() else words_to_int(m.group(1))
        if n is not None and take(m):
            out["rels"].append((n * (7 if m.group(2).lower().startswith("week") else 1), m.start(), m.end()))
    for m in COUNT_CLAIM.finditer(text):
        n = int(m.group(1)) if m.group(1).isdigit() else words_to_int(m.group(1))
        if n is not None and take(m):
            out["counts"].append((n, m.group(2).lower().split(), m.group(3).lower().rstrip("s"), m.start(), m.end()))
    out["_used"] = used
    return out


def parse_amounts(text: str) -> list[float]:
    return [v for v, _ in sorted(extract(text)["amounts"], key=lambda x: x[1])]


def parse_dates(text: str) -> list[tuple[Optional[int], int, int]]:
    """(year or None, month, day) for every date written in the text. Impossible dates (February 31) are kept so they fail."""
    ex = extract(text)["dates"]
    iso = [d for d, pos in ex if DATE_ISO.match(text, pos)]
    slash = [d for d, pos in ex if DATE_SLASH.match(text, pos)]
    words = [d for d, pos in sorted(ex, key=lambda x: x[1]) if not DATE_ISO.match(text, pos) and not DATE_SLASH.match(text, pos)]
    return iso + slash + words


def parse_times(text: str) -> list[tuple[int, int]]:
    return [min(opts) for opts, _ in sorted(extract(text)["times"], key=lambda x: x[1])]


def leftover_figures(text: str, ex: dict) -> list[str]:
    """Figures in the text that are not part of any recognised claim: they cannot be checked, so they are rejected rather than
    ignored. (Counts like "2 bills" and day counts like "in 15 days" are claims of their own and are verified, not exempted.)"""
    used = ex["_used"]
    problems = [f"the figure '{m.group()}' is not one the sources can support" for m in LEFTOVER_FIGURE.finditer(text) if _free(m.span(), used)]
    problems += [f"the amount '{m.group()}' could not be read" for m in LEFTOVER_MONEY_WORDS.finditer(text) if _free(m.span(), used)]
    return problems


def sender_key(sender: Optional[str]) -> Optional[str]:
    """How an answer is likely to name a sender: its first two significant words ("City Electric Company" -> "city electric")."""
    words = [w for w in re.findall(r"[a-z0-9']+", (sender or "").lower()) if w not in SUFFIXES]
    key = " ".join(words[:2])
    return key if len(key) >= 4 else None


GENERIC_NAME_WORDS = {"administration", "department", "services", "service", "company", "center", "centers", "group", "national", "american",
                      "family", "health", "medical", "clinic", "utility", "utilities", "security", "federal", "united", "states", "general",
                      "association", "insurance", "corporation", "international", "systems", "solutions", "office"}


def sender_aliases(sender: Optional[str]) -> set[str]:
    """The ways a person is likely to name a sender in a question: the full name, its first two words, its initials ("ssa") and each
    distinctive word of six or more letters ("medicare" for "Centers for Medicare & Medicaid Services")."""
    low = (sender or "").lower()
    words = re.findall(r"[a-z0-9']+", low)
    sig = [w for w in words if w not in SUFFIXES and w not in {"for", "of", "and", "the"}]
    out = {low.strip(), sender_key(sender) or ""}
    if len(sig) >= 3:
        out.add("".join(w[0] for w in sig))
    out |= {w for w in sig if len(w) >= 6 and w not in GENERIC_NAME_WORDS}
    return {a for a in out if len(a) >= 3}


def names_sender(question: str, sender: Optional[str]) -> bool:
    """Does the question name this sender, by any of its aliases, as a whole word or phrase?"""
    q = (question or "").lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", q) for a in sender_aliases(sender))


# ---- what each source can vouch for ---------------------------------------------------------------------------------------------------
@dataclass
class Source:
    ref: str
    kind: str                       # "letter" or "calendar"
    trusted: bool
    topic: Optional[str] = None     # bill / statement / visit
    owners: set = field(default_factory=set)       # sender keys this source belongs to
    amounts: set = field(default_factory=set)
    dates: set = field(default_factory=set)        # (year, month, day)
    plain: set = field(default_factory=set)        # dates that are only the letter's own date or its scan date, never a due date
    days: set = field(default_factory=set)         # (month, day)
    times: set = field(default_factory=set)
    timing: Optional[str] = None                   # calendar entries: past / today / upcoming
    days_until: Optional[int] = None
    rel: set = field(default_factory=set)          # days from today to each of this source's due/event dates (negative = past)


def _absorb(src: Source, blobs: Iterable) -> None:
    for blob in blobs:
        if blob is None:
            continue
        text = str(blob)
        ex = extract(text)
        v = to_float(text) if re.fullmatch(r"\s*\$?\s*\d[\d,]*(?:\.\d{1,2})?\s*", text) else None
        src.amounts |= {a for a, _ in ex["amounts"]} | ({v} if v is not None else set())
        for (y, mo, d), _ in ex["dates"]:
            src.dates.add((y, mo, d))
            src.days.add((mo, d))
        for opts, _ in ex["times"]:
            src.times |= opts


def build_sources(k: dict) -> dict[str, Source]:
    """What each cited reference (D1, E2, ...) can vouch for."""
    out: dict[str, Source] = {}
    today = next((date(y, mo, d) for (y, mo, d), _ in extract(k.get("today", ""))["dates"] if y), None)
    keys = {d["ref"]: sender_key(d.get("sender")) for d in k.get("documents", [])}
    for d in k.get("documents", []):
        ref = d["ref"]
        trusted = d.get("category") != "suspicious" and not (d.get("status") or "").startswith(("UNVERIFIED", "flagged"))
        topic = CATEGORY_KIND.get(d.get("category") or "")
        if topic is None and KIND_WORDS["visit"].search(f"{d.get('summary') or ''} {(k.get('texts') or {}).get(ref) or ''}"):
            topic = "visit"  # an appointment notice from an agency (Social Security, Medicare) is filed as a government notice but is still about a visit
        src = Source(ref, "letter", trusted, topic=topic, owners={keys[ref]} if keys.get(ref) else set())
        _absorb(src, [*(d.get("amounts") or []), d.get("letter_date"), d.get("scanned_on"), d.get("summary"),
                      *(d.get("dates_mentioned") or []), (k.get("texts") or {}).get(ref)])
        own = {x for blob in (d.get("letter_date"), d.get("scanned_on")) for x, _ in extract(str(blob or ""))["dates"]}
        due = {x for blob in (d.get("dates_mentioned") or []) for x, _ in extract(str(blob))["dates"]}
        src.plain = own - due
        for y, mo, dd in due:  # a letter's recorded due dates only, not every date that appears in its text
            try:
                src.rel.add((date(y, mo, dd) - today).days) if (y and today) else None
            except ValueError:
                pass
        out[ref] = src
    for e in k.get("events", []):
        trusted = e.get("from_category") != "suspicious" and not (e.get("from_status") or "").startswith(("UNVERIFIED", "flagged"))
        owners = {keys[e["from_document"]]} if keys.get(e.get("from_document")) else set()
        owners |= {key for key in keys.values() if key and key in (e.get("title") or "").lower()}
        src = Source(e["ref"], "calendar", trusted, topic="bill" if e.get("amount") else "visit", owners=owners, timing=e.get("timing"),
                     days_until=e.get("days_until"))
        if e.get("days_until") is not None:
            src.rel.add(e["days_until"])
        _absorb(src, [e.get("amount"), e.get("date"), e.get("title")])
        if e.get("time"):
            for opts, _ in extract(str(e["time"]))["times"]:
                src.times |= opts
        out[e["ref"]] = src
    return out


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _anchors(sentence: str, keys: set) -> list[tuple[int, str, str]]:
    """Where the sentence names a sender or a topic: (position, "sender" | "topic", the key or topic)."""
    low = sentence.lower()
    found = []
    for key in keys:  # EVERY mention: the last "City Electric" in a sentence must anchor its own claim, not the earlier sender's
        start = low.find(key)
        while start >= 0:
            found.append((start, "sender", key))
            start = low.find(key, start + len(key))
    for word, stem in DESCRIPTORS.items():  # "your water bill" names the Water utility even without its full name
        for m in re.finditer(rf"\b{word}\b", low):
            found += [(m.start(), "sender", key) for key in keys if stem in key]
    for topic, rx in KIND_WORDS.items():
        found += [(m.start(), "topic", topic) for m in rx.finditer(sentence)]
    return sorted(found)


def _subject(pos: int, anchors: list, cited: list[Source]) -> tuple[list[Source], Optional[str]]:
    """The cited sources allowed to vouch for the claim at `pos`: those about the nearest sender or topic named in the sentence."""
    if not anchors:
        return cited, None
    nearest = sorted(anchors, key=lambda a: (a[0] > pos, abs(a[0] - pos)))  # the subject usually comes before its fact: nearest earlier word first
    for _, what, key in nearest:
        pool = [s for s in cited if (key in s.owners if what == "sender" else s.topic == key)]
        if what == "topic" and pool:
            # "your City Electric bill ...": the topic word is about the sender named beside it, when that sender has such a source
            near_sender = next((a for a in nearest if a[1] == "sender" and a[0] <= pos), None)
            if near_sender:
                narrowed = [s for s in pool if near_sender[2] in s.owners]
                if narrowed:
                    return narrowed, near_sender[2]
        if pool:
            return pool, key
    sender = next((a for a in nearest if a[1] == "sender"), None)
    return [], (sender or nearest[0])[2]


OWNER_PATTERNS = [
    re.compile(r"\b(?:[Yy]our|[Tt]he)\s+((?:[A-Z][\w&'.-]*\s+){1,4})(?:bills?|statements?|accounts?|payments?|invoices?|appointments?|visits?)\b"),
    re.compile(r"((?:[A-Z][\w&'.-]*\s+){1,4})(?:has |have )?(?:sent|mailed|billed|issued|charged)\b"),
    re.compile(r"\b(?:bills?|letters?|statements?|notices?)\s+(?:from|by)\s+((?:[A-Z][\w&'.-]*\s*){1,4})"),
    re.compile(r"((?:[A-Z][\w&.-]*\s+){0,3}[A-Z][\w&.-]*)'s\s+(?:bills?|statements?|accounts?|payments?|invoices?|appointments?|visits?|letters?)\b"),
]
DESCRIPTORS = {"water": "water", "electric": "electric", "electricity": "electric", "gas": "gas", "phone": "phone", "internet": "internet"}
OWNER_STOP = {"your", "you", "the", "this", "that", "i", "we", "they", "he", "she", "it", "a", "an", "and", "but", "also", "today", "however",
              "please", "here", "there", "both", "all", "each", "my", "our", "their", "doctor", "doctor's", "dentist", "dentist's", "clinic", "medical",
              "water", "electric", "gas", "phone", "internet", "credit", "card", "bank", "checking", "savings", "monthly", "latest", "recent", "last",
              "next", "new", "old", "first", "second", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december",
              "january", "february"}


LOWER_OWNER = re.compile(r"\b(?:[Yy]our|[Tt]he)\s+((?:[a-z][\w&'.-]*\s+){1,3})(?:bills?|statements?|invoices?)\b")
DESC_BILL = re.compile(r"\b(water|electric|electricity|gas|phone|internet)\s+(?:bills?|statements?|accounts?)\b", re.I)
LOWER_STOP = OWNER_STOP | {"monthly", "weekly", "yearly", "annual", "current", "upcoming", "unpaid", "overdue", "total", "other", "only", "main", "same", "bank",
                           "utility", "utilities", "home", "household", "family", "care", "insurance", "health", "tax", "recent", "previous", "earlier",
                           "later", "remaining", "outstanding", "regular", "usual", "own", "two", "three", "four", "five", "most", "every", "any", "some"}


def _unknown_owners(clause: str, known: set) -> list[str]:
    """A claim about "your Acme Energy bill" or "Acme Energy sent you 2 bills" names an owner that no letter on file has. It must be
    rejected, not quietly attributed to whatever else was cited."""
    out = []
    for m in DESC_BILL.finditer(clause):  # "your gas bill": a utility that no letter on file belongs to
        stem = DESCRIPTORS[m.group(1).lower()]
        if not any(stem in k for k in known):
            out.append(f"it mentions a {m.group(1).lower()} bill, but no letter on file is from a {m.group(1).lower()} sender")
    for m in LOWER_OWNER.finditer(clause):  # "your acme energy bill", written in lower case
        words = [w for w in m.group(1).split() if w.lower().strip(".,'") not in LOWER_STOP]
        owner = " ".join(words)
        if words and sender_key(owner) and not any(k in owner.lower() or sender_key(owner) in k for k in known):
            out.append(f"it names '{owner}', which is not the sender of any letter on file")
    for rx in OWNER_PATTERNS:
        for m in rx.finditer(clause):
            words = m.group(1).split()
            while words and words[0].lower().strip(".,'") in OWNER_STOP:  # "Your", "The", "Doctor" ... lead the phrase, they are not the name
                words.pop(0)
            owner = " ".join(words).strip(" .,")
            key = sender_key(owner)
            if not key or not words or all(w.lower().strip(".,'") in OWNER_STOP for w in words):
                continue
            if not any(k in owner.lower() or key in k for k in known):
                out.append(f"it names '{owner}', which is not the sender of any letter on file")
    return out


def _clauses(text: str) -> list[str]:
    """The text as separate clauses (sentences, then split at ";" "but" "while" ", and" ...). Polarity, timing, hedges and the sender a
    claim is about are all read inside its own clause, never from a neighbouring one."""
    return [c for sentence in _sentences(text) for c in CLAUSE_SPLIT.split(sentence) if c.strip()]


def _unhedged_paid(clause: str) -> bool:
    """Does the clause assert that something was paid, without a hedge that applies to that very assertion ("I cannot tell if it was paid")?"""
    for m in [*PAID_RE.finditer(clause), *PAID_RE_EXTRA.finditer(clause), *PAID_RE_NEG.finditer(clause)]:
        if not PAID_HEDGE_BEFORE.search(clause[:m.end()]):
            return True
    return False


def _is_past(s: Source) -> bool:
    # a calendar entry that is in the past, or a BILL whose recorded due dates are all in the past (a statement's date is not a deadline)
    return s.timing == "past" or (s.kind == "letter" and s.topic == "bill" and bool(s.rel) and max(s.rel) < 0)


def _check_count(n: int, adjs: list, noun: str, cited: list[Source]) -> list[str]:
    """"You have 2 bills": the number must equal what the answer actually cites (for that topic and timing), never be taken on trust."""
    topic = NOUN_TOPIC.get(noun)
    letters = [s for s in cited if s.kind == "letter" and (topic is None or s.topic == topic)]
    pool = letters if (letters and noun != "event") else [s for s in cited if s.kind == "calendar" and (topic is None or s.topic == topic)]
    if {"older", "past", "overdue"} & set(adjs):
        pool = [s for s in pool if _is_past(s)]
    elif "upcoming" in adjs:
        pool = [s for s in pool if s.timing in ("upcoming", "today") or (s.kind == "letter" and s.rel and max(s.rel) >= 0)]
    if n == len(pool):
        return []
    return [f"'{n} {' '.join(adjs + [noun])}' does not match the {len(pool)} such item(s) the answer cites"]


def check(answer: str, k: dict, refs: Optional[list] = None, question: Optional[str] = None) -> list[str]:
    """Reasons the answer is not supported by what it cites (empty when everything traces back to the right source)."""
    answer = REF_RE.sub("", answer or "")
    sources = build_sources(k)
    explicit = refs is not None
    cited = [sources[r] for r in dict.fromkeys(refs or []) if r in sources] if explicit else list(sources.values())
    problems: list[str] = []
    whole = extract(answer)
    if explicit and (whole["amounts"] or whole["dates"] or whole["times"]) and not cited:
        return ["states amounts or dates but cites no source that exists"]

    today = {d for d, _ in extract(k.get("today", ""))["dates"]}
    trusted_amounts = set().union(*(s.amounts for s in cited if s.trusted)) if cited else set()
    total_asked = question is None or bool(TOTAL_RE.search(question))
    sums = set()
    if total_asked and 1 < len(trusted_amounts) <= 30:
        for r in (2, 3):
            sums |= {round(sum(c), 2) for c in itertools.combinations(sorted(trusted_amounts), r)}
    keys = {key for s in sources.values() for key in s.owners}

    problems += [f"'{b}' could not be read as a figure" for b in whole["bad"]]
    problems += leftover_figures(answer, whole)
    previous: list = []
    for sentence in _clauses(answer):
        ex = extract(sentence)
        anchors = _anchors(sentence, keys)
        if not anchors and previous:  # a fragment ("..., and $46.30 more") is about what the clause before it was about
            anchors = [(-1000 + i, what, key) for i, (_, what, key) in enumerate(previous)]
        previous = anchors
        if keys:
            problems += _unknown_owners(sentence, keys)
        total_sentence = bool(TOTAL_RE.search(sentence))
        for v, pos in ex["amounts"]:
            pool, why = _subject(pos, anchors, cited)
            good = set().union(*(s.amounts for s in pool if s.trusted)) if pool else set()
            if round(v, 2) in good or (total_asked and total_sentence and round(v, 2) in sums):
                continue
            if any(not s.trusted and v in s.amounts for s in cited):
                problems.append(f"${v:,.2f} is only in a letter that is unverified or flagged as a scam")
            elif not pool:
                problems.append(f"${v:,.2f} is stated about {why} but no cited source is about that")
            elif round(v, 2) in trusted_amounts:
                problems.append(f"${v:,.2f} belongs to a different letter than the {why} one it is stated about")
            else:
                problems.append(f"${v:,.2f} is not in any source this answer cites")
        for (y, mo, d), pos in ex["dates"]:
            shown = f"{y}-{mo:02d}-{d:02d}" if y else f"month {mo}, day {d}"
            try:
                date(y or 2000, mo, d)  # 2000 is a leap year, so "February 29" without a year is allowed
            except (ValueError, TypeError):
                problems.append(f"{shown} is not a real date")
                continue
            pool, why = _subject(pos, anchors, cited)
            due_ctx = bool(DUE_CTX.search(sentence[:pos]))  # "due ..." asks for a due date, not the letter's own date or scan date
            known = set().union(*(s.dates - (s.plain if due_ctx else set()) for s in pool)) if pool else set()
            days = {(m, dd) for _, m, dd in known} if due_ctx else (set().union(*(s.days for s in pool)) if pool else set())
            if TODAY_BEFORE.search(sentence[:pos]) and not due_ctx:  # "Today is March 10": today's date, stated as today's date
                known |= today
                days |= {(m, dd) for _, m, dd in today}
            if IS_TODAY_AFTER.match(sentence[pos:]) and ((y, mo, d) not in today and not (y is None and (mo, d) in {(m, dd) for _, m, dd in today})):
                problems.append(f"the date {shown} is called today, but today is {k.get('today')}")
                continue
            if (y is not None and (y, mo, d) in known) or (y is None and (mo, d) in days):
                continue
            if not pool:
                problems.append(f"the date {shown} is stated about {why} but no cited source is about that")
            elif any((y is not None and (y, mo, d) in s.dates) or (y is None and (mo, d) in s.days) for s in cited):
                problems.append(f"the date {shown} belongs to something other than the {why} one it is stated about")
            else:
                problems.append(f"the date {shown} is not in any source this answer cites")
        for n_days, pos, rend in ex["rels"]:
            pool, why = _subject(pos, anchors, cited)
            # direction comes from words attached to THIS duration ("15 days ago", "overdue by 15 days"), never from the rest of the sentence
            went_by = bool(REL_AFTER_PAST.match(sentence[rend:rend + 20]) or REL_BEFORE_PAST.search(sentence[max(0, pos - 25):pos]))
            want = -n_days if went_by else n_days
            ref = REL_REF.match(sentence[rend:rend + 25])
            if ref:
                # "15 days after your doctor visit": measured from another item, not from today. Only after/before an item whose date
                # we hold can be checked (difference of the two dates); every other reference is outside what can be supported.
                word = ref.group(1).lower()
                follow = sorted((a for a in anchors if a[0] >= rend), key=lambda a: a[0])
                ref_pool = _subject(follow[0][0], [follow[0]], cited)[0] if follow else []
                subj_pool = [s for s in pool if s not in ref_pool] or pool
                gap = n_days if word == "after" else -n_days if word == "before" else None
                if gap is not None and subj_pool and ref_pool and any(sr - rr == gap for s in subj_pool for r in ref_pool for sr in s.rel for rr in r.rel):
                    continue
                problems.append(f"'{n_days} day(s) {word} ...' is measured from another item and does not match the dates of the items cited")
                continue
            if pool and want in set().union(*(s.rel for s in pool)):
                continue
            where = f"for the {why} one" if why else "for anything it cites"
            problems.append(f"{'about' if want < 0 else 'in'} {n_days} day(s) is not supported {where} (a duration is bound to its own item and direction)")
        for n, adjs, noun, pos, end in ex["counts"]:
            owned = cited
            named = next((a for a in anchors if a[1] == "sender" and SENDER_AFTER.match(sentence[end:]) and 0 <= a[0] - end <= 40), None) \
                or next(iter(sorted((a for a in anchors if a[1] == "sender" and a[0] <= pos), key=lambda a: pos - a[0])), None)
            if named:  # "City Electric sent you 2 bills" / "2 bills from City Electric": count that sender's items only
                owned = [s for s in cited if named[2] in s.owners]
            problems += _check_count(n, adjs, noun, owned)
        if _unhedged_paid(sentence):
            problems.append("states whether something was paid, but nothing in the system records payments")
        for m in OVERDUE_RE.finditer(sentence):  # "overdue" is about the item it is said of, not about anything cited
            pool, why = _subject(m.start(), anchors, cited)
            if not any(_is_past(s) for s in pool):
                problems.append(f"calls {'the ' + why + ' item' if why else 'something'} overdue, but no cited entry for it is in the past")
        for opts, pos in ex["times"]:
            pool, why = _subject(pos, anchors, cited)
            known = set().union(*(s.times for s in pool)) if pool else set()
            if opts & known:
                continue
            h, mi = min(opts)
            problems.append(f"the time {h:02d}:{mi:02d} is not in a source about {why or 'this'}" if pool or why else f"the time {h:02d}:{mi:02d} is not in any source this answer cites")

    for clause in _clauses(answer):
        if FUTURE_RE.search(clause) and not OVERDUE_RE.search(clause):
            sd = [d for d, _ in extract(clause)["dates"]]
            if any(_is_past(s) and any(((y is None and (mo, d) in s.days) or (y, mo, d) in s.dates) for y, mo, d in sd) for s in cited):
                problems.append("describes a date that has already passed as coming up")
    return list(dict.fromkeys(problems))


def check_photo_response(text: str, facts: dict) -> list[str]:
    """The spoken reply after a photo: figures and dates must come from what the Supervisor was told about this letter."""
    text = REF_RE.sub("", text or "")
    ev = facts.get("event") or {}
    ex = extract(text)
    problems = [f"'{b}' could not be read as a figure" for b in ex["bad"]]
    allowed_amounts = set()
    for a in [*(facts.get("amounts") or []), ev.get("amount")]:
        if a:
            allowed_amounts |= set(parse_amounts(str(a))) | ({to_float(a)} if to_float(a) is not None else set())
    for v, _ in ex["amounts"]:
        if v not in allowed_amounts:
            problems.append(f"${v:,.2f} is not an amount found on this letter")
    known: set = set()
    for blob in [ev.get("date"), facts.get("event_when"), *(facts.get("dates") or [])]:
        known |= {d for d, _ in extract(str(blob or ""))["dates"]}
    known_days = {(mo, d) for _, mo, d in known}
    for (y, mo, d), _ in ex["dates"]:
        if y is not None and (y, mo, d) not in known:
            problems.append(f"the date {y}-{mo:02d}-{d:02d} is not on this letter")
        elif y is None and (mo, d) not in known_days:
            problems.append(f"the date month {mo}, day {d} is not on this letter")
    known_times: set = set()
    for blob in (ev.get("time"), facts.get("event_when")):
        for opts, _ in extract(str(blob or ""))["times"]:
            known_times |= opts
    for opts, _ in ex["times"]:
        if not opts & known_times:
            h, mi = min(opts)
            problems.append(f"the time {h:02d}:{mi:02d} is not on this letter")
    problems += [f"'{n} day(s)' cannot be checked for a letter that was just scanned" for n, *_ in ex["rels"]]
    problems += [f"'{n} {noun}' cannot be checked for a letter that was just scanned" for n, _, noun, _, _ in ex["counts"]]
    if any(_unhedged_paid(c) for c in _clauses(text)):
        problems.append("states whether something was paid, which a new letter cannot establish")
    problems += leftover_figures(text, ex)
    return problems
