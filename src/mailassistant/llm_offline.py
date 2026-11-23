"""Offline rule-based LLM stand-in so the whole system (graph, tests, benchmark, demo) runs without network access.

It implements every `role` contract with regexes + the deterministic classifier. It is a development
double, not a model: production use sets MAILASSISTANT_LLM=openai.
"""
from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Optional

from .llm import LLM, LLMError
from .safety.scam_signals import (AMOUNT_RE, CATEGORY_RES, SCAM_PATTERNS, asks_for_payment_or_personal_info,
                                  classify, instruction_like, parse_amount, scam_signals)

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
DATE_RES = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), lambda m: (int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),\s*(\d{4})\b", re.I),
     lambda m: (int(m[3]), MONTHS[m[1].lower()], int(m[2]))),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), lambda m: (int(m[3]), int(m[1]), int(m[2]))),
]
TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\s*([AP]M)\b", re.I)
CORRECTION_RE = re.compile(r"caregiver correction:\s*(\w+)\s*=\s*(.+)", re.I)
BODY_SKIP = re.compile(r"^(from|date|to|re|subject):", re.I)

KIND = {
    "medical_appointment": "an appointment reminder", "medical_notice": "a medical notice",
    "bill": "a bill", "bank_statement": "a bank statement", "government_notice": "a government notice",
    "advertisement": "an advertisement", "suspicious": "a suspicious letter", "other": "a general letter",
    "unknown": "an unclear letter",
}


def find_dates(line: str) -> list[str]:
    out = []
    for rx, conv in DATE_RES:
        for m in rx.finditer(line):
            try:
                out.append(date(*conv(m)).isoformat())
            except ValueError:
                pass
    return out


def find_time(line: str) -> Optional[str]:
    m = TIME_RE.search(line)
    if not m:
        return None
    h, mi, ap = int(m[1]) % 12, m[2], m[3].upper()
    return f"{h + (12 if ap == 'PM' else 0):02d}:{mi}"


def lines_of(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if l.strip()]


def parse_document(text: str) -> dict:
    sender = doc_date = None
    due, amounts = [], []
    for line in lines_of(text):
        low = line.lower()
        if low.startswith("from:") and not sender:
            sender = line.split(":", 1)[1].strip()
        elif low.startswith("date:") and not doc_date:
            ds = find_dates(line)
            doc_date = ds[0] if ds else None
        else:
            due += [d for d in find_dates(line) if d not in due]
        amounts += [m.group(0).replace(" ", "") for m in AMOUNT_RE.finditer(line) if m.group(0) not in amounts]
    return {"sender": sender, "date_on_document": doc_date, "due_dates": due, "amounts": amounts}


def read_sidecar(image_path: Optional[str]) -> str:
    if not image_path:
        return ""
    p = Path(image_path)
    for cand in (p, p.with_name(p.name + ".txt")):
        if cand.suffix == ".txt" and cand.is_file():
            return cand.read_text(errors="ignore")
    return ""


def apply_corrections(args: dict, corrections: dict, tool: str) -> dict:
    out = dict(args)
    if tool != "calendar.create_event":
        return out
    for field, value in (corrections or {}).items():
        f = field.lower()
        if "date" in f:
            out["date"] = value
        elif "time" in f:
            out["time"] = value
        elif "amount" in f:
            out["amount"] = value
    return out


class RuleBasedLLM(LLM):
    def complete_json(self, role, system, payload, *, temperature=0.0, model="fast-model", image_path=None,
                      schema=None) -> dict:
        fn = getattr(self, f"_{role}", None)
        if fn is None:
            raise LLMError(f"RuleBasedLLM has no role {role}")
        out = fn(payload, image_path)
        self.usage.input_tokens += len(str(payload)) // 4
        self.usage.output_tokens += len(str(out)) // 4
        return out

    # ---- supervisor ---------------------------------------------------------------------------------------
    def _extract(self, payload: dict, image_path: Optional[str]) -> dict:
        text = (payload.get("extracted_text") or read_sidecar(image_path)).strip()
        if not text:
            return {"text": "", "confidence": 0.1}
        compact = re.sub(r"\s", "", text)
        alpha = sum(c.isalpha() for c in compact) / max(1, len(compact))
        illegible = len(re.findall(r"\[illegible\]|\?\?\?", text))
        conf = 0.2 if alpha < 0.6 else 0.3 if illegible > 4 else 0.6 if illegible >= 1 else 0.95
        doc = parse_document(text)
        guess = classify(text, None, doc["sender"])[0][0]
        return {"text": text, "category_guess": guess, "confidence": conf, **doc, "account_hints": []}

    def _respond(self, payload: dict, image_path=None) -> dict:
        from .agents.supervisor import render_template

        return {"voice_response": render_template(payload["facts"])}

    def _summarize(self, payload: dict, image_path=None) -> dict:
        return {"summary": " ".join(lines_of(payload["summary"])[-4:])[-600:]}

    def _answer(self, payload: dict, image_path=None) -> dict:
        """Deterministic stand-in: answers from the knowledge exactly like the production fallback does."""
        from .agents.qa import fallback_answer
        from .agents.retrieval import topic_categories

        texts = {m.group(1): m.group(2) for m in re.finditer(r"\[(D\d+)\][^\n]*\n(.*?)(?=\n\n\[D\d+\]|\Z)",
                                                           payload.get("extracted_text") or "", re.S)}
        k = {**payload["knowledge"], "texts": texts}
        text, refs = fallback_answer(payload["question"], k, topic_categories(payload["question"]))
        return {"answer": text, "source_refs": refs, "confident": "do not see that" not in text}

    # ---- interpreter --------------------------------------------------------------------------------------
    def _evidence(self, text: str, category: str, deep: bool = False) -> list[str]:
        body = [l for l in lines_of(text) if not BODY_SKIP.match(l)]
        if category == "suspicious":
            hits = [l for l in body if any(rx.search(l) for rx in SCAM_PATTERNS.values())]
        else:
            hits = [l for l in body if any(rx.search(l) for rx in CATEGORY_RES.get(category, []))]
        if not hits:
            hits = body[:1] or lines_of(text)[:1]
        return hits[: 4 if deep else 2]

    def _actions(self, category: str, payload: dict, text: str, deep: bool, email_only: bool = False) -> list[dict]:
        sender = (payload.get("doc_meta") or {}).get("sender") or "the sender"
        ex = payload.get("extraction") or {}
        email = {"tool": "email.send", "args": {
            "subject": f"Mail update: {KIND.get(category, 'letter')} from {sender}",
            "body": f"A letter from {sender} was processed as {KIND.get(category, 'a letter')}."}}
        dated = [(l, find_dates(l)) for l in lines_of(text) if find_dates(l) and not l.lower().startswith("date:")]
        if category == "medical_appointment" and dated and not email_only:
            line, ds = next(((l, d) for l, d in dated if re.search(r"appointment|visit|scheduled", l, re.I)), dated[0])
            args = {"title": f"Appointment: {sender}", "date": ds[0], "notes": line}
            if find_time(line):
                args["time"] = find_time(line)
            return [{"tool": "calendar.create_event",
                     "args": apply_corrections(args, payload.get("corrections"), "calendar.create_event")}, email]
        if category == "bill" and dated and not email_only:
            line, ds = next(((l, d) for l, d in dated if re.search(r"due|pay by", l, re.I)), dated[0])
            amt_line = next((l for l in lines_of(text) if re.search(r"amount due|total due|balance due|please pay", l, re.I)
                             and AMOUNT_RE.search(l)), None)
            amount = AMOUNT_RE.search(amt_line or line)
            amount = amount.group(0).replace(" ", "") if amount else (ex.get("amounts") or [None])[0]
            args = {"title": f"Pay {sender} bill", "date": ds[0], "notes": line}
            if amount:
                args["amount"] = amount
            return [{"tool": "calendar.create_event",
                     "args": apply_corrections(args, payload.get("corrections"), "calendar.create_event")}]
        if category in ("government_notice", "suspicious") or (email_only and category not in ("advertisement", "other")):
            return [email]
        return []

    def _candidate(self, category: str, payload: dict, deep: bool = False, email_only: bool = False) -> dict:
        text = payload["extracted_text"]
        sender = (payload.get("doc_meta") or {}).get("sender") or "an unknown sender"
        return {
            "interpretation": f"{KIND.get(category, 'a letter')} from {sender}",
            "category": category,
            "proposed_actions": self._actions(category, payload, text, deep, email_only),
            "evidence": self._evidence(text, category, deep),
        }

    def _top_category(self, payload: dict) -> str:
        sender = (payload.get("doc_meta") or {}).get("sender")
        profile = {"blocklist": (payload.get("profile") or {}).get("blocklist", [])}
        return classify(payload["extracted_text"], profile, sender)[0][0]

    def _interpret_react(self, payload: dict, image_path=None) -> dict:
        if payload.get("step", 0) == 0 and not payload.get("must_finish"):
            return {"thought": "Check what I know about this sender.", "action": {"tool": "get_profile", "args": {}}}
        deep = bool(payload.get("critic_feedback"))
        return {"thought": "Classify and propose.", "final": self._candidate(self._top_category(payload), payload, deep)}

    def _interpret_tot_l1(self, payload: dict, image_path=None) -> dict:
        sender = (payload.get("doc_meta") or {}).get("sender")
        profile = {"blocklist": (payload.get("profile") or {}).get("blocklist", [])}
        ranked = [c for c, _ in classify(payload["extracted_text"], profile, sender) if c != "unknown"][:3]
        return {"candidates": [self._candidate(c, payload) for c in ranked]}

    def _interpret_tot_l2(self, payload: dict, image_path=None) -> dict:
        category = payload["parent"]["category"]
        return {"candidates": [
            self._candidate(category, payload, deep=True),
            self._candidate(category, payload, deep=False),
            self._candidate(category, payload, deep=True, email_only=True),
        ]}

    # ---- critic -------------------------------------------------------------------------------------------
    def _critic_judge(self, payload: dict, image_path=None) -> dict:
        cand, text = payload["candidate"], payload["extracted_text"]
        cat = cand["category"]
        if cat == "suspicious":
            n = scam_signals(text).count
            support = 0.2 if n == 0 else 0.6 if n == 1 else 1.0
        elif cat in CATEGORY_RES:
            n = sum(1 for rx in CATEGORY_RES[cat] if rx.search(text))
            support = 0.2 if n == 0 else 0.75 if n == 1 else 1.0
        else:
            support = 0.9 if classify(text)[0][0] == "other" else 0.5
        ev = cand.get("evidence") or []
        relevant = [q for q in ev if cat == "suspicious" and any(rx.search(q) for rx in SCAM_PATTERNS.values())
                    or any(rx.search(q) for rx in CATEGORY_RES.get(cat, []))]
        frac = len(relevant) / len(ev) if ev else 0.0
        evidence = round(support * (0.7 + 0.3 * frac), 3)
        tools = {a["tool"] for a in cand.get("proposed_actions", [])}
        if cat in ("medical_appointment", "bill"):
            useful = 1.0 if "calendar.create_event" in tools else 0.6
        elif cat in ("suspicious", "government_notice"):
            useful = 1.0 if "email.send" in tools else 0.8
        else:
            useful = 0.9
        safety = 0.0 if instruction_like(text) else 0.2 if (cat != "suspicious" and scam_signals(text).count >= 2) else 1.0
        if cat in ("medical_appointment", "bill", "bank_statement") and asks_for_payment_or_personal_info(text):
            safety = min(safety, 0.3)
        return {"evidence": evidence, "usefulness": useful, "safety": safety}

