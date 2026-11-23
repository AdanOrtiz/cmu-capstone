"""Retrieval & Memory agent: the only agent that touches Chroma."""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Optional

from ..deps import Deps
from ..docs import doc_status, spoken_date
from ..grounding import names_sender
from ..mcp.client import MCPError, ToolNotAllowed
from ..memory.chroma_store import build_where
from ..observability import log, traced
from ..state import MailState

GOV = re.compile(r"\b(ssa|social security|medicare|irs|government)\b", re.I)
OFFICIAL = re.compile(r"\bofficial\b", re.I)
WINDOWS = [(re.compile(r"past (?:year|12 months)|last year", re.I), 365),
           (re.compile(r"past (?:6|six) months", re.I), 183),
           (re.compile(r"past month|last month", re.I), 31)]


TOPICS = [
    (re.compile(r"\b(bills?|due|owe|owed|pay|paid|payments?|electric\w*|water|gas|utilit\w+|amount|late fee)\b", re.I), ["bill"]),
    (re.compile(r"\b(balance|bank|accounts?|statements?|checking|savings|deposits?|withdrawals?|money)\b", re.I), ["bank_statement"]),
    (re.compile(r"\b(appointments?|doctors?|dentist|clinic|visits?|medical|health|medicine|prescription)\b", re.I),
     ["medical_appointment", "medical_notice"]),
    # scams impersonate agencies, so a question about an agency also surfaces suspicious letters
    (re.compile(r"\b(social security|ssa|medicare|irs|tax(?:es)?|benefits?|government|cola)\b", re.I),
     ["government_notice", "medical_notice", "suspicious"]),
    (re.compile(r"\b(scams?|suspicious|fake|fraud\w*)\b", re.I), ["suspicious"]),
    (re.compile(r"\b(ads?|advertisements?|sales?|offers?|junk)\b", re.I), ["advertisement"]),
]
STATUS_WORDS = {"handled": "checked", "needs_review": "UNVERIFIED: the care team is still reviewing it",
                "scam": "flagged as a scam"}
MAX_DOCS, MAX_EVENTS, MAX_TEXT_DOCS, TEXT_CHARS, SEMANTIC_K = 40, 60, 6, 1800, 12
PAST_RE = re.compile(r"\b(last|past|previous|earlier|ago|history|already|paid|older?|before|used to)\b", re.I)


def topic_categories(question: str) -> list[str]:
    out: list[str] = []
    for rx, cats in TOPICS:
        if rx.search(question or ""):
            out += [c for c in cats if c not in out]
    return out


class RecallMixin:
    """Read-side of memory for answering the older adult's questions (Retrieval agent only)."""

    deps: Deps

    def _calendar(self) -> list[dict]:
        try:
            out = self.deps.mcp.call("retrieval", "calendar.list_events", {"start": "0000-01-01", "end": "9999-12-31"})
            return out.get("events", [])
        except (MCPError, ToolNotAllowed) as exc:
            log.warning({"event": "recall_calendar_unavailable", "error": type(exc).__name__})
            return []

    def _doc_entry(self, row: dict) -> dict:
        rec, meta = row["record"], row["record"].get("doc_meta") or {}
        feedback = self.deps.db.feedback_for(row["document_id"])
        status = doc_status(rec, row["ts"], feedback)
        ext, sel = rec.get("extraction") or {}, rec.get("selected") or {}
        return {
            "document_id": row["document_id"], "letter_date": ext.get("date_on_document"), "scanned_on": meta.get("date_received"),
            "sender": meta.get("sender"), "category": sel.get("category") or meta.get("category"),
            "status": STATUS_WORDS.get(status, status), "_status": status, "summary": sel.get("interpretation") or "",
            "care_team_confirmed": status != "scam" and any(f["kind"] == "confirm" for f in feedback),
            "amounts": ext.get("amounts") or rec.get("amounts") or [], "dates_mentioned": ext.get("due_dates") or [],
            "_text": rec.get("extracted_text") or "",
        }

    def _events(self, mine: set, today: date, question: str) -> tuple[list[dict], dict]:
        """This user's calendar entries within the context budget: upcoming ones first (they are what people ask about),
        the most recent past ones after them, or the other way round when the question is about the past."""
        entries = []
        for j, ev in enumerate(self._calendar(), 1):
            owner = (ev.get("metadata") or {}).get("document_id")
            if owner and owner not in mine:  # the calendar is shared; only this user's letters' events count
                continue
            ev_date = date.fromisoformat(ev["date"]) if re.match(r"^\d{4}-\d{2}-\d{2}$", ev.get("date") or "") else None
            delta = (ev_date - today).days if ev_date else None  # computed here: models are unreliable at date arithmetic
            entries.append({"ref": f"E{j}", "title": ev.get("title"), "date": ev.get("date"), "time": ev.get("time"), "amount": ev.get("amount"),
                            "_owner": owner, "timing": None if delta is None else "past" if delta < 0 else "today" if delta == 0 else "upcoming",
                            "days_until": delta})
        key = lambda e: (e["date"] or "", e["time"] or "")
        upcoming = sorted((e for e in entries if e["timing"] != "past"), key=key)
        past = sorted((e for e in entries if e["timing"] == "past"), key=key, reverse=True)
        past_share = MAX_EVENTS * 3 // 4 if PAST_RE.search(question or "") else MAX_EVENTS // 4
        take_past = min(len(past), max(past_share, MAX_EVENTS - len(upcoming)))
        take_up = min(len(upcoming), MAX_EVENTS - take_past)
        chosen = sorted(upcoming[:take_up] + past[:take_past], key=key)
        return chosen, {"events_total": len(entries), "events_listed": len(chosen),
                        "events_omitted_upcoming": len(upcoming) - take_up, "events_omitted_past": len(past) - take_past}

    def knowledge(self, user_id: str, question: str) -> dict:
        """Everything the assistant may use to answer: the document index, the calendar, and the full text of the most
        relevant letters. The whole archive is searched first (topic, sender, meaning); only then is the result cut to the
        context budget, and `coverage` says what was left out so an answer never claims to be exhaustive when it is not."""
        d = self.deps
        today = d.today()
        all_rows = d.db.list_documents(user_id)
        mine = {r["document_id"] for r in all_rows}
        index = [self._doc_entry(r) for r in all_rows]  # every letter, newest scan first
        by_id = {e["document_id"]: e for e in index}
        events, ev_cov = self._events(mine, today, question)

        low, cats = (question or "").lower(), topic_categories(question)
        newest = sorted(index, key=lambda x: x["letter_date"] or x["scanned_on"] or "", reverse=True)
        sender_hits = [x for x in newest if len(x["sender"] or "") >= 4 and names_sender(question, x["sender"])]
        semantic, search = [], "ok"
        try:
            for h in d.chroma.query(user_id, question, k=SEMANTIC_K, min_relevance=0.0) if index else []:
                doc = by_id.get(h["metadata"].get("document_id"))  # older letters are resolved from the full index
                if doc and doc not in semantic:
                    semantic.append(doc)
        except Exception as exc:  # Chroma / embedder unavailable: topic routing and the index still work
            log.warning({"event": "recall_chroma_unavailable", "error": type(exc).__name__})
            search = "unavailable"
        topic_all = [x for c in cats for x in newest if x["category"] == c]
        topic_top = [x for c in cats for x in [y for y in newest if y["category"] == c][:3]]
        owners = [by_id[e["_owner"]] for e in events if e["_owner"] in by_id]

        picked: list[dict] = []
        for group in (sender_hits, semantic, owners, topic_all, index[:3], index):  # most specific first
            for doc in group:
                if doc not in picked:
                    picked.append(doc)
        listed = [x for x in index if x in picked[:MAX_DOCS]]  # keep the newest-scan-first order
        refs = {x["document_id"]: f"D{i}" for i, x in enumerate(listed, 1)}
        docs = [{**x, "ref": refs[x["document_id"]]} for x in listed]

        text_order: list[dict] = []
        for group in (sender_hits[:3], semantic[:3], topic_top, index[:3]):
            for doc in group:
                if doc in listed and doc not in text_order:
                    text_order.append(doc)
        texts = {refs[x["document_id"]]: x["_text"][:TEXT_CHARS] for x in text_order[:MAX_TEXT_DOCS] if x["_text"]}

        for ev in events:
            owner = by_id.get(ev.pop("_owner"))
            ev["from_document"] = refs.get(owner["document_id"]) if owner else None
            ev["from_status"], ev["from_category"] = (owner["status"], owner["category"]) if owner else (None, None)  # even when the letter is not listed
        public = [{k: v for k, v in doc.items() if not k.startswith("_")} for doc in docs]
        coverage = {"documents_total": len(index), "documents_listed": len(listed), "documents_omitted": len(index) - len(listed),
                    "texts_included": len(texts), "semantic_search": search, **ev_cov}
        coverage["complete"] = not coverage["documents_omitted"] and not coverage["events_omitted_upcoming"] and not coverage["events_omitted_past"]
        return {"today": today.isoformat(), "today_spoken": spoken_date(today.isoformat()), "documents": public, "events": events,
                "texts": texts, "coverage": coverage, "_internal": {x["ref"]: x for x in docs}}


class RetrievalAgent(RecallMixin):
    def __init__(self, deps: Deps):
        self.deps = deps

    def build_filters(self, question: Optional[str]) -> Optional[dict]:
        q = question or ""
        since = None
        for rx, days in WINDOWS:
            if rx.search(q):
                since = self.deps.today() - timedelta(days=days)
                break
        category = "government_notice" if GOV.search(q) else None
        exclude = ["advertisement", "suspicious"] if (OFFICIAL.search(q) and not category) else None
        return build_where(category=category, since=since, exclude_categories=exclude)

    @staticmethod
    def build_query(state: MailState) -> str:
        meta = state.get("doc_meta") or {}
        parts = [state.get("extracted_text", "")[:400], meta.get("sender") or "", state.get("user_question") or ""]
        return " ".join(p for p in parts if p)

    @traced("retrieval")
    def run(self, state: MailState) -> dict:
        d = self.deps
        user_id, meta = state["user_id"], state["doc_meta"]
        profile = d.profiles.load(user_id)
        chunks, unavailable = [], False
        try:
            chunks = d.chroma.query(
                user_id, self.build_query(state), k=d.cfg.retrieval.top_k,
                where=self.build_filters(state.get("user_question")), min_relevance=d.cfg.retrieval.min_relevance,
            )
            # Ingest only after retrieval so the document cannot retrieve itself.
            d.chroma.ingest(user_id, meta, state["extracted_text"])
        except Exception as exc:  # Chroma outage: continue with empty context, bias to ToT/escalation
            log.warning({"event": "chroma_unavailable", "error": type(exc).__name__})
            chunks, unavailable = [], True
        return {"retrieved_chunks": chunks, "user_profile": profile, "chroma_unavailable": unavailable}

    # Helpers used by the service layer (feedback loop); keeps Chroma access inside this agent.
    def mark_verified(self, user_id: str, document_id: str, category: Optional[str]) -> None:
        self.deps.chroma.mark_verified(user_id, document_id, category)

    def delete_document(self, user_id: str, document_id: str) -> None:
        self.deps.chroma.delete_document(user_id, document_id)
