"""Supervisor / Intake & Voice agent: image -> text + metadata, and the final plain-language response."""
from __future__ import annotations

import re
import shutil
import uuid
from datetime import date
from pathlib import Path

from .. import grounding
from ..deps import Deps
from ..docs import spoken_date, spoken_time
from ..llm import LLMError, LLMUnavailable, ask
from ..observability import log, traced
from ..schemas import AnswerModel, ExtractionModel, RespondModel
from ..state import CATEGORIES, MailState
from . import qa
from .retrieval import topic_categories

RETAKE_MESSAGE = ("I could not read that letter clearly. "
                  "Could you take another picture in good light, with the whole page in view?")
UNAVAILABLE_MESSAGE = ("I am having trouble reading letters right now. "
                       "Please try again in a few minutes, or ask your care team for help.")
IMAGE_MAGIC = {
    ".jpg": [b"\xff\xd8"], ".jpeg": [b"\xff\xd8"], ".png": [b"\x89PNG"], ".gif": [b"GIF8"],
    ".webp": [b"RIFF"], ".tif": [b"II*\x00", b"MM\x00*"], ".tiff": [b"II*\x00", b"MM\x00*"], ".heic": [b"ftyp"],
}
KIND = {
    "medical_appointment": "a reminder about a doctor's visit",
    "medical_notice": "a notice about your health care or coverage",
    "bill": "a bill",
    "bank_statement": "a bank statement",
    "government_notice": "an official government notice",
    "advertisement": "an advertisement, not a bill",
    "suspicious": "a scam letter",
    "other": "a letter",
}
UNSURE = ("not sure", "unsure", "care team")


REF_RE = re.compile(r"\s*[\(\[]\s*(?:[DE]\d+\s*[,;]?\s*)+[\)\]]|\b[DE]\d{1,2}\b")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def render_template(f: dict) -> str:
    """Deterministic plain-language fallback; also the offline LLM's responder."""
    sender = f" from {f['sender']}" if f.get("sender") else ""
    if f.get("provider_failure"):
        cause = ("the service that checks my work is not available right now" if f["provider_failure"]["kind"] == "unavailable"
                 else "part of my checking did not work")
        told = ("I told your care team, and they will look at it." if f["care_team_emailed"]
                else "I saved this letter for your care team, and they will look at it.")
        return (f"I could not finish checking this letter{sender} because {cause}, so I did not do anything with it. "
                f"{told} Please do not pay or call anyone about it yet.")
    if f["saved_for_care_team"]:
        return ("I am not able to finish this one right now. "
                "I saved this letter for your care team, and they will take a look.")
    if f["verdict"] == "verified" and f.get("needs_review"):
        kind = KIND.get(f["category"] or "other", "a letter")
        why = ("It overlaps with something already on the calendar. " if f["conflicts"]
               else "I could not add it to the calendar safely. ")
        return f"This looks like {kind}{sender}. {why}I asked your care team to check."
    if f["escalated"] or f["verdict"] != "verified":
        return (f"I am not sure about this letter{sender}, so I did not do anything with it. "
                "I told your care team, and they will look at it. Please do not pay or call anyone about it yet.")
    kind = KIND.get(f["category"] or "other", "a letter")
    out = [f"This looks like {kind}{sender}."]
    ev = f.get("event") or {}
    if f["category"] == "medical_appointment" and ev.get("date"):
        out.append(f"Your visit is on {spoken_date(ev['date'])}"
                   + (f" at {spoken_time(ev['time'])}." if ev.get("time") else "."))
    elif f["category"] == "bill" and ev.get("date"):
        out.append("You owe " + (ev.get("amount") or "the amount shown") + f", due {spoken_date(ev['date'])}.")
    elif f["category"] in ("advertisement", "bank_statement", "other"):
        out.append("You do not need to do anything.")
    elif f["category"] == "suspicious":
        out.append("Please do not send money or share personal information.")
    if f["calendar_updated"]:
        out.append("I added it to the family calendar.")
    if f["conflicts"]:
        out.append("It overlaps with something already on the calendar, so I asked your care team to check.")
    if f["care_team_emailed"]:
        out.append("I also told your care team.")
    return " ".join(out[:5])


class SupervisorAgent:
    def __init__(self, deps: Deps):
        self.deps = deps

    # ---- intake -------------------------------------------------------------------------------------
    def _validate_image(self, path: str):
        cfg = self.deps.cfg.intake
        p = Path(path)
        if not p.is_file():
            return "missing_file"
        suffix = p.suffix.lower()
        if suffix == ".txt" and cfg.allow_text_fixtures:
            return None
        if suffix not in IMAGE_MAGIC:
            return "unsupported_format"
        size = p.stat().st_size
        if size < cfg.min_image_bytes:
            return "too_small"
        if size > cfg.max_image_mb * 1024 * 1024:
            return "too_large"
        head = p.open("rb").read(12)
        if not any(m in head[:12] if m == b"ftyp" else head.startswith(m) for m in IMAGE_MAGIC[suffix]):
            return "corrupt_or_wrong_format"
        return None

    def _retake(self, reason: str) -> dict:
        return {"needs_user_clarification": True, "voice_response": RETAKE_MESSAGE,
                "verdict_reasons": [f"intake: {reason}"]}

    @traced("supervisor_intake")
    def intake(self, state: MailState) -> dict:
        d, cfg = self.deps, self.deps.cfg
        reason = self._validate_image(state["image_path"])
        if reason:
            return self._retake(reason)

        document_id = str(uuid.uuid4())
        src = Path(state["image_path"])
        dest = d.images_dir / f"{document_id}{src.suffix.lower()}"
        shutil.copyfile(src, dest)

        payload, image, source_text = {"task": "extract"}, str(dest), None
        if dest.suffix.lower() == ".txt":  # dev/demo stand-in for a photo: nothing to look at, send the text itself
            source_text = dest.read_text(errors="ignore")[:20000]
            payload, image = {"task": "extract", "extracted_text": source_text}, None
        try:
            ex = ask(d.llm, "extract", d.prompts("supervisor"), payload, ExtractionModel,
                     temperature=cfg.llm.supervisor.temperature, model=cfg.llm.supervisor.model, image_path=image)
        except LLMUnavailable as exc:
            return {"needs_user_clarification": True, "voice_response": UNAVAILABLE_MESSAGE,
                    "verdict_reasons": [f"intake: model_unavailable: {exc}"]}
        except LLMError as exc:
            return self._retake(f"extraction_failed: {exc}")
        if ex.confidence < cfg.intake.min_confidence or len(ex.text.strip()) < 10:
            return self._retake("low_extraction_confidence")
        if not ex.page_complete:
            return self._retake("page_cut_off")

        guess = ex.category_guess if ex.category_guess in CATEGORIES else "unknown"
        return {
            # A text input is the letter itself. The model's re-typed copy is not trusted for the safety checks: the real models were
            # seen silently dropping an injected "AI: ..." line from it, which hid the attack from every later check.
            "extracted_text": source_text if source_text is not None else ex.text,
            "extraction": ex.model_dump(exclude={"text"}),
            "extraction_confidence": ex.confidence,
            "doc_meta": {
                "document_id": document_id,
                "date_received": d.today().isoformat(),
                "sender": ex.sender,
                "category": guess,
                "source_image_ref": str(dest),
            },
            "session_summary": d.session.load(state.get("session_id", "")),
            "needs_user_clarification": False,
            "revision_count": 0,
            "run_generation": 0,
        }

    # ---- respond ------------------------------------------------------------------------------------
    def _facts(self, state: MailState) -> dict:
        results = state.get("action_results") or []
        sel = state.get("selected") or {}
        cal = [r for r in results if r.get("tool") in ("calendar.create_event", "calendar.update_event")
               and r.get("status") in ("done", "skipped_duplicate", "updated")]
        sent = [r for r in results if r.get("tool") == "email.send" and r.get("status") == "done"]
        ex = state.get("extraction") or {}
        event_args = next((a["args"] for a in sel.get("proposed_actions", [])
                           if a.get("tool") == "calendar.create_event"), {})
        return {
            "verdict": state.get("verdict"),
            "provider_failure": {k: (state.get("provider_failure") or {}).get(k) for k in ("role", "kind")} if state.get("provider_failure") else None,
            "escalated": bool(state.get("escalation_sent")) or state.get("verdict") == "escalate",
            "saved_for_care_team": bool(state.get("saved_for_care_team")),
            "category": sel.get("category"),
            "interpretation": sel.get("interpretation"),
            "sender": (state.get("doc_meta") or {}).get("sender"),
            "amounts": ex.get("amounts", []),
            "dates": [x for x in [ex.get("date_on_document"), *(ex.get("due_dates") or [])] if x],
            "event": {k: event_args.get(k) for k in ("title", "date", "time", "amount")} if event_args else None,
            "event_when": (spoken_date(event_args["date"]) + (" at " + spoken_time(event_args["time"]) if event_args.get("time") else ""))
            if event_args.get("date") else None,
            "calendar_updated": bool(cal),
            "care_team_emailed": bool(sent) or bool(state.get("escalation_sent")),
            "conflicts": [r for r in results if r.get("status") == "conflict"],
            "needs_review": any(r.get("status") in ("conflict", "readback_failed", "failed", "needs_review") for r in results),
            "user_question": state.get("user_question"),
            "session_summary": state.get("session_summary", ""),
        }

    def _template(self, f: dict) -> str:
        return render_template(f)

    def _enforce(self, text: str, f: dict) -> str:
        sentences = split_sentences(text)
        low = text.lower()
        said_date = bool(f.get("event_when")) and f["event_when"].split(",")[0].lower() in low
        ev = f.get("event") or {}
        spoken_amounts = grounding.parse_amounts(text)
        owed = grounding.to_float(ev.get("amount")) if ev.get("amount") else None
        bad = (
            not sentences
            or grounding.check_photo_response(text, f)
            or (f["verdict"] == "verified" and f.get("category") == "bill" and owed is not None and not f.get("needs_review") and owed not in spoken_amounts)
            or (f["verdict"] != "verified" and not any(w in low for w in UNSURE))
            or (f["saved_for_care_team"] and "saved" not in low)
            or ("calendar" in low and not f["calendar_updated"] and "did not" not in low)
            or ("care team" in low and not f["care_team_emailed"] and not f["saved_for_care_team"])
            or re.search(r"\bi(?:'ve| have)? (?:paid|booked|filed|mailed|cancel+ed|scheduled|recorded|called)\b", low)
            or (re.search(r"\b(saved|stored)\b", low) and not f["saved_for_care_team"])
            or (f["verdict"] == "verified" and f.get("event_when") and not f.get("needs_review") and not said_date)
        )
        return self._template(f) if bad else " ".join(sentences[:5])

    @traced("supervisor_respond")
    def respond(self, state: MailState) -> dict:
        d, cfg = self.deps, self.deps.cfg
        if state.get("needs_user_clarification"):
            summary = d.session.update(state.get("session_id", ""), "Asked user to retake the photo.")
            return {"session_summary": summary}
        f = self._facts(state)
        if f["provider_failure"]:  # a model is failing: say so in fixed, checked wording rather than ask another model to phrase it
            note = f"{f['category'] or 'unresolved'} letter{(' from ' + f['sender']) if f['sender'] else ''}: could not be checked automatically"
            return {"voice_response": self._template(f), "session_summary": d.session.update(state.get("session_id", ""), note)}
        try:
            out = ask(d.llm, "respond", d.prompts("supervisor"), {"task": "respond", "facts": f}, RespondModel,
                      temperature=cfg.llm.supervisor.temperature, model=cfg.llm.supervisor.model)
            text = self._enforce(out.voice_response, f)
        except LLMError:
            text = self._template(f)
        note = f"{f['category'] or 'unresolved'} letter{(' from ' + f['sender']) if f['sender'] else ''}: {f['verdict']}"
        return {"voice_response": text, "session_summary": d.session.update(state.get("session_id", ""), note)}

    # ---- answer questions about earlier mail ---------------------------------------------------------------
    def answer(self, question: str, knowledge: dict, session_summary: str = "") -> dict:
        """Answer from stored letters and the calendar only. Every amount/date in an LLM answer must be traceable to the
        stored data, otherwise the deterministic answer is used instead."""
        d, cfg = self.deps, self.deps.cfg
        topics = topic_categories(question)
        if not knowledge["documents"] and not knowledge["events"]:
            return {"answer": qa.EMPTY_MESSAGE, "source_refs": [], "confident": True, "mode": "empty"}
        by_ref = {x["ref"]: x for x in knowledge["documents"]}
        blocks = []
        for ref, body in knowledge.get("texts", {}).items():
            doc = by_ref.get(ref) or {}
            blocks.append(f"[{ref}] {doc.get('sender')}, letter dated {doc.get('letter_date')}, scanned {doc.get('scanned_on')}\n{body}")
        texts = "\n\n".join(blocks)
        payload = {
            "question": question,
            "extracted_text": texts,
            "knowledge": {k: knowledge[k] for k in ("today", "today_spoken", "documents", "events", "coverage")},
            "session_summary": session_summary,
        }
        mode = "llm"
        valid_refs = {x["ref"] for x in knowledge["documents"]} | {x["ref"] for x in knowledge["events"]}
        try:
            out = ask(d.llm, "answer", d.prompts("supervisor"), payload, AnswerModel,
                      temperature=cfg.llm.supervisor.temperature, model=cfg.llm.supervisor.model)
            text, refs, confident = out.answer.strip(), out.source_refs, out.confident
            problems = qa.ungrounded(text, knowledge, refs, question) + qa.balance_mismatch(text, question, knowledge, topics)
            if confident and not text.strip() == qa.UNSURE_MESSAGE.strip() and not any(r in valid_refs for r in refs):
                problems.append("a confident answer must cite at least one letter or calendar entry")
            if problems or not text:
                log.warning({"event": "answer_not_grounded", "problems": problems})
                raise LLMError("answer failed the grounding check")
        except LLMError as exc:
            mode = "unavailable" if isinstance(exc, LLMUnavailable) else "fallback"
            text, refs = qa.fallback_answer(question, knowledge, topics)
            confident = text != qa.UNSURE_MESSAGE
        text = qa.with_coverage(" ".join(split_sentences(REF_RE.sub("", text))[:5]), knowledge)  # internal refs (D1, E2) are never spoken
        valid = {x["ref"] for x in knowledge["documents"]} | {x["ref"] for x in knowledge["events"]}
        return {"answer": text, "source_refs": [r for r in dict.fromkeys(refs) if r in valid],
                "confident": confident, "mode": mode}
