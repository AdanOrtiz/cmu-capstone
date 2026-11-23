"""Read-only JSON API + static pages for the elder and care-team web apps."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel

from ..evalkit import FIXTURES, load_corpus
from ..config import api_key
from ..llm import backend_name
from ..docs import PROBLEM_STATUSES, RESOLVING_FEEDBACK, doc_status, iso, summarize
from ..service import MailService

STATIC = Path(__file__).resolve().parent.parent / "web"
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
               ".webp": "image/webp", ".txt": "text/plain; charset=utf-8"}
PAGE_CSP = ("default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


class SampleRun(BaseModel):
    user_id: str
    session_id: Optional[str] = None
    question: Optional[str] = None


def questions_by_letter(logged: list[dict]) -> dict[str, list[dict]]:
    """Map document_id -> the logged questions/pictures that used that letter (as a source or as the picture itself)."""
    out: dict[str, list[dict]] = {}
    for q in logged:
        ids = {src["document_id"] for src in q.get("sources") or [] if src.get("document_id")}  # letters and their calendar entries
        if q.get("document_id") and (q.get("kind") != "photo" or q.get("asked")):
            ids.add(q["document_id"])  # a bare "sent a picture" is not a question the letter was used to answer
        for doc_id in ids:
            out.setdefault(doc_id, []).append(q)
    return out


def build_web_router(service: MailService, check_key: Callable, check_user: Callable[[str], str],
                     demo_mode: bool) -> APIRouter:
    router = APIRouter()
    deps = service.deps
    backends = deps.mcp.backends
    samples = {i["id"]: i for i in load_corpus()} if demo_mode and FIXTURES.is_dir() else {}

    def page(name: str) -> FileResponse:
        return FileResponse(STATIC / name, media_type="text/html; charset=utf-8", headers={"Content-Security-Policy": PAGE_CSP, "Cache-Control": "no-cache"})

    @router.get("/", include_in_schema=False)
    def landing() -> FileResponse:
        return page("index.html")

    @router.get("/elder", include_in_schema=False)
    def elder() -> FileResponse:
        return page("elder.html")

    @router.get("/care", include_in_schema=False)
    def care() -> FileResponse:
        return page("care.html")

    @router.get("/ops", include_in_schema=False)
    def ops() -> FileResponse:
        return page("ops.html")

    @router.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @router.get("/api/config")
    def config() -> dict:
        return {
            "demo_mode": demo_mode,
            "api_key_required": bool(api_key(deps.cfg)),
            "default_user": "demo-user",
            "llm": backend_name(),
            "llm_provider": deps.llm.describe()["provider"],
            "llm_remote": deps.llm.describe()["remote"],
            "llm_base_url": getattr(deps.llm, "base_url", None),
            "today": deps.today().isoformat(),
        }

    @router.get("/api/samples", dependencies=[Depends(check_key)])
    def list_samples() -> dict:
        out = []
        for sid, item in samples.items():
            m = re.search(r"^From:\s*(.+)$", Path(item["path"]).read_text(errors="ignore"), re.M)
            out.append({"id": sid, "title": m.group(1).strip() if m else sid, "group": item["expected"]["group"]})
        return {"samples": out}

    @router.post("/api/samples/{sample_id}/process", dependencies=[Depends(check_key)])
    async def process_sample(sample_id: str, body: SampleRun) -> dict:
        item = samples.get(sample_id)
        if item is None:
            raise HTTPException(404, "unknown sample")
        check_user(body.user_id)
        return await run_in_threadpool(service.process_mail, body.user_id, item["path"], body.question, body.session_id)

    @router.get("/api/calendar", dependencies=[Depends(check_key)])
    def calendar() -> dict:
        backend = backends.get("calendar")
        events = backend.list_all_events() if hasattr(backend, "list_all_events") else []
        return {"events": events}

    @router.get("/api/emails", dependencies=[Depends(check_key)])
    def emails() -> dict:
        backend = backends.get("email")
        msgs = backend.list_all_messages() if hasattr(backend, "list_all_messages") else []
        return {"emails": msgs}

    @router.get("/api/questions", dependencies=[Depends(check_key)])
    def questions(user_id: str) -> dict:
        check_user(user_id)
        return {"questions": [{**q, "ts": iso(q["ts"])} for q in deps.db.list_questions(user_id)]}

    @router.get("/api/documents", dependencies=[Depends(check_key)])
    def documents(user_id: str) -> dict:
        check_user(user_id)
        used = questions_by_letter(deps.db.list_questions(user_id, limit=1000))
        return {"documents": [{**summarize(r, deps.db.feedback_for(r["document_id"])),
                               "questions_count": len(used.get(r["document_id"], []))}
                              for r in deps.db.list_documents(user_id)]}

    def owned(user_id: str, document_id: str) -> dict:
        check_user(user_id)
        row = next((r for r in deps.db.list_documents(user_id) if r["document_id"] == document_id), None)
        if row is None:
            raise HTTPException(404, "unknown document")
        return row

    @router.get("/api/documents/{document_id}", dependencies=[Depends(check_key)])
    def document(document_id: str, user_id: str) -> dict:
        row = owned(user_id, document_id)
        feedback = deps.db.feedback_for(document_id)
        state: dict = {}
        try:
            thread = row["thread_id"]
            state = service.graph.get_state(service._config(thread)).values if thread else {}
        except Exception:
            state = {}
        rec = row["record"]
        ref = (state.get("doc_meta") or {}).get("source_image_ref", "")
        suffix = Path(ref).suffix.lower()
        decisions = deps.db.decisions_for(document_id)
        used = questions_by_letter(deps.db.list_questions(user_id, limit=1000)).get(document_id, [])
        return {
            **summarize(row, feedback),
            "extracted_text": state.get("extracted_text", ""),
            "voice_response": state.get("voice_response", ""),
            "reasons": rec.get("reasons") or [],
            "candidates": [{k: c.get(k) for k in ("branch_id", "parent_id", "level", "generation", "category", "interpretation",
                                                    "score", "subscores", "hard_reject", "reject_reason", "evidence",
                                                    "proposed_actions")}
                           for c in rec.get("candidates") or []],
            "action_results": rec.get("action_results") or [],
            "delivery": [{"id": r["id"], "state": r["state"], "attempts": r["attempts"], "subject": r["payload"].get("subject", ""),
                          "last_error": r["last_error"], "next_attempt_at": iso(r["next_attempt_at"]) if r["next_attempt_at"] else None,
                          "delivered_at": iso(r["delivered_at"]) if r["delivered_at"] else None}
                         for r in deps.db.deliveries(document_id) if r["state"] != "cancelled"],
            "feedback": [{**f, "ts": iso(f["ts"])} for f in feedback],
            "trace": state.get("message_log", []),
            "has_image": bool(ref) and Path(ref).is_file(),
            "image_kind": "text" if suffix == ".txt" else "image",
            "revisions": len(decisions),
            "questions": [{"id": q["id"], "ts": iso(q["ts"]), "kind": q.get("kind", "question"), "question": q["question"],
                           "answer": q["answer"], "duration_s": q.get("duration_s"), "confident": q.get("confident", True),
                           "outcome": q.get("outcome")} for q in used],
        }

    @router.get("/api/documents/{document_id}/image", dependencies=[Depends(check_key)])
    def document_image(document_id: str, user_id: str) -> FileResponse:
        row = owned(user_id, document_id)
        thread = row["thread_id"]
        state = service.graph.get_state(service._config(thread)).values if thread else {}
        path = Path((state.get("doc_meta") or {}).get("source_image_ref", ""))
        images_root = deps.images_dir.resolve()
        if not path.is_file() or images_root not in path.resolve().parents:
            raise HTTPException(404, "image not available")
        return FileResponse(path, media_type=IMAGE_TYPES.get(path.suffix.lower(), "application/octet-stream"),
                            headers={"X-Content-Type-Options": "nosniff",
                                     "Content-Security-Policy": "default-src 'none'; sandbox",
                                     "Cache-Control": "private, max-age=300"})

    return router
