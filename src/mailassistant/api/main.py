"""FastAPI app: /mail (photo), /voice (photo + spoken question), /feedback (caregiver)."""
from __future__ import annotations

import asyncio
import base64
from contextlib import asynccontextmanager
import os
import secrets
import re
import tempfile
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import Cfg, api_key
from ..coordination import Busy
from ..deps import build_deps
from ..llm import LLMError
from ..observability import configure_logging, log
from ..service import MailService
from .ops import build_ops_router
from .web import STATIC, build_web_router

class RevalidatingStaticFiles(StaticFiles):
    """Always revalidate (ETag) so a restarted/upgraded server never serves stale UI code."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif", ".tif", ".tiff"}


class FeedbackIn(BaseModel):
    user_id: str
    document_id: str
    kind: Literal["confirm", "correct", "delete", "scam"]
    field: Optional[str] = None
    value: Optional[str] = None


class AskIn(BaseModel):
    user_id: str
    question: str = Field(min_length=1, max_length=500)
    session_id: Optional[str] = Field(default=None, max_length=64)


def create_app(service: Optional[MailService] = None, *, allow_text_uploads: Optional[bool] = None) -> FastAPI:
    configure_logging()
    if allow_text_uploads is None:  # dev/demo switch: accept .txt files as stand-in "photos"
        allow_text_uploads = os.environ.get("MAILASSISTANT_ALLOW_TEXT_UPLOADS", "").lower() in {"1", "true", "yes"}
    if service is None:
        from ..config import data_dir

        service = MailService(build_deps(Cfg.load(), persistent=True), str(data_dir() / "checkpoints.sqlite"))
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # A delete or scam retraction that was interrupted (calendar down, process stopped) continues after a restart.
        await run_in_threadpool(service.resume_pending_ops)
        await run_in_threadpool(service.deliver_pending)  # emails that were queued before a restart go out now
        interval = service.deps.cfg.delivery.worker_interval_s
        task = asyncio.create_task(_delivery_loop(interval)) if interval > 0 else None
        try:
            yield
        finally:
            if task:
                task.cancel()

    async def _delivery_loop(interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                await run_in_threadpool(service.deliver_pending)
            except Busy:
                continue  # a reset is running; the next round will do it
            except Exception as exc:  # the loop must outlive any single failure
                log.warning({"event": "delivery_loop_error", "error": type(exc).__name__})

    app = FastAPI(title="Physical Mail Assistant", lifespan=lifespan)

    @app.exception_handler(Busy)
    async def busy(_: Request, exc: Busy) -> JSONResponse:
        """The system is being reset: the request did not start and nothing changed."""
        return JSONResponse(status_code=503, headers={"Retry-After": "5"}, content={"detail": str(exc), "error": "maintenance"})

    @app.exception_handler(LLMError)
    async def provider_error(_: Request, exc: LLMError) -> JSONResponse:
        """A model provider failure that no workflow step absorbed: an explained 503, never an anonymous 500."""
        ref = uuid.uuid4().hex[:8]
        log.warning({"event": "provider_error", "diagnostic_id": ref, "error": type(exc).__name__})
        return JSONResponse(status_code=503, content={
            "detail": "The model service is not available right now. Nothing was changed; please try again in a few minutes.",
            "diagnostic_id": ref, "error": "model_unavailable"})

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        """A programming error stays a failure, but one an engineer can find: the reference is also in the server log."""
        ref = uuid.uuid4().hex[:8]
        log.error({"event": "unhandled_error", "diagnostic_id": ref, "error": type(exc).__name__}, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": f"Something went wrong inside the assistant (reference {ref}).",
                                                      "diagnostic_id": ref, "error": "internal_error"})
    max_bytes = service.deps.cfg.intake.max_image_mb * 1024 * 1024
    suffixes = ALLOWED_SUFFIXES | ({".txt"} if allow_text_uploads else set())

    def check_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        expected = api_key(service.deps.cfg)
        if expected and not secrets.compare_digest(x_api_key or "", expected):
            raise HTTPException(401, "invalid API key")

    def check_user(user_id: str) -> str:
        if not USER_ID_RE.match(user_id):
            raise HTTPException(422, "user_id must be 1-64 characters of letters, digits, '_' or '-'")
        return user_id

    async def save_upload(upload: UploadFile) -> str:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in suffixes:
            raise HTTPException(415, f"unsupported image type {suffix or '(none)'}")
        data = await upload.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, "image too large")
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return path

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/mail", dependencies=[Depends(check_key)])
    async def mail(user_id: str = Form(...), image: UploadFile = File(...), question: Optional[str] = Form(None),
                   session_id: Optional[str] = Form(None)) -> dict:
        check_user(user_id)
        path = await save_upload(image)
        try:
            return await run_in_threadpool(service.process_mail, user_id, path, question, session_id)
        finally:
            Path(path).unlink(missing_ok=True)

    @app.post("/voice", dependencies=[Depends(check_key)])
    async def voice(user_id: str = Form(...), image: UploadFile = File(...), audio: UploadFile = File(...),
                    session_id: Optional[str] = Form(None)) -> dict:
        check_user(user_id)
        question = await run_in_threadpool(service.deps.voice.transcribe, await audio.read(), audio.filename or "question.wav")
        path = await save_upload(image)
        try:
            result = await run_in_threadpool(service.process_mail, user_id, path, question or None, session_id)
        finally:
            Path(path).unlink(missing_ok=True)
        speech = await run_in_threadpool(service.deps.voice.speak, result["voice_response"])
        return {**result, "question": question, "audio_base64": base64.b64encode(speech).decode()}

    @app.post("/ask", dependencies=[Depends(check_key)])
    async def ask(body: AskIn) -> dict:
        """Questions about mail seen earlier: upcoming bills, balances, appointments, ..."""
        check_user(body.user_id)
        try:
            return await run_in_threadpool(service.ask, body.user_id, body.question, body.session_id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post("/feedback", dependencies=[Depends(check_key)])
    def feedback(body: FeedbackIn) -> dict:
        check_user(body.user_id)
        try:
            return service.feedback(body.user_id, body.document_id, body.kind, body.field, body.value)
        except KeyError:
            raise HTTPException(404, "unknown document") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    app.mount("/static", RevalidatingStaticFiles(directory=STATIC), name="static")
    app.include_router(build_web_router(service, check_key, check_user, allow_text_uploads))
    app.include_router(build_ops_router(service, check_key))
    return app
