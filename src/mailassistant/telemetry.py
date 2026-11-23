"""Engineering telemetry: every model call, agent (node) timing and run is recorded for the /ops view.

Trace context travels in contextvars (copied into worker threads), so the instrumentation points need no extra
parameters: `service` opens a run, `traced` opens a node scope, and `llm.ask` records each model call.
Prompts/replies are stored only when `ops.capture_payloads` is on (they contain letter text); errors always are.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


_ctx: contextvars.ContextVar[Optional["Run"]] = contextvars.ContextVar("ma_run", default=None)
_node: contextvars.ContextVar[Optional["NodeScope"]] = contextvars.ContextVar("ma_node", default=None)
PREVIEW_CHARS = 1500


@dataclass
class NodeScope:
    name: str
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class Run:
    run_id: str
    kind: str  # "letter" | "question"
    tel: "Telemetry"
    user_id: str = ""
    document_id: Optional[str] = None


class Telemetry:
    def __init__(self, db, capture_payloads: bool = False, retention_days: float = 14, clock: Callable[[], float] = time.time):
        self.db, self.capture, self.retention_s, self.now = db, capture_payloads, retention_days * 86400, clock
        self._writes = 0
        self._active, self._active_lock = 0, threading.Lock()

    @property
    def active_runs(self) -> int:
        """Letters and questions being processed right now (a data reset refuses to run while this is above zero)."""
        return self._active

    # ---- scopes ---------------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def run(self, kind: str, run_id: str, user_id: str = "", summary: str = ""):
        """Open a run. The caller fills `result` (outcome, mode, ...) inside the block; failures are recorded too."""
        r = Run(run_id, kind, self, user_id)
        info: dict = {"outcome": None, "mode": None, "duration_s": None, "document_id": None, "summary": summary}
        token, started, ts = _ctx.set(r), time.perf_counter(), self.now()
        error = None
        with self._active_lock:
            self._active += 1
        try:
            yield info
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"[:300]
            raise
        finally:
            with self._active_lock:
                self._active -= 1
            _ctx.reset(token)
            duration = info["duration_s"] if info["duration_s"] is not None else round(time.perf_counter() - started, 1)
            self._safe(lambda: self.db.upsert_run({
                "run_id": run_id, "ts": ts, "kind": kind, "user_id": user_id, "summary": (info["summary"] or "")[:160],
                "duration_s": duration, "outcome": info["outcome"] if not error else "error", "mode": info["mode"],
                "ok": 0 if error else 1, "error": error, "document_id": info["document_id"]}))
            self._safe(lambda: self.db.link_run_document(run_id, info["document_id"]))
            self._maybe_prune()

    # ---- recording ------------------------------------------------------------------------------------------------
    def record_call(self, **row) -> None:
        run, node = _ctx.get(), _node.get()
        if node is not None:
            node.calls += 1
            node.prompt_tokens += row.get("prompt_tokens") or 0
            node.completion_tokens += row.get("completion_tokens") or 0
        row.update(ts=self.now(), run_id=run.run_id if run else None, run_kind=run.kind if run else None,
                   node=node.name if node else None, document_id=run.document_id if run else None)
        self._safe(lambda: self.db.insert_llm_call(row))

    def record_node(self, scope: NodeScope, duration_ms: float, ok: bool, error: Optional[str]) -> None:
        run = _ctx.get()
        self._safe(lambda: self.db.insert_node_timing({
            "ts": self.now(), "run_id": run.run_id if run else None, "run_kind": run.kind if run else None,
            "node": scope.name, "duration_ms": round(duration_ms, 1), "llm_calls": scope.calls,
            "prompt_tokens": scope.prompt_tokens, "completion_tokens": scope.completion_tokens,
            "ok": 1 if ok else 0, "error": error}))

    def _safe(self, fn) -> None:
        try:  # telemetry must never break a request
            fn()
        except Exception:  # pragma: no cover
            pass

    def _maybe_prune(self) -> None:
        self._writes += 1
        if self._writes % 200 == 0:
            self._safe(lambda: self.db.prune_telemetry(self.now() - self.retention_s))

    def preview(self, value) -> Optional[str]:
        if not self.capture or value is None:
            return None
        from .observability import redact  # lazy: observability imports this module

        text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        return redact(text)[:PREVIEW_CHARS]


def current_run() -> Optional[Run]:
    return _ctx.get()


@contextlib.contextmanager
def node_scope(name: str):
    """Attribute model calls inside the block to `name` and record the node's timing when it ends."""
    run = _ctx.get()
    scope = NodeScope(name)
    token, started = _node.set(scope), time.perf_counter()
    ok, error = True, None
    try:
        yield scope
    except Exception as exc:
        ok, error = False, f"{type(exc).__name__}: {exc}"[:300]
        raise
    finally:
        _node.reset(token)
        if run is not None:
            run.tel.record_node(scope, (time.perf_counter() - started) * 1000, ok, error)
