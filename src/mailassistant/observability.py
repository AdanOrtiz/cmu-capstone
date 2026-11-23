"""Per-node tracing into `message_log`, structured JSON logs, PII redaction."""
from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone

from . import telemetry

log = logging.getLogger("mailassistant")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_LONG_DIGITS = re.compile(r"\b\d[\d\- ]{5,}\d\b")


def redact(text: str) -> str:
    """Mask emails and account/SSN-like digit runs before anything is logged."""
    return _LONG_DIGITS.sub("[num]", _EMAIL.sub("[email]", text or ""))


def hash_user(user_id: str) -> str:
    return hashlib.sha256(user_id.encode()).hexdigest()[:12]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = record.msg if isinstance(record.msg, dict) else {"message": record.getMessage()}
        return json.dumps({"level": record.levelname, **payload}, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
    log.setLevel(level)


def _summary(update: dict) -> str:
    bits = [f"keys={sorted(k for k in update if k != 'message_log')}"]
    for k in ("mode", "verdict", "revision_count"):
        if k in update:
            bits.append(f"{k}={update[k]}")
    return redact("; ".join(bits))


def traced(node: str):
    """Decorator for agent node methods (self.deps.llm.usage supplies token counts)."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, state):
            usage = self.deps.llm.usage
            tokens_before, t0 = usage.total, time.perf_counter()
            with telemetry.node_scope(node):  # model calls inside are attributed to this agent
                update = fn(self, state)
            entry = {
                "node": node,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "summary": _summary(update),
                "tokens": usage.total - tokens_before,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
            log.info({"event": "node", "user": hash_user(state.get("user_id", "")),
                      "document_id": (state.get("doc_meta") or update.get("doc_meta") or {}).get("document_id"), **entry})
            return {**update, "message_log": [entry]}

        return wrapper

    return deco
