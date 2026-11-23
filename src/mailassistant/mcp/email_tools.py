"""Sandbox email backends (swap for a real Email MCP server session in production)."""
from __future__ import annotations

import itertools
import time
from datetime import datetime, timezone

from ..memory.db import AppDB
from .client import MCPError


class InMemoryEmail:
    def __init__(self) -> None:
        self.outbox: list[dict] = []
        self._ids = itertools.count(1)
        self.fail_next = 0

    def list_all_messages(self) -> list[dict]:
        """Inspection hook for the care-team web app (not an MCP tool); newest first."""
        return [dict(m) for m in reversed(self.outbox)]

    def call_tool(self, name: str, args: dict) -> dict:
        if name != "send":
            raise MCPError(f"unknown email tool {name}")
        if self.fail_next > 0:
            self.fail_next -= 1
            raise MCPError("email timeout")
        key = (args.get("metadata") or {}).get("dedupe_key")
        if key:  # an idempotency key, as real mail APIs offer: asking twice for the same message sends it once
            earlier = next((m for m in self.outbox if (m.get("metadata") or {}).get("dedupe_key") == key), None)
            if earlier is not None:
                return {"message_id": earlier["id"], "deduplicated": True}
        now = time.time()
        msg = {"id": f"msg-{next(self._ids)}", "ts_epoch": now,
               "ts": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"), **args}
        self.outbox.append(msg)
        self._persist(msg)
        return {"message_id": msg["id"]}

    def _persist(self, msg: dict) -> None:
        pass


class PersistentEmail(InMemoryEmail):
    """Sandbox email that survives restarts (stored in the app DB)."""

    def __init__(self, db: AppDB) -> None:
        super().__init__()
        self.db = db
        self.outbox = db.load_emails()
        highest = max((int(m["id"].split("-")[-1]) for m in self.outbox if m["id"].split("-")[-1].isdigit()), default=0)
        self._ids = itertools.count(highest + 1)

    def _persist(self, msg: dict) -> None:
        self.db.save_email(msg)
