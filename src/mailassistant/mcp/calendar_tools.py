"""In-memory sandbox calendar backend (swap for a real Calendar MCP server session in production)."""
from __future__ import annotations

import itertools
from typing import Optional

from ..memory.db import AppDB

from .client import MCPError


class InMemoryCalendar:
    def __init__(self) -> None:
        self.events: dict[str, dict] = {}
        self._ids = itertools.count(1)
        self.fail_next = 0                       # raise MCPError on the next N calls
        self.corrupt_next_create: Optional[dict] = None  # simulate a bad write (field overrides)
        self.corrupt_all_creates: Optional[dict] = None

    def list_all_events(self) -> list[dict]:
        """Inspection hook for the care-team web app (not an MCP tool)."""
        return sorted((dict(e) for e in self.events.values()), key=lambda e: (e["date"], e.get("time") or ""))

    def call_tool(self, name: str, args: dict) -> dict:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise MCPError("calendar timeout")
        return getattr(self, f"_{name}")(args)

    def _list_events(self, a: dict) -> dict:
        start, end = a.get("start", "0000-01-01"), a.get("end", "9999-12-31")
        return {"events": [dict(e) for e in self.events.values() if start <= e["date"] <= end]}

    def _find_free_slots(self, a: dict) -> dict:
        taken = {e.get("time") for e in self.events.values() if e["date"] == a.get("date")}
        return {"slots": [f"{h:02d}:00" for h in range(9, 17) if f"{h:02d}:00" not in taken]}

    def _create_event(self, a: dict) -> dict:
        event_id = f"evt-{next(self._ids)}"
        event = {"id": event_id, **a}
        if self.corrupt_all_creates:
            event.update(self.corrupt_all_creates)
        if self.corrupt_next_create:
            event.update(self.corrupt_next_create)
            self.corrupt_next_create = None
        self.events[event_id] = event
        return {"event_id": event_id}

    def _update_event(self, a: dict) -> dict:
        a = dict(a)
        event = self.events.get(a.pop("event_id", None))
        if event is None:
            raise MCPError("event not found")
        event.update(a)
        return {"event_id": event["id"]}

    def _delete_event(self, a: dict) -> dict:
        self.events.pop(a.get("event_id"), None)
        return {"deleted": True}


class PersistentCalendar(InMemoryCalendar):
    """Sandbox calendar that survives restarts (stored in the app DB)."""

    def __init__(self, db: AppDB) -> None:
        super().__init__()
        self.db = db
        self.events = db.load_calendar()
        highest = max((int(k.split("-")[-1]) for k in self.events if k.split("-")[-1].isdigit()), default=0)
        self._ids = itertools.count(highest + 1)

    def call_tool(self, name: str, args: dict) -> dict:
        out = super().call_tool(name, args)
        if name in {"create_event", "update_event", "delete_event"}:
            self.db.save_calendar(self.events)
        return out
