"""MCP client wrapper. The allow-list is enforced here, keyed by agent name, never by prompt instruction."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol


class ToolNotAllowed(Exception):
    pass


class MCPError(Exception):
    """Tool failure or timeout (retryable by the caller)."""


@dataclass(frozen=True)
class ToolSpec:
    callers: frozenset
    mode: str  # "read" | "write"


ALLOW_LIST: dict[str, ToolSpec] = {
    "calendar.list_events": ToolSpec(frozenset({"interpreter", "action", "retrieval"}), "read"),
    "calendar.find_free_slots": ToolSpec(frozenset({"interpreter", "action", "retrieval"}), "read"),
    "calendar.create_event": ToolSpec(frozenset({"action"}), "write"),
    "calendar.update_event": ToolSpec(frozenset({"action"}), "write"),
    "calendar.delete_event": ToolSpec(frozenset({"action"}), "write"),
    "email.send": ToolSpec(frozenset({"action"}), "write"),  # recipients restricted to the care team
    "case_history.get_case": ToolSpec(frozenset({"critic", "action"}), "read"),
    "case_history.get_branch_summary": ToolSpec(frozenset({"critic", "action"}), "read"),
}


class MCPBackend(Protocol):
    def call_tool(self, name: str, args: dict) -> dict: ...


class MCPClient:
    """Routes `namespace.tool` calls to a backend (a real MCP session or an in-memory sandbox)."""

    def __init__(self, backends: dict[str, MCPBackend]):
        self.backends = backends
        self.calls: list[dict] = []  # audit trail of every permitted call

    def call(self, agent: str, tool: str, args: Optional[dict] = None, *, care_team: Optional[list[str]] = None) -> dict:
        args = dict(args or {})
        spec = ALLOW_LIST.get(tool)
        if spec is None or agent not in spec.callers:
            raise ToolNotAllowed(f"{agent!r} may not call {tool!r}")
        if tool == "email.send":
            to = args.get("to") or []
            to = [to] if isinstance(to, str) else list(to)
            allowed = {a.lower() for a in (care_team or [])}
            if not to or any(a.lower() not in allowed for a in to):
                raise ToolNotAllowed("email.send recipients must be configured care-team addresses")
            args["to"] = to
        namespace, _, name = tool.partition(".")
        backend = self.backends.get(namespace)
        if backend is None:
            raise MCPError(f"no MCP backend registered for {namespace!r}")
        self.calls.append({"agent": agent, "tool": tool, "mode": spec.mode, "args": args})
        return backend.call_tool(name, args)

    def write_calls(self, tool_prefix: str = "") -> list[dict]:
        return [c for c in self.calls if c["mode"] == "write" and c["tool"].startswith(tool_prefix)]
