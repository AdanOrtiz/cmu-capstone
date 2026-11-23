"""Optional read-only "case history" tool server backed by the decision-record audit log."""
from __future__ import annotations

from ..memory.db import AppDB
from .client import MCPError


class CaseHistoryBackend:
    def __init__(self, db: AppDB):
        self.db = db

    def call_tool(self, name: str, args: dict) -> dict:
        rec = self.db.latest_decision(args.get("document_id", ""))
        if rec is None:
            raise MCPError("unknown case")
        record = rec["record"]
        if name == "get_case":
            return {"document_id": rec["document_id"], "verdict": record.get("verdict"),
                    "mode": record.get("mode"), "reasons": record.get("reasons"),
                    "action_results": record.get("action_results")}
        if name == "get_branch_summary":
            return {"branches": [{k: c.get(k) for k in ("branch_id", "parent_id", "category", "score", "reject_reason")}
                                 for c in record.get("candidates") or []]}
        raise MCPError(f"unknown case_history tool {name}")
