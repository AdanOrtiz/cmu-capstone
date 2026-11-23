"""Short-term memory: rolling session summary, compacted by an LLM once a session exceeds N turns."""
from __future__ import annotations

import threading
from collections import defaultdict
from typing import Optional

from ..llm import LLM, LLMError, ask
from ..schemas import SummaryModel
from .db import AppDB


class SessionMemory:
    def __init__(self, db: AppDB, llm: LLM, system_prompt: str, summarize_after: int, model: str = "fast-model"):
        self.db, self.llm, self.system = db, llm, system_prompt
        self.summarize_after, self.model = summarize_after, model
        self._locks: defaultdict = defaultdict(threading.Lock)  # turns of one session are recorded one at a time
        self._guard = threading.Lock()

    def load(self, session_id: str) -> str:
        return self.db.get_session(session_id)[0]

    def update(self, session_id: str, entry: str) -> str:
        with self._guard:
            lock = self._locks[session_id]
        with lock:
            return self._update(session_id, entry)

    def _update(self, session_id: str, entry: str) -> str:
        summary, turns = self.db.get_session(session_id)
        turns += 1
        summary = (summary + "\n" + entry).strip()
        if turns > self.summarize_after:
            try:
                out = ask(self.llm, "summarize", self.system, {"summary": summary, "max_sentences": 4},
                          SummaryModel, temperature=0.2, model=self.model)
                summary, turns = out.summary, 1
            except LLMError:
                summary = summary[-1500:]  # keep the newest context if compaction fails
        self.db.save_session(session_id, summary, turns)
        return summary
