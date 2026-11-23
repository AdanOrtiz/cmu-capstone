"""Long-term user profile (known institutions, providers, caregivers, blocklist). App DB only."""
from __future__ import annotations

import threading
from collections import defaultdict
from typing import Optional

from .db import AppDB

_CATEGORY_BUCKET = {"bank_statement": "banks", "medical_appointment": "providers", "medical_notice": "providers"}


class ProfileStore:
    def __init__(self, db: AppDB):
        self.db = db
        self._locks: defaultdict = defaultdict(threading.RLock)  # one writer per user: read-modify-write must not lose an update
        self._guard = threading.Lock()

    def _lock(self, user_id: str) -> threading.RLock:
        with self._guard:
            return self._locks[user_id]

    def load(self, user_id: str) -> dict:
        return self.db.get_profile(user_id)

    def set_caregivers(self, user_id: str, caregivers: list[dict]) -> None:
        with self._lock(user_id):
            p = self.load(user_id)
            p["caregivers"] = caregivers
            self.db.save_profile(user_id, p)

    def record_verified(self, user_id: str, sender: Optional[str], category: Optional[str],
                        appointment: Optional[dict] = None) -> None:
        """Only called after a `verified` verdict or explicit caregiver confirmation."""
        with self._lock(user_id):
            p = self.load(user_id)
            if sender:
                if sender not in p["known_senders"]:
                    p["known_senders"].append(sender)
                bucket = _CATEGORY_BUCKET.get(category or "")
                if bucket and sender not in p[bucket]:
                    p[bucket].append(sender)
            if appointment:
                p["appointments"].append(appointment)
            self.db.save_profile(user_id, p)

    def add_to_blocklist(self, user_id: str, sender: str) -> None:
        with self._lock(user_id):
            p = self.load(user_id)
            if sender and sender not in p["blocklist"]:
                p["blocklist"].append(sender)
            p["known_senders"] = [s for s in p["known_senders"] if s != sender]
            self.db.save_profile(user_id, p)
