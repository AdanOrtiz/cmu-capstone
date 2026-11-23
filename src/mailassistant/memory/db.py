"""App store (SQLite): profiles, decision records/audit log, idempotency keys, feedback, retry queue, sessions."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS user_profile (user_id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, summary TEXT NOT NULL DEFAULT '', turns INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL, user_id TEXT NOT NULL, thread_id TEXT,
  ts REAL NOT NULL, record TEXT NOT NULL, deleted INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS actions (
  document_id TEXT NOT NULL, action_hash TEXT NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL,
  result TEXT NOT NULL, ts REAL NOT NULL, PRIMARY KEY (document_id, action_hash));
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT, kind TEXT, payload TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS calendar_events (id TEXT PRIMARY KEY, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (id TEXT PRIMARY KEY, ts REAL NOT NULL, data TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS questions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, session_id TEXT, ts REAL NOT NULL,
  question TEXT NOT NULL, answer TEXT NOT NULL, meta TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, run_id TEXT, run_kind TEXT, document_id TEXT, node TEXT,
  role TEXT NOT NULL, model_alias TEXT, model TEXT, attempt INTEGER NOT NULL DEFAULT 1, duration_ms REAL NOT NULL,
  prompt_tokens INTEGER, completion_tokens INTEGER, reasoning_tokens INTEGER, finish_reason TEXT,
  ok INTEGER NOT NULL, error TEXT, schema_mode TEXT, image INTEGER NOT NULL DEFAULT 0, prompt_chars INTEGER,
  request_preview TEXT, response_preview TEXT);
CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_calls(run_id);
CREATE TABLE IF NOT EXISTS node_timings (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, run_id TEXT, run_kind TEXT, node TEXT NOT NULL,
  duration_ms REAL NOT NULL, llm_calls INTEGER NOT NULL DEFAULT 0, prompt_tokens INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0, ok INTEGER NOT NULL DEFAULT 1, error TEXT);
CREATE INDEX IF NOT EXISTS idx_node_timings_ts ON node_timings(ts);
CREATE INDEX IF NOT EXISTS idx_node_timings_run ON node_timings(run_id);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, ts REAL NOT NULL, kind TEXT NOT NULL, user_id TEXT, summary TEXT, duration_s REAL,
  outcome TEXT, mode TEXT, ok INTEGER NOT NULL DEFAULT 1, error TEXT, document_id TEXT);
CREATE INDEX IF NOT EXISTS idx_runs_ts ON runs(ts);
-- Care-team email deliveries that could not be completed inline. A row moves pending -> in_progress -> delivered, goes back to
-- pending (with next_attempt_at) after a failed attempt, and ends in failed once the attempts are used up, where it stays
-- visible until an operator retries it. Deleting its letter cancels it (an attempt in flight keeps its row, as `cancelled`, so
-- its worker can see the outcome). `claim_token` identifies the attempt that holds the row. `dedupe_key` is also sent to the email backend, so an attempt whose outcome is
-- uncertain (the process died after sending) cannot produce a second message.
CREATE TABLE IF NOT EXISTS retry_queue (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, payload TEXT, done INTEGER DEFAULT 0,
  state TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0, next_attempt_at REAL, last_error TEXT,
  dedupe_key TEXT, document_id TEXT, claimed_at REAL, delivered_at REAL, message_id TEXT, claim_token TEXT);
-- A delete or scam-retraction of one document, tracked until every external cleanup step is confirmed. `steps` maps
-- each step (calendar, vectors, image, retries, checkpoint) to pending|done|failed, so a partial failure stays visible
-- and a retry (also after a restart) continues from where it stopped.
CREATE TABLE IF NOT EXISTS lifecycle_ops (
  document_id TEXT NOT NULL, kind TEXT NOT NULL, user_id TEXT NOT NULL, thread_id TEXT, image_path TEXT,
  status TEXT NOT NULL, steps TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
  requested_at REAL NOT NULL, updated_at REAL NOT NULL, PRIMARY KEY (document_id, kind));
-- One row per logical action of a document (its calendar entry, its care-team email), holding what the assistant currently
-- wants (desired_hash/desired) and the external resource it owns. `status` is pending (claimed, write in flight), done,
-- failed or conflict; a success is only ever recorded after the write was read back.
CREATE TABLE IF NOT EXISTS action_ledger (
  document_id TEXT NOT NULL, slot TEXT NOT NULL, tool TEXT NOT NULL, desired_hash TEXT NOT NULL, desired TEXT NOT NULL,
  resource_id TEXT, status TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1, claim_token TEXT, claimed_at REAL,
  updated_at REAL NOT NULL, detail TEXT, PRIMARY KEY (document_id, slot));
"""

DEFAULT_PROFILE = {
    "known_senders": [], "banks": [], "providers": [], "caregivers": [], "appointments": [], "blocklist": [],
}


class AppDB:
    def __init__(self, path: str | Path = ":memory:"):
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._add_missing_columns("retry_queue", {
                "state": "TEXT NOT NULL DEFAULT 'pending'", "attempts": "INTEGER NOT NULL DEFAULT 0", "next_attempt_at": "REAL",
                "last_error": "TEXT", "dedupe_key": "TEXT", "document_id": "TEXT", "claimed_at": "REAL", "delivered_at": "REAL", "message_id": "TEXT", "claim_token": "TEXT"})
            self._backfill_ledger()

    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur

    def _all(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    # profile
    def get_profile(self, user_id: str) -> dict:
        rows = self._all("SELECT data FROM user_profile WHERE user_id=?", (user_id,))
        profile = json.loads(rows[0]["data"]) if rows else {}
        return {**json.loads(json.dumps(DEFAULT_PROFILE)), **profile}

    def save_profile(self, user_id: str, profile: dict) -> None:
        self._exec("INSERT OR REPLACE INTO user_profile VALUES (?, ?)", (user_id, json.dumps(profile)))

    # sessions (short-term memory)
    def get_session(self, session_id: str) -> tuple[str, int]:
        rows = self._all("SELECT summary, turns FROM sessions WHERE session_id=?", (session_id,))
        return (rows[0]["summary"], rows[0]["turns"]) if rows else ("", 0)

    def save_session(self, session_id: str, summary: str, turns: int) -> None:
        self._exec("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?)", (session_id, summary, turns))

    # idempotent actions
    def _add_missing_columns(self, table: str, columns: dict) -> None:
        """Bring a database created by an earlier version up to the current columns (only ever adds)."""
        have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
        for name, ddl in columns.items():
            if name not in have:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
        self._conn.commit()

    # ---- action ledger: the current desired state of each logical action, claimed atomically -------------------------
    CLAIM_LEASE_S = 120.0  # a claim older than this is a crashed writer: its write is reconciled, not trusted

    def _backfill_ledger(self) -> None:
        """Databases written before the ledger existed: derive each document's current actions from the old `actions` rows
        (newest row per calendar event, one per distinct email) so their external resource ids are not lost."""
        if self._conn.execute("SELECT 1 FROM action_ledger LIMIT 1").fetchone():
            return
        rows = self._conn.execute("SELECT * FROM actions ORDER BY ts").fetchall()
        latest: dict = {}
        for r in rows:
            result = json.loads(r["result"])
            key = (r["document_id"], r["tool"], result.get("event_id") or r["action_hash"])
            latest[key] = (r, result)
        counters: dict = {}
        for (doc, tool, _), (r, result) in latest.items():
            n = counters.get((doc, tool), 0)
            counters[(doc, tool)] = n + 1
            self._conn.execute(
                "INSERT OR IGNORE INTO action_ledger VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc, f"{tool}#{n}", tool, r["action_hash"], r["args"], result.get("event_id"), "done", 1, None, None, r["ts"],
                 "migrated from the earlier action records"))
        self._conn.commit()

    def claim_action(self, document_id: str, slot: str, tool: str, args: dict, desired_hash: str, token: str,
                     wait_s: float = 5.0) -> dict:
        """Take the right to write one logical action. Exactly one caller wins while a claim is live; the others wait up to
        `wait_s` for it to finish (then see its result and skip) or get `state="busy"`.

        Returns {"state": "claimed", "previous": <ledger row or None>}; `previous` is what an earlier attempt left behind,
        including a pending row from a writer that crashed, which the caller must reconcile against the real resource."""
        deadline = time.monotonic() + wait_s
        while True:
            now = time.time()
            with self._lock:
                row = self._conn.execute("SELECT * FROM action_ledger WHERE document_id=? AND slot=?", (document_id, slot)).fetchone()
                live = row is not None and row["status"] == "pending" and row["claim_token"] != token and now - (row["claimed_at"] or 0) < self.CLAIM_LEASE_S
                if not live:
                    prev = dict(row) if row else None
                    if row is None:
                        self._conn.execute("INSERT INTO action_ledger VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                           (document_id, slot, tool, desired_hash, json.dumps(args, default=str), None, "pending", 1, token, now, now, None))
                    else:
                        self._conn.execute(
                            "UPDATE action_ledger SET status='pending', claim_token=?, claimed_at=?, desired_hash=?, desired=?, "
                            "version=version+1, updated_at=?, detail=NULL WHERE document_id=? AND slot=?",
                            (token, now, desired_hash, json.dumps(args, default=str), now, document_id, slot))
                    self._conn.commit()
                    return {"state": "claimed", "previous": prev}
            if time.monotonic() >= deadline:
                return {"state": "busy", "previous": dict(row)}
            time.sleep(0.02)

    def finish_action(self, document_id: str, slot: str, token: str, status: str, resource_id: Optional[str] = None,
                      detail: Optional[str] = None) -> bool:
        """Release a claim with its outcome. Only the holder of the claim can; a success needs a read-back done by the caller."""
        cur = self._exec(
            "UPDATE action_ledger SET status=?, resource_id=COALESCE(?, resource_id), claim_token=NULL, updated_at=?, detail=? "
            "WHERE document_id=? AND slot=? AND claim_token=?", (status, resource_id, time.time(), detail, document_id, slot, token))
        return cur.rowcount == 1

    def set_ledger_status(self, document_id: str, slot: str, status: str, detail: Optional[str] = None) -> None:
        self._exec("UPDATE action_ledger SET status=?, detail=?, updated_at=? WHERE document_id=? AND slot=?", (status, detail, time.time(), document_id, slot))

    def ledger_for(self, document_id: str, tool: Optional[str] = None) -> list[dict]:
        sql, args = "SELECT * FROM action_ledger WHERE document_id=?", [document_id]
        if tool:
            sql += " AND tool=?"
            args.append(tool)
        return [{**dict(r), "desired": json.loads(r["desired"])} for r in self._all(sql + " ORDER BY slot", tuple(args))]

    # ---- delete / scam retraction: tombstones that survive until every cleanup step is confirmed ----------------------
    @staticmethod
    def _op(row: sqlite3.Row) -> dict:
        return {**dict(row), "steps": json.loads(row["steps"])}

    def get_op(self, document_id: str, kind: str) -> Optional[dict]:
        rows = self._all("SELECT * FROM lifecycle_ops WHERE document_id=? AND kind=?", (document_id, kind))
        return self._op(rows[0]) if rows else None

    def start_op(self, document_id: str, kind: str, user_id: str, thread_id: Optional[str], image_path: Optional[str],
                 steps: list[str]) -> dict:
        """Open (or reopen) an operation. Steps that already finished stay finished; new ones start pending."""
        now, existing = time.time(), self.get_op(document_id, kind)
        merged = {s: (existing["steps"].get(s) if existing and existing["steps"].get(s) == "done" else "pending") for s in steps}
        if existing is None:
            self._exec("INSERT INTO lifecycle_ops VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (document_id, kind, user_id, thread_id, image_path, "pending", json.dumps(merged), 0, None, now, now))
        else:
            self._exec("UPDATE lifecycle_ops SET status='pending', steps=?, updated_at=? WHERE document_id=? AND kind=?",
                       (json.dumps(merged), now, document_id, kind))
        return self.get_op(document_id, kind)

    def update_op(self, document_id: str, kind: str, steps: dict, last_error: Optional[str]) -> dict:
        status = "complete" if all(v == "done" for v in steps.values()) else "pending"
        self._exec("UPDATE lifecycle_ops SET steps=?, status=?, attempts=attempts+1, last_error=?, updated_at=? WHERE document_id=? AND kind=?",
                   (json.dumps(steps), status, last_error, time.time(), document_id, kind))
        return self.get_op(document_id, kind)

    def mark_retracted(self, document_id: str, resource_ids: list[str]) -> None:
        """Ledger rows whose event is confirmed gone (and rows that never owned one) are retracted; others keep their id."""
        marks = ",".join("?" for _ in resource_ids)
        cond = f"resource_id IS NULL OR resource_id IN ({marks})" if resource_ids else "resource_id IS NULL"
        self._exec(f"UPDATE action_ledger SET status='retracted', claim_token=NULL, updated_at=? "
                   f"WHERE document_id=? AND tool='calendar.create_event' AND ({cond})", (time.time(), document_id, *resource_ids))

    def pending_ops(self) -> list[dict]:
        return [self._op(r) for r in self._all("SELECT * FROM lifecycle_ops WHERE status='pending' ORDER BY requested_at")]

    def cancel_retries(self, document_id: str) -> int:
        """Drop queued emails that quote this document (their body can contain the letter's text)."""
        with self._lock:
            gone = self._conn.execute("DELETE FROM retry_queue WHERE document_id=? AND state IN ('pending','failed')", (document_id,)).rowcount
            # an attempt in flight keeps its row (its worker must see that it was cancelled instead of finding nothing)
            live = self._conn.execute("UPDATE retry_queue SET state='cancelled', claim_token=NULL, payload=? WHERE document_id=? AND state='in_progress'",
                                      (json.dumps({"document_id": document_id, "cancelled": True}), document_id)).rowcount
            # a message that already went out keeps its row as proof, without the letter's text
            self._conn.execute("UPDATE retry_queue SET payload=? WHERE document_id=? AND state='delivered'",
                               (json.dumps({"document_id": document_id, "removed": True}), document_id))
            self._conn.commit()
        return gone + live

    def document_deleted(self, document_id: str) -> bool:
        """Has this letter been deleted (or is its deletion under way)? Work that would write about it must stop."""
        return bool(self._all("SELECT 1 FROM lifecycle_ops WHERE document_id=? AND kind='delete'", (document_id,))
                    or self._all("SELECT 1 FROM decisions WHERE document_id=? AND deleted=1 LIMIT 1", (document_id,)))

    def scrub_document(self, document_id: str) -> None:
        """After a confirmed delete, keep only what is needed to show that a letter existed and was removed: its ids, owner,
        time, verdict and mode. The letter's text, sender, amounts, candidates, correction values and action arguments go."""
        rows = self._all("SELECT id, record FROM decisions WHERE document_id=?", (document_id,))
        for r in rows:
            rec = json.loads(r["record"])
            self._exec("UPDATE decisions SET record=?, thread_id=NULL, deleted=1 WHERE id=?",
                       (json.dumps({"verdict": rec.get("verdict"), "mode": rec.get("mode"), "removed": True}), r["id"]))
        self._exec("UPDATE feedback SET payload='{}' WHERE document_id=?", (document_id,))
        self._exec("DELETE FROM actions WHERE document_id=?", (document_id,))
        self._exec("UPDATE action_ledger SET desired='{}', detail=NULL WHERE document_id=?", (document_id,))

    def get_action(self, document_id: str, action_hash: str) -> Optional[dict]:
        rows = self._all("SELECT * FROM actions WHERE document_id=? AND action_hash=?", (document_id, action_hash))
        return self._action(rows[0]) if rows else None

    def record_action(self, document_id: str, action_hash: str, tool: str, args: dict, result: dict) -> None:
        self._exec(
            "INSERT OR REPLACE INTO actions VALUES (?,?,?,?,?,?)",
            (document_id, action_hash, tool, json.dumps(args), json.dumps(result), time.time()),
        )

    def actions_for(self, document_id: str, tool: Optional[str] = None) -> list[dict]:
        sql, args = "SELECT * FROM actions WHERE document_id=?", [document_id]
        if tool:
            sql += " AND tool=?"
            args.append(tool)
        return [self._action(r) for r in self._all(sql + " ORDER BY ts", tuple(args))]

    @staticmethod
    def _action(row: sqlite3.Row) -> dict:
        return {**dict(row), "args": json.loads(row["args"]), "result": json.loads(row["result"])}

    # decision records (audit log)
    def record_decision(self, document_id: str, user_id: str, thread_id: Optional[str], record: dict) -> None:
        self._exec(
            "INSERT INTO decisions (document_id, user_id, thread_id, ts, record) VALUES (?,?,?,?,?)",
            (document_id, user_id, thread_id, time.time(), json.dumps(record, default=str)),
        )

    def decisions_for(self, document_id: str, include_deleted: bool = False) -> list[dict]:
        sql = "SELECT * FROM decisions WHERE document_id=?" + ("" if include_deleted else " AND deleted=0")
        return [{**dict(r), "record": json.loads(r["record"])} for r in self._all(sql + " ORDER BY id", (document_id,))]

    def latest_decision(self, document_id: str) -> Optional[dict]:
        rows = self.decisions_for(document_id)
        return rows[-1] if rows else None

    def flag_deleted(self, document_id: str) -> None:
        self._exec("UPDATE decisions SET deleted=1 WHERE document_id=?", (document_id,))

    def list_documents(self, user_id: str) -> list[dict]:
        """Latest decision record per (non-deleted) document, newest first."""
        rows = self._all(
            "SELECT d.* FROM decisions d JOIN (SELECT MAX(id) AS mid FROM decisions "
            "WHERE user_id=? AND deleted=0 GROUP BY document_id) m ON d.id=m.mid ORDER BY d.ts DESC", (user_id,))
        return [{**dict(r), "record": json.loads(r["record"])} for r in rows]

    def feedback_for(self, document_id: str) -> list[dict]:
        return [{"kind": r["kind"], "ts": r["ts"], **json.loads(r["payload"] or "{}")}
                for r in self._all("SELECT * FROM feedback WHERE document_id=? ORDER BY id", (document_id,))]

    def delete_actions(self, document_id: str) -> None:
        self._exec("DELETE FROM actions WHERE document_id=?", (document_id,))

    # ---- engineering telemetry (see telemetry.py) ----------------------------------------------------------------
    LLM_COLS = ("ts", "run_id", "run_kind", "document_id", "node", "role", "model_alias", "model", "attempt",
                "duration_ms", "prompt_tokens", "completion_tokens", "reasoning_tokens", "finish_reason", "ok", "error",
                "schema_mode", "image", "prompt_chars", "request_preview", "response_preview")
    NODE_COLS = ("ts", "run_id", "run_kind", "node", "duration_ms", "llm_calls", "prompt_tokens", "completion_tokens",
                 "ok", "error")

    def _insert(self, table: str, cols: tuple, row: dict) -> None:
        self._exec(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                   tuple(row.get(c) for c in cols))

    def insert_llm_call(self, row: dict) -> None:
        self._insert("llm_calls", self.LLM_COLS, row)

    def insert_node_timing(self, row: dict) -> None:
        self._insert("node_timings", self.NODE_COLS, row)

    def upsert_run(self, row: dict) -> None:
        cols = ("run_id", "ts", "kind", "user_id", "summary", "duration_s", "outcome", "mode", "ok", "error", "document_id")
        self._exec(f"INSERT OR REPLACE INTO runs ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                   tuple(row.get(c) for c in cols))

    def link_run_document(self, run_id: str, document_id: Optional[str]) -> None:
        if document_id:
            self._exec("UPDATE llm_calls SET document_id=? WHERE run_id=?", (document_id, run_id))

    def telemetry_rows(self, table: str, since: float = 0.0, run_id: Optional[str] = None, limit: int = 50000) -> list[dict]:
        sql, args = f"SELECT * FROM {table} WHERE ts>=?", [since]
        if run_id:
            sql += " AND run_id=?"
            args.append(run_id)
        return [dict(r) for r in self._all(sql + " ORDER BY rowid DESC LIMIT ?", tuple(args + [limit]))]

    def decisions_since(self, since: float, limit: int = 1000) -> list[dict]:
        rows = self._all("SELECT document_id, user_id, ts, record FROM decisions WHERE ts>=? AND deleted=0 "
                         "ORDER BY id DESC LIMIT ?", (since, limit))
        return [{"document_id": r["document_id"], "ts": r["ts"], "record": json.loads(r["record"])} for r in rows]

    def get_run(self, run_id: str) -> Optional[dict]:
        rows = self._all("SELECT * FROM runs WHERE run_id=?", (run_id,))
        return dict(rows[0]) if rows else None

    def prune_telemetry(self, before: float) -> None:
        for table in ("llm_calls", "node_timings", "runs"):
            self._exec(f"DELETE FROM {table} WHERE ts<?", (before,))

    def table_counts(self) -> dict:
        names = ("decisions", "questions", "llm_calls", "node_timings", "runs", "actions", "retry_queue", "calendar_events", "outbox")
        return {n: self._all(f"SELECT COUNT(*) AS c FROM {n}")[0]["c"] for n in names}

    # data reset ------------------------------------------------------------------------------------------------
    TABLES = ("user_profile", "sessions", "decisions", "actions", "action_ledger", "lifecycle_ops", "feedback", "calendar_events",
              "outbox", "questions", "llm_calls", "node_timings", "runs", "retry_queue")

    def count_rows(self, tables) -> dict:
        return {t: self._all(f"SELECT COUNT(*) AS c FROM {t}")[0]["c"] for t in self._known(tables)}

    def clear_tables(self, tables) -> dict:
        """Delete every row of the given tables and restart their auto-increment ids; returns rows removed per table."""
        tables = self._known(tables)
        with self._lock:
            removed = {t: self._conn.execute(f"SELECT COUNT(*) AS c FROM {t}").fetchone()["c"] for t in tables}
            for t in tables:
                self._conn.execute(f"DELETE FROM {t}")
            for t in tables:
                self._conn.execute("DELETE FROM sqlite_sequence WHERE name=?", (t,))  # ids start again from 1
            self._conn.commit()
        return removed

    def vacuum(self) -> None:
        """Give the freed pages back to the file system (best effort; skipped while another statement is open)."""
        with self._lock:
            for sql in ("VACUUM", "PRAGMA wal_checkpoint(TRUNCATE)"):
                try:
                    self._conn.execute(sql)
                except sqlite3.Error:
                    pass

    def _known(self, tables) -> list[str]:
        unknown = [t for t in tables if t not in self.TABLES]
        if unknown:  # table names are interpolated into SQL, so they must come from this list and nowhere else
            raise ValueError(f"unknown table(s): {', '.join(unknown)}")
        return list(tables)

    # elder questions (audit log shown to the care team)
    def record_question(self, user_id: str, session_id: Optional[str], question: str, answer: str, meta: dict) -> None:
        self._exec("INSERT INTO questions (user_id, session_id, ts, question, answer, meta) VALUES (?,?,?,?,?,?)",
                   (user_id, session_id, time.time(), question, answer, json.dumps(meta, default=str)))

    def list_questions(self, user_id: str, limit: int = 100) -> list[dict]:
        rows = self._all("SELECT * FROM questions WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit))
        return [{"id": r["id"], "ts": r["ts"], "question": r["question"], "answer": r["answer"],
                 **json.loads(r["meta"])} for r in rows]

    # sandbox calendar / outbox persistence
    def save_calendar(self, events: dict) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM calendar_events")
            self._conn.executemany("INSERT INTO calendar_events VALUES (?, ?)",
                                   [(k, json.dumps(v, default=str)) for k, v in events.items()])
            self._conn.commit()

    def load_calendar(self) -> dict:
        return {r["id"]: json.loads(r["data"]) for r in self._all("SELECT * FROM calendar_events")}

    def save_email(self, msg: dict) -> None:
        self._exec("INSERT OR REPLACE INTO outbox VALUES (?, ?, ?)",
                   (msg["id"], msg.get("ts_epoch", time.time()), json.dumps(msg, default=str)))

    def load_emails(self) -> list[dict]:
        return [json.loads(r["data"]) for r in self._all("SELECT * FROM outbox ORDER BY ts, rowid")]

    # feedback + retry queue
    def record_feedback(self, document_id: str, kind: str, payload: dict) -> None:
        self._exec("INSERT INTO feedback (document_id, kind, payload, ts) VALUES (?,?,?,?)",
                   (document_id, kind, json.dumps(payload), time.time()))

    # ---- care-team email delivery queue ---------------------------------------------------------------------------------
    def queue_delivery(self, payload: dict, dedupe_key: str, *, attempts: int = 1, next_attempt_at: Optional[float] = None,
                       error: Optional[str] = None) -> int:
        """Remember an email that could not be sent. The same dedupe key never gets two live rows, so a repeated failure of
        the same notice does not multiply it."""
        with self._lock:
            row = self._conn.execute("SELECT id FROM retry_queue WHERE dedupe_key=? AND state IN ('pending','in_progress','failed')",
                                     (dedupe_key,)).fetchone()
            if row:
                return row["id"]
            cur = self._conn.execute(
                "INSERT INTO retry_queue (ts, payload, state, attempts, next_attempt_at, last_error, dedupe_key, document_id) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (time.time(), json.dumps(payload, default=str), "pending", attempts, next_attempt_at or time.time(), error, dedupe_key,
                 payload.get("document_id")))
            self._conn.commit()
            return cur.lastrowid

    def enqueue_retry(self, payload: dict) -> None:
        """Older call shape: queue with a key derived from the payload."""
        digest = hashlib.sha256(f"{payload.get('subject')}\n{payload.get('body')}".encode()).hexdigest()[:12]
        key = payload.get("dedupe_key") or f"{payload.get('document_id')}:{payload.get('kind')}:{digest}"
        self.queue_delivery(payload, key, attempts=0)

    def due_deliveries(self, now: float, lease_s: float, limit: int = 50) -> list[dict]:
        """Rows ready for an attempt: pending and due, or in progress for so long that the worker must have died."""
        rows = self._all("SELECT * FROM retry_queue WHERE (state='pending' AND COALESCE(next_attempt_at,0)<=?) "
                         "OR (state='in_progress' AND COALESCE(claimed_at,0)<?) ORDER BY id LIMIT ?", (now, now - lease_s, limit))
        return [self._delivery(r) for r in rows]

    def claim_delivery(self, delivery_id: int, now: float, lease_s: float, token: Optional[str] = None) -> bool:
        """Take one row for an attempt; only one caller can (the others see rowcount 0). The row is re-checked here, not trusted
        from a list read earlier: it must still be due (a rival's failed attempt may have pushed it back) or have an expired claim."""
        cur = self._exec("UPDATE retry_queue SET state='in_progress', claimed_at=?, claim_token=? WHERE id=? AND "
                         "((state='pending' AND COALESCE(next_attempt_at,0)<=?) OR (state='in_progress' AND COALESCE(claimed_at,0)<?))",
                         (now, token, delivery_id, now, now - lease_s))
        return cur.rowcount == 1

    def get_delivery(self, delivery_id: int) -> Optional[dict]:
        rows = self._all("SELECT * FROM retry_queue WHERE id=?", (delivery_id,))
        return self._delivery(rows[0]) if rows else None

    def drop_delivery(self, delivery_id: int, token: str) -> bool:
        """Remove a row this attempt holds (its notice is obsolete); only the holder of the claim can."""
        return self._exec("DELETE FROM retry_queue WHERE id=? AND claim_token=? AND state='in_progress'", (delivery_id, token)).rowcount == 1

    def supersede_deliveries(self, document_id: str, slot: str, keep_key: str) -> int:
        """A newer notice for the same logical action replaces older waiting ones (they describe a state that no longer applies)."""
        n = 0
        for r in self.deliveries(document_id, states=("pending", "failed")):
            if (r["payload"].get("ledger") or {}).get("slot") == slot and r["dedupe_key"] != keep_key:
                n += self._exec("DELETE FROM retry_queue WHERE id=?", (r["id"],)).rowcount
        return n

    def finish_delivery(self, delivery_id: int, *, delivered: bool = False, error: Optional[str] = None, message_id: Optional[str] = None,
                        next_attempt_at: Optional[float] = None, permanent: bool = False, max_attempts: int = 6,
                        token: Optional[str] = None) -> Optional[dict]:
        """Record the outcome of an attempt. With a `token` only the attempt that still holds the row can: None comes back when the
        row was cancelled (its letter was deleted), removed or taken over, and nothing is changed."""
        now, guard, gargs = time.time(), "", ()
        if token is not None:
            guard, gargs = " AND state='in_progress' AND claim_token=?", (token,)
        rows = self._all("SELECT attempts FROM retry_queue WHERE id=?" + guard, (delivery_id, *gargs))
        if not rows:
            return None
        if delivered:
            self._exec("UPDATE retry_queue SET state='delivered', done=1, attempts=attempts+1, delivered_at=?, message_id=?, last_error=NULL, "
                       "claimed_at=NULL, claim_token=NULL WHERE id=?" + guard, (now, message_id, delivery_id, *gargs))
        else:
            state = "failed" if permanent or rows[0]["attempts"] + 1 >= max_attempts else "pending"
            self._exec("UPDATE retry_queue SET state=?, attempts=attempts+1, last_error=?, next_attempt_at=?, claimed_at=NULL, claim_token=NULL "
                       "WHERE id=?" + guard, (state, (error or "")[:300], next_attempt_at or now, delivery_id, *gargs))
        return self.get_delivery(delivery_id)

    def retry_deliveries(self, *, include_failed: bool = True) -> int:
        """Operator retry: make waiting rows due now and (optionally) give failed ones a fresh set of attempts."""
        states = "('pending','failed')" if include_failed else "('pending')"
        cur = self._exec(f"UPDATE retry_queue SET state='pending', next_attempt_at=?, attempts=CASE WHEN state='failed' THEN 0 ELSE attempts END "
                         f"WHERE state IN {states}", (time.time(),))
        return cur.rowcount

    def mark_ledger_delivered(self, document_id: str, slot: str, desired_hash: Optional[str] = None) -> bool:
        """Complete a queued action's slot, but only if the slot still wants what this notice said: delivering an old version of an
        email must not mark a newer one as sent."""
        sql, args = "UPDATE action_ledger SET status='done', detail=NULL, updated_at=? WHERE document_id=? AND slot=? AND status='queued'", [time.time(), document_id, slot]
        if desired_hash is not None:
            sql += " AND desired_hash=?"
            args.append(desired_hash)
        return self._exec(sql, tuple(args)).rowcount == 1

    @staticmethod
    def _delivery(row: sqlite3.Row) -> dict:
        return {**dict(row), "payload": json.loads(row["payload"])}

    def deliveries(self, document_id: Optional[str] = None, states: Optional[tuple] = None) -> list[dict]:
        sql, args = "SELECT * FROM retry_queue WHERE 1=1", []
        if document_id:
            sql += " AND document_id=?"
            args.append(document_id)
        if states:
            sql += f" AND state IN ({','.join('?' for _ in states)})"
            args += list(states)
        return [self._delivery(r) for r in self._all(sql + " ORDER BY id", tuple(args))]

    def failed_deliveries(self) -> list[dict]:
        return self.deliveries(states=("failed",))

    def pending_retries(self) -> list[dict[str, Any]]:
        """Emails still waiting to be delivered (pending or in progress); failed ones are listed by `failed_deliveries`."""
        return [{"id": r["id"], "state": r["state"], "attempts": r["attempts"], "next_attempt_at": r["next_attempt_at"],
                 "last_error": r["last_error"], **json.loads(r["payload"])}
                for r in self._all("SELECT * FROM retry_queue WHERE state IN ('pending','in_progress') ORDER BY id")]
