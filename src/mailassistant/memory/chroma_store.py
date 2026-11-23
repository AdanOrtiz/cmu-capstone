"""Chroma persistence: one collection per user, one paragraph per chunk, top-k retrieval with metadata filters."""
from __future__ import annotations

import atexit
import hashlib
import math
import os
import re
import sqlite3
import shutil
import tempfile
from pathlib import Path
from abc import ABC, abstractmethod
from datetime import date
from typing import Optional

import chromadb
import httpx

from ..llm import DEFAULT_BASE_URL, backend_name

_STOP = set("the a an and or of to in on for with is are was be by at as this that it from your you we our".split())


class Embedder(ABC):
    name = "embedder"

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        return self.embed(texts)


class HashEmbedder(Embedder):
    """Deterministic, offline bag-of-words (+bigram) hashing embedder for dev/tests."""

    def __init__(self, dims: int = 512):
        self.dims = dims
        self.name = f"hash{dims}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        toks = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = [0.0] * self.dims
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


class OpenAIEmbedder(Embedder):
    """Embeddings from the OpenAI-compatible server (default: local nomic model on LM Studio)."""

    DEFAULT_MODEL = "text-embedding-nomic-embed-text-v1.5"

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None, batch_size: int = 32,
                 api_key: Optional[str] = None):
        self.model = model or os.environ.get("EMBEDDING_MODEL", self.DEFAULT_MODEL)
        self.base = (base_url or os.environ.get("LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
                     or DEFAULT_BASE_URL).rstrip("/")
        self.key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.batch_size = batch_size
        self.name = self.model
        nomic = "nomic" in self.model.lower()  # nomic-embed expects task prefixes
        self.doc_prefix, self.query_prefix = ("search_document: ", "search_query: ") if nomic else ("", "")

    def _embed(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            r = httpx.post(f"{self.base}/embeddings", json={"model": self.model, "input": texts[i:i + self.batch_size]},
                           headers=headers, timeout=120)
            r.raise_for_status()
            out += [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]
        return out

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.query_prefix + t for t in texts])


def create_embedder(cfg=None) -> Embedder:
    """Retrieval embedder: `EMBEDDING_MODEL` env, else `retrieval.embedder` in settings.yaml, else `hash`.

    `hash` is the in-process hashing embedder (no model call). A model name (e.g. the local nomic embedding model) uses
    the OpenAI-compatible server instead; note that servers which keep only a few models resident then swap models
    between embedding and critic calls, which costs 15-25 s per letter (see README_DETAILED.md)."""
    choice = os.environ.get("EMBEDDING_MODEL") or (getattr(cfg.retrieval, "embedder", None) if cfg is not None else None) or "hash"
    if backend_name() == "offline" or choice.lower() == "hash":
        return HashEmbedder()
    if cfg is None:
        return OpenAIEmbedder(model=choice)
    from ..llm import resolve_provider

    p = resolve_provider(cfg)  # embed with the same endpoint and key as the chat models
    return OpenAIEmbedder(model=choice, base_url=p.base_url, api_key=p.api_key)


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]


def build_where(sender: Optional[str] = None, category: Optional[str] = None, since: Optional[date] = None,
                exclude_categories: Optional[list[str]] = None) -> Optional[dict]:
    clauses = []
    if sender:
        clauses.append({"sender": sender})
    if category:
        clauses.append({"category": category})
    if since:
        clauses.append({"date_ordinal": {"$gte": since.toordinal()}})
    if exclude_categories:
        clauses.append({"category": {"$nin": exclude_categories}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class ChromaStore:
    def __init__(self, path: Optional[str] = None, embedder: Optional[Embedder] = None):
        if path is None:  # EphemeralClient instances share one in-process store, so isolate with a temp dir
            path = tempfile.mkdtemp(prefix="mailassistant_chroma_")
            atexit.register(shutil.rmtree, path, ignore_errors=True)
        self.path = path
        self.client = chromadb.PersistentClient(path=path)
        self.embedder = embedder or HashEmbedder()
        self.available = True  # tests flip this to simulate an outage

    def _collection(self, user_id: str):
        if not self.available:
            raise ConnectionError("Chroma unavailable")
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", user_id)
        if safe != user_id:
            safe += "_" + hashlib.sha1(user_id.encode()).hexdigest()[:8]
        tag = re.sub(r"[^A-Za-z0-9_-]+", "-", self.embedder.name).strip("-_")  # one collection per embedding space
        return self.client.get_or_create_collection(
            name=f"mail_{safe}__{tag}", metadata={"hnsw:space": "cosine"}, embedding_function=None,
        )

    def count(self, user_id: str) -> int:
        return self._collection(user_id).count()

    def _mail_collections(self) -> list:
        return [c for c in self.client.list_collections() if c.name.startswith("mail_")]

    def stats(self) -> dict:
        """Collections (one per user and embedding space) and the paragraph chunks stored in them."""
        cols = self._mail_collections()
        return {"collections": len(cols), "chunks": sum(c.count() for c in cols)}

    def clear_all(self) -> dict:
        """Delete every user's memory; the collections are created again on the next letter."""
        before = self.stats()
        for c in self._mail_collections():
            self.client.delete_collection(c.name)
        self._remove_leftovers()
        return before

    def _remove_leftovers(self) -> None:
        """Chroma keeps a deleted collection's vector files (and freed database pages) on disk; remove them too, so
        that nothing derived from the letters survives a reset. Best effort: a failure here never fails the reset."""
        db = Path(self.path) / "chroma.sqlite3"
        try:
            con = sqlite3.connect(db)
            try:
                live = {row[0] for row in con.execute("SELECT id FROM segments")}
            finally:
                con.close()
        except sqlite3.Error:
            return  # cannot tell which folders are still in use: leave everything alone
        for p in Path(self.path).iterdir():
            if p.is_dir() and UUID_RE.match(p.name) and p.name not in live:
                shutil.rmtree(p, ignore_errors=True)
        try:
            con = sqlite3.connect(db, isolation_level=None)
            try:
                con.execute("VACUUM")
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                con.close()
        except sqlite3.Error:
            pass

    def query(self, user_id: str, query_text: str, k: int = 3, where: Optional[dict] = None,
              min_relevance: float = 0.0) -> list[dict]:
        col = self._collection(user_id)
        n = col.count()
        if n == 0 or not query_text.strip():
            return []
        res = col.query(query_embeddings=self.embedder.embed_query([query_text]), n_results=min(k, n), where=where)
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            score = 1.0 - float(dist)
            if score >= min_relevance:
                out.append({"chunk_id": cid, "text": doc, "score": round(score, 4), "metadata": meta})
        return out

    def ingest(self, user_id: str, meta: dict, text: str) -> int:
        chunks = split_paragraphs(text)
        if not chunks:
            return 0
        received = meta.get("date_received") or date.today().isoformat()
        base = {
            "document_id": meta["document_id"],
            "date_received": received,
            "date_ordinal": date.fromisoformat(received).toordinal(),
            "sender": meta.get("sender") or "unknown",
            "category": meta.get("category") or "unknown",
            "source_image_ref": meta.get("source_image_ref", ""),
            "verified": False,  # flipped true after Critic/caregiver confirmation
        }
        self._collection(user_id).upsert(
            ids=[f"{meta['document_id']}:{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=self.embedder.embed(chunks),
            metadatas=[{**base, "chunk_index": i} for i in range(len(chunks))],
        )
        return len(chunks)

    def _doc_ids(self, user_id: str, document_id: str) -> tuple:
        col = self._collection(user_id)
        got = col.get(where={"document_id": document_id})
        return col, got["ids"], got["metadatas"]

    def mark_verified(self, user_id: str, document_id: str, category: Optional[str] = None) -> None:
        col, ids, metas = self._doc_ids(user_id, document_id)
        if ids:
            col.update(ids=ids, metadatas=[
                {**m, "verified": True, **({"category": category} if category else {})} for m in metas
            ])

    def delete_document(self, user_id: str, document_id: str) -> None:
        self._collection(user_id).delete(where={"document_id": document_id})

    def _user_collections(self, user_id: str) -> list:
        """Every collection that belongs to this user: one per embedding space they ever used, not just the active one."""
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", user_id)
        if safe != user_id:
            safe += "_" + hashlib.sha1(user_id.encode()).hexdigest()[:8]
        prefix = f"mail_{safe}__"
        return [col for col in self.client.list_collections() if col.name.startswith(prefix)]

    def document_chunks(self, user_id: str, document_id: str) -> int:
        """How many chunks of this document are stored for the user, across all their embedding spaces."""
        if not self.available:
            raise ConnectionError("Chroma unavailable")
        return sum(len(col.get(where={"document_id": document_id})["ids"]) for col in self._user_collections(user_id))

    def delete_document_everywhere(self, user_id: str, document_id: str) -> int:
        """Remove a document from every embedding space of the user (the embedder may have changed since it was stored).
        Returns how many chunks were removed; raises if any remain afterwards, so the caller never reports a clean delete."""
        if not self.available:
            raise ConnectionError("Chroma unavailable")
        removed = 0
        for col in self._user_collections(user_id):
            ids = col.get(where={"document_id": document_id})["ids"]
            if ids:
                col.delete(ids=ids)
                removed += len(ids)
        left = self.document_chunks(user_id, document_id)
        if left:
            raise RuntimeError(f"{left} chunk(s) of the document are still stored after deletion")
        return removed
