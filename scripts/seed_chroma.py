"""Seed a persistent Chroma collection + care-team profile from the synthetic corpus.

Usage: python scripts/seed_chroma.py --user demo-user --caregiver maria@family.example
"""
import argparse
import json
import re

from mailassistant.config import data_dir
from mailassistant.evalkit import FIXTURES, known_senders, load_corpus
from mailassistant.memory.chroma_store import ChromaStore, create_embedder
from mailassistant.memory.db import AppDB
from mailassistant.memory.profile import ProfileStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="demo-user")
    ap.add_argument("--caregiver", default="maria@family.example")
    ap.add_argument("--limit", type=int, default=0, help="only ingest the first N routine items")
    args = ap.parse_args()

    root = data_dir()
    store = ChromaStore(str(root / "chroma"), create_embedder())
    profiles = ProfileStore(AppDB(root / "app.sqlite"))
    profiles.set_caregivers(args.user, [{"name": "Caregiver", "email": args.caregiver}])
    for sender in known_senders():
        profiles.record_verified(args.user, sender, None)

    count = 0
    for item in load_corpus(FIXTURES):
        exp = item["expected"]
        if exp["group"] != "routine" or (args.limit and count >= args.limit):
            continue
        text = open(item["path"]).read()
        sender = re.search(r"^From:\s*(.+)$", text, re.M)
        date = re.search(r"^Date:\s*(.+)$", text, re.M)
        from mailassistant.llm_offline import find_dates

        store.ingest(args.user, {
            "document_id": f"seed-{item['id']}", "date_received": (find_dates(date.group(1)) or ["2026-01-01"])[0],
            "sender": sender.group(1) if sender else None, "category": exp["category"],
            "source_image_ref": item["path"]}, text)
        store.mark_verified(args.user, f"seed-{item['id']}")
        count += 1
    print(json.dumps({"user": args.user, "documents_ingested": count, "chunks": store.count(args.user)}))


if __name__ == "__main__":
    main()
