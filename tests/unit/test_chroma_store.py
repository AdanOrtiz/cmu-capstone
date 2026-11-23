from datetime import date

import pytest

from mailassistant.memory.chroma_store import ChromaStore, HashEmbedder, build_where, split_paragraphs


def meta(doc_id, sender="SSA", category="government_notice", received="2026-03-01"):
    return {"document_id": doc_id, "date_received": received, "sender": sender, "category": category,
            "source_image_ref": f"/img/{doc_id}.jpg"}


@pytest.fixture
def store():
    return ChromaStore(None, HashEmbedder())


def test_one_paragraph_per_chunk():
    assert split_paragraphs("one\nstill one\n\ntwo\n\n\n  three  ") == ["one\nstill one", "two", "three"]


def test_ingest_stores_required_metadata_and_chunk_ids(store):
    n = store.ingest("u", meta("d1"), "para one\n\npara two")
    assert n == 2
    col = store._collection("u")
    got = col.get()
    assert sorted(got["ids"]) == ["d1:0", "d1:1"]
    m = got["metadatas"][0]
    assert {"document_id", "date_received", "sender", "category", "source_image_ref", "chunk_index", "verified"} <= set(m)
    assert m["verified"] is False


def test_top3_ranking_and_scores(store):
    store.ingest("u", meta("ssa"), "Social Security cost-of-living adjustment increases your monthly benefit.")
    store.ingest("u", meta("bill", "Power Co", "bill"), "Electric bill amount due on the fifteenth.")
    store.ingest("u", meta("clinic", "Clinic", "medical_appointment"), "Appointment with the doctor on Tuesday.")
    store.ingest("u", meta("ad", "Shop", "advertisement"), "Sale on recliners this weekend only.")
    hits = store.query("u", "Social Security benefit cost-of-living increase", k=3)
    assert len(hits) == 3
    assert hits[0]["metadata"]["document_id"] == "ssa"
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]


def test_min_relevance_filters_unrelated(store):
    store.ingest("u", meta("d1"), "Social Security benefit notice")
    assert store.query("u", "zebra giraffe lion", k=3, min_relevance=0.3) == []


def test_metadata_filters(store):
    store.ingest("u", meta("old", received="2024-01-01"), "Social Security notice about benefits")
    store.ingest("u", meta("new", received="2026-02-01"), "Social Security notice about benefits")
    store.ingest("u", meta("ad", "Shop", "advertisement", "2026-02-01"), "Social Security notice about benefits sale")
    recent = store.query("u", "Social Security notice", where=build_where(since=date(2025, 6, 1)))
    assert {h["metadata"]["document_id"] for h in recent} == {"new", "ad"}
    official = store.query("u", "Social Security notice",
                           where=build_where(exclude_categories=["advertisement", "suspicious"]))
    assert "ad" not in {h["metadata"]["document_id"] for h in official}
    gov = store.query("u", "Social Security notice", where=build_where(category="government_notice"))
    assert {h["metadata"]["document_id"] for h in gov} == {"old", "new"}


def test_collections_are_isolated_per_user(store):
    store.ingest("alice", meta("a1"), "Private notice for alice")
    assert store.query("bob", "Private notice for alice") == []


def test_delete_and_mark_verified(store):
    store.ingest("u", meta("d1"), "Social Security notice")
    store.mark_verified("u", "d1", "government_notice")
    assert store._collection("u").get()["metadatas"][0]["verified"] is True
    store.delete_document("u", "d1")
    assert store.query("u", "Social Security notice") == []


def test_unavailable_store_raises(store):
    store.available = False
    with pytest.raises(ConnectionError):
        store.query("u", "x")
