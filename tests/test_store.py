import uuid

import pytest

from backend.config import get_settings
from backend.rag.store import get_collection, upsert_chunks
from scripts.reindex_collection import reindex_collection


def _unique_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def test_get_collection_applies_hnsw_metadata_on_create():
    settings = get_settings()
    name = _unique_name("test_hnsw_new")
    collection = get_collection(name)
    assert collection.metadata["hnsw:search_ef"] == settings.hnsw_search_ef
    assert collection.metadata["hnsw:construction_ef"] == settings.hnsw_construction_ef
    assert collection.metadata["hnsw:M"] == settings.hnsw_m


def test_get_collection_metadata_record_updates_but_reindex_is_still_required(monkeypatch):
    """Documents a real chromadb 0.5.5 nuance we verified by reading its source.

    `get_or_create_collection` on an EXISTING collection with different `hnsw:*`
    metadata does update the collection's own metadata record (asserted below) —
    but the HNSW segment that actually executes searches reads its own copy of
    these params, frozen at segment-creation time, and is never told about this
    update. So `collection.metadata` alone is not proof the new settings are in
    effect; only scripts/reindex_collection.py (delete + recreate) forces a fresh
    segment. This test exists so a future chromadb upgrade that changes this
    metadata-vs-segment split is caught here instead of silently changing behavior.
    """
    name = _unique_name("test_hnsw_existing")
    collection = get_collection(name)
    original_ef = collection.metadata["hnsw:search_ef"]

    monkeypatch.setattr(get_settings(), "hnsw_search_ef", original_ef + 999)
    collection_again = get_collection(name)

    assert collection_again.metadata["hnsw:search_ef"] == original_ef + 999


def _fake_chunk(doc_id: str, page: int, chunk_idx: int, text: str) -> dict:
    return {"doc_id": doc_id, "doc_name": f"{doc_id}.pdf", "page": page, "chunk_idx": chunk_idx, "text": text}


def test_reindex_collection_preserves_chunks_and_applies_new_hnsw_settings(monkeypatch):
    name = _unique_name("test_reindex")
    collection = get_collection(name)

    chunks = [
        _fake_chunk("docA", 1, 0, "alpha bravo"),
        _fake_chunk("docA", 2, 0, "charlie delta"),
        _fake_chunk("docB", 1, 0, "echo foxtrot"),
    ]
    embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    upsert_chunks(collection, chunks, embeddings)

    monkeypatch.setattr(get_settings(), "hnsw_search_ef", 12345)
    result = reindex_collection(name)

    assert result["chunks"] == 3
    assert result["documents"] == ["docA", "docB"]
    assert result["after_hnsw_search_ef"] == 12345

    reopened = get_collection(name)
    assert reopened.count() == 3
    assert reopened.metadata["hnsw:search_ef"] == 12345


def test_reindex_collection_raises_clear_error_for_missing_collection():
    with pytest.raises(ValueError, match="does not exist"):
        reindex_collection(_unique_name("does_not_exist"))
