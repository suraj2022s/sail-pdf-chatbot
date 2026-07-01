import uuid

from backend.rag.bm25_index import get_bm25_index, invalidate_bm25_index, tokenize
from backend.rag.store import get_collection, upsert_chunks


def _unique_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _fake_chunk(doc_id: str, page: int, chunk_idx: int, text: str) -> dict:
    return {"doc_id": doc_id, "doc_name": f"{doc_id}.pdf", "page": page, "chunk_idx": chunk_idx, "text": text}


def test_tokenize_lowercases_and_splits_words():
    assert tokenize("Hello, World! 123") == ["hello", "world", "123"]


def test_builds_index_from_collection_corpus_and_ranks_keyword_match():
    # Note: BM25's idf term is exactly zero when a term appears in precisely half of a
    # 2-document corpus, so this needs >= 3 docs to avoid that (correct, but degenerate) edge case.
    name = _unique_name("bm25_build")
    collection = get_collection(name)
    chunks = [
        _fake_chunk("d1", 1, 0, "this chunk talks about widgets and gadgets"),
        _fake_chunk("d2", 1, 0, "this chunk is about something completely unrelated"),
        _fake_chunk("d3", 1, 0, "another chunk with no relation to the query term"),
    ]
    upsert_chunks(collection, chunks, [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    index = get_bm25_index(collection)
    assert set(index.ids) == {"d1_p1_c0", "d2_p1_c0", "d3_p1_c0"}

    scores = index.get_scores("widgets")
    assert scores["d1_p1_c0"] > scores["d2_p1_c0"]
    assert scores["d1_p1_c0"] > scores["d3_p1_c0"]


def test_cache_returns_same_object_until_invalidated():
    name = _unique_name("bm25_cache")
    collection = get_collection(name)
    upsert_chunks(collection, [_fake_chunk("d1", 1, 0, "hello world")], [[0.0]])

    first = get_bm25_index(collection)
    second = get_bm25_index(collection)
    assert first is second

    invalidate_bm25_index(name)
    third = get_bm25_index(collection)
    assert third is not first


def test_empty_collection_returns_index_with_no_bm25_scores():
    name = _unique_name("bm25_empty")
    collection = get_collection(name)
    index = get_bm25_index(collection)
    assert index.bm25 is None
    assert index.get_scores("anything") == {}
