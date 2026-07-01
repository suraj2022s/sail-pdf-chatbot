import uuid

from backend.config import get_settings
from backend.rag.retriever import retrieve_context
from backend.rag.store import get_collection, upsert_chunks

EXPECTED_KEYS = {"id", "text", "score", "doc_id", "doc_name", "collection", "page", "chunk_idx"}


def _unique_name(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _fake_chunk(doc_id: str, page: int, chunk_idx: int, text: str) -> dict:
    return {"doc_id": doc_id, "doc_name": f"{doc_id}.pdf", "page": page, "chunk_idx": chunk_idx, "text": text}


def _disable_hybrid_and_reranker(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "hybrid_retrieval_enabled", False)
    monkeypatch.setattr(settings, "reranker_enabled", False)


def test_hybrid_disabled_falls_back_to_pure_cosine(monkeypatch):
    _disable_hybrid_and_reranker(monkeypatch)
    name = _unique_name("retr_pure_cosine")
    collection = get_collection(name)
    upsert_chunks(
        collection,
        [_fake_chunk("dA", 1, 0, "chunk A"), _fake_chunk("dB", 1, 0, "chunk B")],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    monkeypatch.setattr("backend.rag.retriever.embed_texts", lambda texts: [[1.0, 0.0, 0.0] for _ in texts])

    results = retrieve_context("anything", collection, top_k=2)

    assert [r["id"] for r in results] == ["dA_p1_c0", "dB_p1_c0"]
    assert set(results[0].keys()) == EXPECTED_KEYS


def test_hybrid_surfaces_lexical_match_missed_by_pure_cosine(monkeypatch):
    """Regression test for the real bug this plan fixes: a query term with poor
    semantic embedding similarity (e.g. a document code) must still be retrievable
    via its exact keyword match, even when crowded out of the vector-only top-k."""
    settings = get_settings()
    monkeypatch.setattr(settings, "hybrid_retrieval_enabled", True)
    monkeypatch.setattr(settings, "reranker_enabled", False)
    monkeypatch.setattr(settings, "hybrid_candidate_k", 3)
    monkeypatch.setattr(settings, "hybrid_vector_weight", 0.5)

    name = _unique_name("retr_hybrid")
    collection = get_collection(name)
    upsert_chunks(
        collection,
        [
            _fake_chunk("dA", 1, 0, "noise about apples"),
            _fake_chunk("dB", 1, 0, "noise about bananas"),
            _fake_chunk("dC", 1, 0, "noise about cherries"),
            _fake_chunk("dD", 1, 0, "the official widgetzorb certificate"),
        ],
        [[1.0, 0.0, 0.0], [0.99, 0.01, 0.0], [0.98, 0.02, 0.0], [0.0, 1.0, 0.0]],
    )
    # Simulate an embedding model that finds "widgetzorb" semantically unrelated to
    # the query, while the three "noise" chunks score highest on pure cosine.
    monkeypatch.setattr("backend.rag.retriever.embed_texts", lambda texts: [[1.0, 0.0, 0.0] for _ in texts])

    pure_cosine_ids = {h["id"] for h in _vector_only(collection, candidate_k=3)}
    assert "dD_p1_c0" not in pure_cosine_ids  # confirms the bug reproduces without hybrid

    results = retrieve_context("widgetzorb", collection, top_k=3)
    result_ids = {r["id"] for r in results}
    assert "dD_p1_c0" in result_ids


def _vector_only(collection, candidate_k):
    from backend.rag.retriever import _vector_search

    return list(_vector_search("widgetzorb", collection, candidate_k).values())


def test_reranker_disabled_skips_rerank_and_truncates_to_top_k(monkeypatch):
    _disable_hybrid_and_reranker(monkeypatch)
    monkeypatch.setattr(
        "backend.rag.reranker.rerank", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called"))
    )
    name = _unique_name("retr_no_rerank")
    collection = get_collection(name)
    upsert_chunks(
        collection,
        [_fake_chunk("dA", 1, 0, "a"), _fake_chunk("dB", 1, 0, "b"), _fake_chunk("dC", 1, 0, "c")],
        [[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]],
    )
    monkeypatch.setattr("backend.rag.retriever.embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])

    results = retrieve_context("q", collection, top_k=2)
    assert len(results) == 2


def test_candidate_pool_widened_when_reranker_enabled(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "hybrid_retrieval_enabled", False)
    monkeypatch.setattr(settings, "reranker_enabled", True)
    monkeypatch.setattr(settings, "hybrid_candidate_k", 30)

    seen_candidate_counts = []

    def fake_rerank(question, candidates, top_k):
        seen_candidate_counts.append(len(candidates))
        return candidates[:top_k]

    monkeypatch.setattr("backend.rag.reranker.rerank", fake_rerank)

    name = _unique_name("retr_widen_pool")
    collection = get_collection(name)
    chunks = [_fake_chunk(f"d{i}", 1, 0, f"chunk {i}") for i in range(10)]
    embeddings = [[1.0, float(i) / 100] for i in range(10)]
    upsert_chunks(collection, chunks, embeddings)
    monkeypatch.setattr("backend.rag.retriever.embed_texts", lambda texts: [[1.0, 0.0] for _ in texts])

    results = retrieve_context("q", collection, top_k=3)

    assert len(results) == 3
    assert seen_candidate_counts == [10]  # all 10 chunks considered, not just top_k=3
