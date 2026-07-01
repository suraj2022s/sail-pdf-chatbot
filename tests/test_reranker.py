from backend.rag import reranker


class _FakeCrossEncoder:
    """Scores each pair by how many characters of the candidate text overlap with 'target'."""

    def predict(self, pairs):
        return [1.0 if "target" in text else 0.0 for _, text in pairs]


def test_rerank_returns_top_k_sorted_by_rerank_score(monkeypatch):
    monkeypatch.setattr(reranker, "_reranker_model", lambda: _FakeCrossEncoder())
    candidates = [
        {"id": "a", "text": "irrelevant text"},
        {"id": "b", "text": "this is the target chunk"},
        {"id": "c", "text": "also irrelevant"},
    ]
    result = reranker.rerank("question", candidates, top_k=2)
    assert [r["id"] for r in result] == ["b", "a"] or [r["id"] for r in result] == ["b", "c"]
    assert result[0]["id"] == "b"
    assert len(result) == 2


def test_rerank_empty_candidates_returns_empty(monkeypatch):
    monkeypatch.setattr(reranker, "_reranker_model", lambda: _FakeCrossEncoder())
    assert reranker.rerank("question", [], top_k=5) == []


def test_rerank_preserves_original_dict_fields(monkeypatch):
    monkeypatch.setattr(reranker, "_reranker_model", lambda: _FakeCrossEncoder())
    candidates = [{"id": "a", "text": "target", "doc_name": "x.pdf", "page": 3}]
    result = reranker.rerank("question", candidates, top_k=1)
    assert result[0]["doc_name"] == "x.pdf"
    assert result[0]["page"] == 3
    assert "rerank_score" in result[0]
