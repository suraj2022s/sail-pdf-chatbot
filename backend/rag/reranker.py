"""Cross-encoder reranking: a second, more precise pass over retrieval candidates.

Vector/BM25 fusion in retriever.py is cheap but approximate. A cross-encoder scores each
(question, candidate) pair jointly (unlike bi-encoder embeddings, which score them
independently), which is slower but meaningfully more precise — so we run it only over
the already-narrowed candidate pool, not the whole collection.
"""
from functools import lru_cache
from typing import Any, Dict, List

from sentence_transformers import CrossEncoder

from backend.config import get_settings


@lru_cache(maxsize=1)
def _reranker_model() -> CrossEncoder:
    return CrossEncoder(get_settings().reranker_model)


def rerank(question: str, candidates: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    model = _reranker_model()
    pairs = [(question, c["text"]) for c in candidates]
    scores = model.predict(pairs)
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    ranked = sorted(candidates, key=lambda c: -c["rerank_score"])
    return ranked[:top_k]
