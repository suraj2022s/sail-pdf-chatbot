from typing import Any, Dict, List

from chromadb.api.models.Collection import Collection

from backend.config import get_settings
from backend.rag.bm25_index import get_bm25_index
from backend.rag.embedder import embed_texts


def _min_max_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = scores.values()
    lo, hi = min(values), max(values)
    if hi == lo:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def _vector_search(question: str, collection: Collection, n_results: int) -> Dict[str, Dict[str, Any]]:
    """Return {chunk_id: result_dict} from a plain cosine similarity search."""
    if n_results <= 0:
        return {}
    q_emb = embed_texts([question])[0]
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    hits: Dict[str, Dict[str, Any]] = {}
    if not res or not res.get("ids") or not res["ids"][0]:
        return hits
    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]
    for i in range(len(ids)):
        m = metas[i]
        hits[ids[i]] = {
            "id": ids[i],
            "text": docs[i],
            "score": 1.0 - dists[i] if dists[i] is not None else 0.0,
            "doc_id": m.get("doc_id"),
            "doc_name": m.get("doc_name"),
            "collection": m.get("collection", "default"),
            "page": m.get("page"),
            "chunk_idx": m.get("chunk_idx"),
        }
    return hits


def _hybrid_fuse(question: str, collection: Collection, vector_hits: Dict[str, Dict[str, Any]],
                  candidate_k: int, vector_weight: float) -> List[Dict[str, Any]]:
    """Blend vector cosine hits with BM25 keyword hits over their combined candidate pool."""
    bm25_index = get_bm25_index(collection)
    bm25_scores_all = bm25_index.get_scores(question)
    bm25_top_ids = sorted(bm25_scores_all, key=lambda k: -bm25_scores_all[k])[:candidate_k]

    all_ids = set(vector_hits) | set(bm25_top_ids)
    vec_norm = _min_max_normalize({cid: vector_hits[cid]["score"] for cid in vector_hits})
    bm25_norm = _min_max_normalize({cid: bm25_scores_all.get(cid, 0.0) for cid in all_ids})

    combined_scores = {
        cid: vector_weight * vec_norm.get(cid, 0.0) + (1 - vector_weight) * bm25_norm.get(cid, 0.0)
        for cid in all_ids
    }

    results = []
    for cid in sorted(all_ids, key=lambda k: -combined_scores[k]):
        if cid in vector_hits:
            hit = dict(vector_hits[cid])
        else:
            # BM25-only candidate (never surfaced by vector search) — materialize
            # from the BM25 index's own cached record, no extra Chroma round-trip.
            record = bm25_index.records.get(cid)
            if record is None:
                continue
            m = record["metadata"]
            hit = {
                "id": cid,
                "text": record["text"],
                "score": 0.0,
                "doc_id": m.get("doc_id"),
                "doc_name": m.get("doc_name"),
                "collection": m.get("collection", "default"),
                "page": m.get("page"),
                "chunk_idx": m.get("chunk_idx"),
            }
        hit["score"] = combined_scores[cid]
        results.append(hit)
    return results


def retrieve_context(question: str, collection: Collection, top_k: int = 6) -> List[Dict[str, Any]]:
    settings = get_settings()
    candidate_k = settings.candidate_k_for(top_k)

    vector_hits = _vector_search(question, collection, candidate_k)

    if settings.hybrid_retrieval_enabled:
        results = _hybrid_fuse(question, collection, vector_hits, candidate_k, settings.hybrid_vector_weight)
    else:
        results = list(vector_hits.values())

    if settings.reranker_enabled and results:
        from backend.rag.reranker import rerank  # local import keeps CrossEncoder load lazy/optional

        return rerank(question, results, top_k)
    return results[:top_k]
