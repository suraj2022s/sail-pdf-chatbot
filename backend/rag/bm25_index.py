"""Per-collection in-memory BM25 keyword index, used to complement vector search.

Pure vector cosine similarity under-ranks exact-term queries (e.g. a document code or
proper noun) when the collection also contains a lot of semantically-unrelated text —
BM25 catches those cases. Chroma has no native BM25 support, so this module builds and
caches a `rank_bm25.BM25Okapi` index per collection from its full text corpus, rebuilding
it lazily the next time it's needed after `invalidate_bm25_index` is called (on ingest or
delete), rather than eagerly during the request that changed the collection.
"""
import re
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


@dataclass
class BM25CollectionIndex:
    bm25: Optional[BM25Okapi]
    ids: List[str] = field(default_factory=list)
    records: Dict[str, dict] = field(default_factory=dict)  # id -> {"text": ..., "metadata": ...}

    def get_scores(self, question: str) -> Dict[str, float]:
        """Return {chunk_id: bm25_score} for every chunk in this index."""
        if self.bm25 is None or not self.ids:
            return {}
        scores = self.bm25.get_scores(tokenize(question))
        return {chunk_id: float(score) for chunk_id, score in zip(self.ids, scores)}


_cache: Dict[str, BM25CollectionIndex] = {}
_cache_lock = threading.Lock()


def get_bm25_index(collection: Collection) -> BM25CollectionIndex:
    """Return the cached BM25 index for this collection, building it on first use."""
    name = collection.name
    with _cache_lock:
        cached = _cache.get(name)
        if cached is not None:
            return cached

    data = collection.get(include=["documents", "metadatas"])
    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    tokenized_corpus = [tokenize(d) for d in documents]
    bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
    records = {
        chunk_id: {"text": doc, "metadata": meta} for chunk_id, doc, meta in zip(ids, documents, metadatas)
    }
    index = BM25CollectionIndex(bm25=bm25, ids=ids, records=records)

    with _cache_lock:
        _cache[name] = index
    return index


def invalidate_bm25_index(collection_name: str) -> None:
    with _cache_lock:
        _cache.pop(collection_name, None)
