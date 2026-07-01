"""One-time utility to migrate an existing Chroma collection onto new HNSW settings.

Chroma only applies `hnsw:*` metadata (search_ef, construction_ef, M, ...) at collection
*creation* time (see backend/rag/store.py::get_collection) — changing HNSW_SEARCH_EF /
HNSW_CONSTRUCTION_EF / HNSW_M in .env has no effect on a collection that already exists on
disk. This script pulls every chunk out of an existing collection (ids, documents, metadatas,
and already-computed embeddings — no re-embedding needed), deletes the collection, recreates
it under the same name (which now picks up the current HNSW settings), and re-adds everything.

Safe to skip: an un-migrated collection keeps working exactly as before, just with the old
recall characteristics. Safe to re-run: reindexing an already-up-to-date collection is a no-op
in effect (same data, same settings).

Usage:
    python -m scripts.reindex_collection --collection default
"""
import argparse
import logging

from backend.config import get_settings
from backend.rag.store import ensure_client, get_client, get_collection

logger = logging.getLogger(__name__)

BATCH_SIZE = 500


def reindex_collection(name: str) -> dict:
    client = get_client()
    try:
        existing = client.get_collection(name=name)
    except ValueError as e:
        raise ValueError(f"Collection '{name}' does not exist, nothing to reindex.") from e

    before_metadata = dict(existing.metadata or {})
    data = existing.get(include=["documents", "metadatas", "embeddings"])
    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []
    embeddings = data.get("embeddings")
    embeddings = embeddings if embeddings is not None else []

    client.delete_collection(name=name)
    recreated = get_collection(name)  # picks up current Settings' HNSW values

    for start in range(0, len(ids), BATCH_SIZE):
        end = start + BATCH_SIZE
        recreated.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end],
        )

    return {
        "collection": name,
        "chunks": len(ids),
        "documents": sorted({m.get("doc_id") for m in metadatas if m.get("doc_id")}),
        "before_hnsw_search_ef": before_metadata.get("hnsw:search_ef"),
        "after_hnsw_search_ef": (recreated.metadata or {}).get("hnsw:search_ef"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--collection", default=None, help="Collection name to reindex (default: DEFAULT_COLLECTION from .env)"
    )
    args = parser.parse_args()

    settings = get_settings()
    ensure_client(str(settings.index_dir))
    name = args.collection or settings.default_collection

    result = reindex_collection(name)
    print(
        f"Reindexed '{result['collection']}': {result['chunks']} chunks "
        f"across {len(result['documents'])} document(s)."
    )
    print(f"hnsw:search_ef: {result['before_hnsw_search_ef']} -> {result['after_hnsw_search_ef']}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
