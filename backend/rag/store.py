import os
from typing import Any, Dict, List

import chromadb
from chromadb.api.models.Collection import Collection

from backend.config import get_settings

_client = None


def ensure_client(persist_dir: str):
    global _client
    if _client is None:
        os.makedirs(persist_dir, exist_ok=True)
        _client = chromadb.PersistentClient(
            path=persist_dir, settings=chromadb.config.Settings(anonymized_telemetry=False)
        )
    return _client


def get_client() -> chromadb.Client:
    if _client is None:
        raise RuntimeError("Chroma client not initialized. Call ensure_client(path) first.")
    return _client


def is_ready() -> bool:
    try:
        get_client().heartbeat()
        return True
    except Exception:
        return False


def get_collection(name: str) -> Collection:
    """Get or create a collection with the configured HNSW parameters.

    IMPORTANT nuance (verified against chromadb 0.5.5 internals): calling this on an
    already-existing collection with different `hnsw:*` metadata DOES update the
    collection's own metadata record — but the actual HNSW *segment* (the thing that
    executes searches) reads its own copy of these params, captured once when the
    segment was first created, and is never re-initialized by a later
    get_or_create_collection call. So `collection.metadata` can look up to date while
    real search behavior (search_ef/construction_ef/M) is still whatever it was at
    creation time. There is no reliable way to detect this mismatch from the public
    Collection API, so we don't try — use scripts/reindex_collection.py (delete +
    recreate + re-add, which does force a fresh segment) to actually apply new HNSW
    settings to an existing collection.
    """
    client = get_client()
    settings = get_settings()
    return client.get_or_create_collection(
        name=name,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:search_ef": settings.hnsw_search_ef,
            "hnsw:construction_ef": settings.hnsw_construction_ef,
            "hnsw:M": settings.hnsw_m,
        },
    )


def upsert_chunks(collection: Collection, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
    if not chunks:
        return
    ids = [f"{c['doc_id']}_p{c['page']}_c{c['chunk_idx']}" for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [{k: v for k, v in c.items() if k != "text"} for c in chunks]
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)


def doc_id_exists(collection: Collection, doc_id: str) -> bool:
    res = collection.get(where={"doc_id": doc_id}, limit=1, include=[])
    return bool(res and res.get("ids"))


def delete_document(collection: Collection, doc_id: str) -> None:
    collection.delete(where={"doc_id": doc_id})


def list_documents(collection: Collection) -> List[Dict[str, Any]]:
    data = collection.get(include=["metadatas"])
    docs: Dict[str, Dict[str, Any]] = {}
    for m in data.get("metadatas", []) or []:
        doc_id = m.get("doc_id")
        if doc_id is None:
            continue
        entry = docs.setdefault(
            doc_id, {"doc_id": doc_id, "doc_name": m.get("doc_name"), "pages": set(), "chunks": 0}
        )
        entry["pages"].add(m.get("page"))
        entry["chunks"] += 1
    return [
        {"doc_id": d["doc_id"], "doc_name": d["doc_name"], "pages": len(d["pages"]), "chunks": d["chunks"]}
        for d in docs.values()
    ]
