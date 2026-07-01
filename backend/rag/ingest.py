import hashlib
import json
import logging
from typing import Dict, List

from backend.config import get_settings
from backend.rag.chunkers import build_chunk_records
from backend.rag.embedder import embed_texts
from backend.rag.store import doc_id_exists, get_collection, upsert_chunks
from backend.utils.pdf_utils import extract_pages_text

logger = logging.getLogger(__name__)


def file_doc_id(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()[:16]


def ingest_pdf(pdf_path: str, collection: str = "default", force: bool = False) -> Dict:
    """Extract, chunk, embed, and index a PDF.

    If a document with the same content hash (doc_id) is already indexed in
    this collection, ingestion is skipped (idempotent re-upload) unless
    `force=True`.
    """
    settings = get_settings()
    processed_dir = settings.processed_dir
    processed_dir.mkdir(parents=True, exist_ok=True)

    doc_id = file_doc_id(pdf_path)
    doc_name = pdf_path.split("/")[-1].split("\\")[-1]

    coll = get_collection(collection)
    if not force and doc_id_exists(coll, doc_id):
        logger.info("Skipping ingestion, already indexed: doc_id=%s doc_name=%s", doc_id, doc_name)
        return {"doc_id": doc_id, "doc_name": doc_name, "already_indexed": True}

    pages = []
    if settings.ocr:
        from backend.utils.ocr_utils import extract_pages_text_ocr  # lazy import

        for page_no, text in extract_pages_text_ocr(pdf_path):
            pages.append({"page": page_no, "text": text})
    else:
        for page_no, text in extract_pages_text(pdf_path):
            pages.append({"page": page_no, "text": text})

    all_chunks: List[Dict] = []
    for p in pages:
        recs = build_chunk_records(doc_id=doc_id, doc_name=doc_name, page_no=p["page"], page_text=p["text"])
        for r in recs:
            r["collection"] = collection
        all_chunks.extend(recs)

    texts = [c["text"] for c in all_chunks]
    embs = embed_texts(texts)
    upsert_chunks(coll, all_chunks, embs)

    meta = {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "collection": collection,
        "pages": len(pages),
        "chunks": len(all_chunks),
        "already_indexed": False,
    }
    with open(processed_dir / f"{doc_id}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta
