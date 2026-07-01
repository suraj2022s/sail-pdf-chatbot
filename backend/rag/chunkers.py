from typing import Dict, List


def simple_overlap_chunks(text: str, max_chars: int = 1200, overlap: int = 150) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if overlap >= max_chars:
        # Guard against a zero/negative advance per iteration, which would
        # otherwise loop forever (start never progresses past `end - overlap`).
        overlap = max(0, max_chars - 1)
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def build_chunk_records(doc_id: str, doc_name: str, page_no: int, page_text: str) -> List[Dict]:
    # One could do heading-aware splitting; here is a robust default
    parts = simple_overlap_chunks(page_text, max_chars=1200, overlap=150)
    recs = []
    for i, chunk in enumerate(parts):
        recs.append({
            "doc_id": doc_id,
            "doc_name": doc_name,
            "page": page_no,
            "chunk_idx": i,
            "text": chunk
        })
    return recs
