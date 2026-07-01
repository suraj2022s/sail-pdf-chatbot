from backend.rag.chunkers import build_chunk_records, simple_overlap_chunks


def test_simple_overlap_chunks_empty_text():
    assert simple_overlap_chunks("") == []
    assert simple_overlap_chunks("   ") == []


def test_simple_overlap_chunks_single_chunk_when_short():
    chunks = simple_overlap_chunks("short text", max_chars=1200, overlap=150)
    assert chunks == ["short text"]


def test_simple_overlap_chunks_splits_and_overlaps():
    text = "a" * 3000
    chunks = simple_overlap_chunks(text, max_chars=1000, overlap=100)
    assert len(chunks) > 1
    # consecutive chunks overlap by `overlap` characters
    assert chunks[0][-100:] == chunks[1][:100]


def test_simple_overlap_chunks_terminates():
    # Regression guard: overlap >= max_chars must not cause an infinite loop.
    chunks = simple_overlap_chunks("a" * 500, max_chars=100, overlap=100)
    assert len(chunks) > 0


def test_build_chunk_records_fields():
    recs = build_chunk_records(doc_id="abc123", doc_name="report.pdf", page_no=3, page_text="hello world")
    assert len(recs) == 1
    rec = recs[0]
    assert rec["doc_id"] == "abc123"
    assert rec["doc_name"] == "report.pdf"
    assert rec["page"] == 3
    assert rec["chunk_idx"] == 0
    assert rec["text"] == "hello world"


def test_build_chunk_records_empty_page_yields_no_chunks():
    assert build_chunk_records(doc_id="x", doc_name="y.pdf", page_no=1, page_text="") == []
