"""Fixtures for the retrieval-quality eval suite.

Unlike the main test suite, this one deliberately uses the REAL embedding model (and,
where relevant, the real reranker) rather than mocks, because it exists to measure actual
retrieval quality. Kept in its own directory/marker (see pyproject.toml's `eval` marker)
so the default `pytest` run stays fast and offline.
"""
import json
import uuid
from pathlib import Path

import pytest
from pdf_builder import build_sample_pdf_bytes

from backend.rag.ingest import ingest_pdf
from backend.rag.store import get_collection

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def qna_set() -> list:
    with open(FIXTURES_DIR / "qna_set.json", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def eval_collection(tmp_path_factory):
    """Ingest the synthetic eval PDF through the real pipeline into an isolated collection."""
    pdf_dir = tmp_path_factory.mktemp("eval_pdfs")
    pdf_path = pdf_dir / "eval_sample.pdf"
    pdf_path.write_bytes(build_sample_pdf_bytes())

    collection_name = f"eval_{uuid.uuid4().hex[:8]}"
    ingest_pdf(str(pdf_path), collection=collection_name)
    return get_collection(collection_name)
