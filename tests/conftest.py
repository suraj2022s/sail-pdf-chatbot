import os
import sys
import tempfile
from pathlib import Path

# Env vars must be set BEFORE `backend.main` (and therefore `backend.config`)
# is imported anywhere, since Settings() reads them at construction time.
_TEST_DATA_DIR = tempfile.mkdtemp(prefix="sail_pdf_chatbot_test_")
os.environ["DATA_DIR"] = _TEST_DATA_DIR
os.environ["INDEX_DIR"] = str(Path(_TEST_DATA_DIR) / "index")
os.environ["API_KEYS"] = "test-key-123,scoped-key-456:scoped_test_collection"
os.environ["OLLAMA_HOST"] = "http://127.0.0.1:1"  # deliberately unreachable; tests mock the LLM call
os.environ["CORS_ALLOW_ORIGINS"] = "http://localhost:8501"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fitz  # noqa: E402  (PyMuPDF)
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402

AUTH_HEADERS = {"X-API-Key": "test-key-123"}
SCOPED_AUTH_HEADERS = {"X-API-Key": "scoped-key-456"}
SCOPED_TEST_COLLECTION = "scoped_test_collection"


@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def auth_headers():
    return dict(AUTH_HEADERS)


@pytest.fixture()
def scoped_auth_headers():
    """A key scoped to only SCOPED_TEST_COLLECTION (see API_KEYS above) — used to test
    per-key collection authorization."""
    return dict(SCOPED_AUTH_HEADERS)


@pytest.fixture()
def sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello from a test PDF. SAIL enterprise readiness check.")
    data = doc.tobytes()
    doc.close()
    return data
