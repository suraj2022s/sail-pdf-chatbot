import os
from pathlib import Path

from backend.config import get_settings
from tests.conftest import SCOPED_TEST_COLLECTION

DATA_DIR = Path(os.environ["DATA_DIR"])


def _fake_embed(texts):
    return [[0.0] * 8 for _ in texts]


def test_health_is_public_and_reports_checks(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")
    assert body["checks"]["vector_store"] is True
    assert body["checks"]["llm"] is False  # OLLAMA_HOST is deliberately unreachable in tests


def test_docs_and_openapi_are_public(client):
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_protected_route_requires_api_key(client):
    r = client.get("/collections")
    assert r.status_code == 401


def test_protected_route_rejects_wrong_key(client):
    r = client.get("/collections", headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_protected_route_accepts_valid_key(client, auth_headers):
    r = client.get("/collections", headers=auth_headers)
    assert r.status_code == 200
    assert "collections" in r.json()


def test_upload_rejects_non_pdf_content(client, auth_headers):
    files = [("files", ("fake.pdf", b"not a real pdf", "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": "unit_test_badpdf"}, headers=auth_headers)
    assert r.status_code == 400


def test_upload_enforces_size_limit(client, auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    files = [("files", ("too_big.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": "unit_test_size"}, headers=auth_headers)
    assert r.status_code == 413
    # partial file must not be left behind
    assert not (DATA_DIR / "raw_pdfs" / "unit_test_size" / "too_big.pdf").exists()


def test_upload_ingest_job_and_document_lifecycle(client, auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    collection = "unit_test_lifecycle"

    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": collection}, headers=auth_headers)
    assert r.status_code == 200
    jobs = r.json()["jobs"]
    assert len(jobs) == 1
    job_id = jobs[0]["job_id"]

    # TestClient executes BackgroundTasks synchronously, so the job is already finished.
    job = client.get(f"/jobs/{job_id}", headers=auth_headers).json()
    assert job["status"] == "done"
    assert job["result"]["chunks"] > 0
    doc_id = job["result"]["doc_id"]

    docs = client.get(f"/collections/{collection}/documents", headers=auth_headers).json()["documents"]
    assert any(d["doc_id"] == doc_id for d in docs)

    # Re-uploading identical bytes should be idempotent, not duplicate chunks.
    r2 = client.post("/upload", files=files, data={"collection": collection}, headers=auth_headers)
    job2_id = r2.json()["jobs"][0]["job_id"]
    job2 = client.get(f"/jobs/{job2_id}", headers=auth_headers).json()
    assert job2["result"]["already_indexed"] is True

    # Delete removes both the index entries and the underlying file.
    del_resp = client.delete(f"/collections/{collection}/documents/{doc_id}", headers=auth_headers)
    assert del_resp.status_code == 200
    docs_after = client.get(f"/collections/{collection}/documents", headers=auth_headers).json()["documents"]
    assert not any(d["doc_id"] == doc_id for d in docs_after)
    assert not (DATA_DIR / "raw_pdfs" / collection / "report.pdf").exists()


def test_upload_and_delete_invalidate_bm25_cache(client, auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    invalidated = []
    monkeypatch.setattr("backend.main.invalidate_bm25_index", lambda collection: invalidated.append(collection))

    collection = "unit_test_bm25_invalidation"
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": collection}, headers=auth_headers)
    job_id = r.json()["jobs"][0]["job_id"]
    job = client.get(f"/jobs/{job_id}", headers=auth_headers).json()
    doc_id = job["result"]["doc_id"]

    assert invalidated == [collection]

    client.delete(f"/collections/{collection}/documents/{doc_id}", headers=auth_headers)
    assert invalidated == [collection, collection]


def test_upload_rejects_path_traversal_collection(client, auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": "../../evil"}, headers=auth_headers)
    assert r.status_code == 400
    assert not (DATA_DIR / "raw_pdfs" / "evil").exists()
    assert not (DATA_DIR.parent / "evil").exists()


def test_delete_unknown_document_returns_404(client, auth_headers):
    r = client.delete("/collections/default/documents/doesnotexist", headers=auth_headers)
    assert r.status_code == 404


def test_chat_without_matching_context_says_dont_know(client, auth_headers, monkeypatch):
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: [])
    r = client.post(
        "/chat", json={"question": "What is the meaning of life?", "collection": "default"}, headers=auth_headers
    )
    assert r.status_code == 200
    body = r.json()
    assert "don't know" in body["answer"].lower()
    assert body["sources"] == []


def test_chat_with_context_returns_signed_source_links(client, auth_headers, monkeypatch):
    fake_context = [
        {
            "text": "The sky is blue because of Rayleigh scattering.",
            "doc_name": "science.pdf",
            "page": 2,
            "collection": "default",
        }
    ]
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: fake_context)
    monkeypatch.setattr("backend.rag.answer.chat_ollama", lambda *a, **k: "It's Rayleigh scattering (science.pdf p.2)")

    r = client.post("/chat", json={"question": "Why is the sky blue?", "collection": "default"}, headers=auth_headers)
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "It's Rayleigh scattering (science.pdf p.2)"
    assert len(body["sources"]) == 1
    href = body["sources"][0]["href"]
    assert "sig=" in href and "exp=" in href


def test_chat_rejects_empty_question(client, auth_headers):
    r = client.post("/chat", json={"question": "", "collection": "default"}, headers=auth_headers)
    assert r.status_code == 422


def test_chat_rejects_out_of_range_top_k(client, auth_headers):
    r = client.post("/chat", json={"question": "hi", "top_k": 999}, headers=auth_headers)
    assert r.status_code == 422


def test_chat_with_empty_history_skips_condensation(client, auth_headers, monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured["question"] = kwargs.get("question")
        return []

    monkeypatch.setattr("backend.main.retrieve_context", fake_retrieve)
    monkeypatch.setattr(
        "backend.main.condense_question", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called"))
    )
    r = client.post("/chat", json={"question": "What is X?", "collection": "default"}, headers=auth_headers)
    assert r.status_code == 200
    assert captured["question"] == "What is X?"


def test_chat_with_history_condenses_before_retrieval(client, auth_headers, monkeypatch):
    monkeypatch.setattr("backend.main.condense_question", lambda question, history: "standalone question")
    captured = {}

    def fake_retrieve(**kwargs):
        captured["retrieval_question"] = kwargs.get("question")
        return [{"text": "fact", "doc_name": "a.pdf", "page": 1, "collection": "default"}]

    def fake_chat_ollama(system_prompt, user_prompt, **k):
        captured["final_prompt"] = user_prompt
        return "answer"

    monkeypatch.setattr("backend.main.retrieve_context", fake_retrieve)
    monkeypatch.setattr("backend.rag.answer.chat_ollama", fake_chat_ollama)
    history = [{"role": "user", "content": "What is X?"}, {"role": "assistant", "content": "X is a widget."}]
    r = client.post(
        "/chat",
        json={"question": "What color is it?", "collection": "default", "history": history},
        headers=auth_headers,
    )
    assert r.status_code == 200
    assert captured["retrieval_question"] == "standalone question"
    # The final answer prompt is built from the ORIGINAL question, not the condensed one.
    assert "What color is it?" in captured["final_prompt"]


def test_chat_respects_history_condensation_enabled_false(client, auth_headers, monkeypatch):
    monkeypatch.setattr(get_settings(), "history_condensation_enabled", False)
    monkeypatch.setattr(
        "backend.main.condense_question", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called"))
    )
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: [])
    history = [{"role": "user", "content": "What is X?"}, {"role": "assistant", "content": "X is a widget."}]
    r = client.post(
        "/chat", json={"question": "What color is it?", "collection": "default", "history": history},
        headers=auth_headers,
    )
    assert r.status_code == 200


def test_chat_truncates_history_to_configured_max_turns(client, auth_headers, monkeypatch):
    monkeypatch.setattr(get_settings(), "history_max_turns", 2)
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: [])
    history = [{"role": "user", "content": f"turn number {i}"} for i in range(5)]
    captured = {}

    def fake_condense(question, history):
        captured["history"] = history
        return question

    monkeypatch.setattr("backend.main.condense_question", fake_condense)
    r = client.post(
        "/chat", json={"question": "q", "collection": "default", "history": history}, headers=auth_headers
    )
    assert r.status_code == 200
    assert len(captured["history"]) == 2
    assert captured["history"][-1]["content"] == "turn number 4"


def test_chat_rejects_invalid_history_role(client, auth_headers):
    r = client.post(
        "/chat",
        json={"question": "q", "history": [{"role": "system", "content": "x"}]},
        headers=auth_headers,
    )
    assert r.status_code == 422


def test_chat_rejects_oversized_history(client, auth_headers):
    history = [{"role": "user", "content": "x"} for _ in range(51)]
    r = client.post("/chat", json={"question": "q", "history": history}, headers=auth_headers)
    assert r.status_code == 422


# --- Per-API-key collection scoping (Fix 2) ---------------------------------


def test_scoped_key_can_access_its_own_collection(client, scoped_auth_headers):
    r = client.get(f"/collections/{SCOPED_TEST_COLLECTION}/documents", headers=scoped_auth_headers)
    assert r.status_code == 200


def test_scoped_key_denied_other_collection(client, scoped_auth_headers):
    r = client.get("/collections/some_other_collection/documents", headers=scoped_auth_headers)
    assert r.status_code == 403


def test_scoped_key_denied_on_upload_to_other_collection(client, scoped_auth_headers, sample_pdf_bytes):
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post(
        "/upload", files=files, data={"collection": "some_other_collection"}, headers=scoped_auth_headers
    )
    assert r.status_code == 403


def test_scoped_key_denied_on_chat_to_other_collection(client, scoped_auth_headers):
    r = client.post(
        "/chat", json={"question": "hi", "collection": "some_other_collection"}, headers=scoped_auth_headers
    )
    assert r.status_code == 403


def test_full_access_key_sees_newly_created_collection_in_list(
    client, auth_headers, sample_pdf_bytes, monkeypatch
):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    client.post("/upload", files=files, data={"collection": "unit_test_collections_listing"}, headers=auth_headers)

    r = client.get("/collections", headers=auth_headers)
    assert r.status_code == 200
    assert "unit_test_collections_listing" in r.json()["collections"]


def test_scoped_key_collections_list_never_shows_other_collections(
    client, auth_headers, scoped_auth_headers, sample_pdf_bytes, monkeypatch
):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    client.post("/upload", files=files, data={"collection": "unit_test_collections_listing_2"}, headers=auth_headers)

    r = client.get("/collections", headers=scoped_auth_headers)
    assert r.status_code == 200
    assert "unit_test_collections_listing_2" not in r.json()["collections"]


def test_jobs_endpoint_404s_for_wrong_scope(client, auth_headers, scoped_auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": "unit_test_job_scope"}, headers=auth_headers)
    job_id = r.json()["jobs"][0]["job_id"]

    # The full-access key that created the job can read it...
    assert client.get(f"/jobs/{job_id}", headers=auth_headers).status_code == 200
    # ...but a key scoped to a different collection gets a 404, not a 403 (opaque token).
    assert client.get(f"/jobs/{job_id}", headers=scoped_auth_headers).status_code == 404


# --- Audit logging (Fix 4) ---------------------------------------------------


def test_upload_emits_audit_event_on_success(client, auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    events = []
    monkeypatch.setattr(
        "backend.main.log_audit_event",
        lambda action, outcome, **kw: events.append((action, outcome, kw)),
    )
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    client.post("/upload", files=files, data={"collection": "unit_test_audit_upload"}, headers=auth_headers)

    assert len(events) == 1
    action, outcome, kw = events[0]
    assert action == "upload"
    assert outcome == "success"
    assert kw["collection"] == "unit_test_audit_upload"
    assert kw["doc_id"]


def test_delete_emits_audit_event(client, auth_headers, sample_pdf_bytes, monkeypatch):
    monkeypatch.setattr("backend.rag.ingest.embed_texts", _fake_embed)
    files = [("files", ("report.pdf", sample_pdf_bytes, "application/pdf"))]
    r = client.post("/upload", files=files, data={"collection": "unit_test_audit_delete"}, headers=auth_headers)
    job = client.get(f"/jobs/{r.json()['jobs'][0]['job_id']}", headers=auth_headers).json()
    doc_id = job["result"]["doc_id"]

    events = []
    monkeypatch.setattr(
        "backend.main.log_audit_event",
        lambda action, outcome, **kw: events.append((action, outcome, kw)),
    )
    client.delete(f"/collections/unit_test_audit_delete/documents/{doc_id}", headers=auth_headers)
    client.delete(f"/collections/unit_test_audit_delete/documents/{doc_id}", headers=auth_headers)

    delete_events = [(action, outcome, kw) for action, outcome, kw in events if action == "delete"]
    assert [outcome for _, outcome, _ in delete_events] == ["success", "not_found"]
    assert delete_events[0][2]["collection"] == "unit_test_audit_delete"
    assert delete_events[0][2]["doc_id"] == doc_id


def test_chat_emits_audit_event_without_question_or_answer_content(client, auth_headers, monkeypatch):
    distinctive_question = "What is the super-secret-sauce-recipe-XYZ123?"
    distinctive_answer = "The recipe involves unobtainium-and-flux-capacitor-9000."
    monkeypatch.setattr(
        "backend.main.retrieve_context",
        lambda **kwargs: [{"text": "x", "doc_name": "a.pdf", "page": 1, "collection": "default"}],
    )
    monkeypatch.setattr("backend.rag.answer.chat_ollama", lambda *a, **k: distinctive_answer)
    events = []
    monkeypatch.setattr(
        "backend.main.log_audit_event",
        lambda action, outcome, **kw: events.append((action, outcome, kw)),
    )
    client.post("/chat", json={"question": distinctive_question, "collection": "default"}, headers=auth_headers)

    assert len(events) == 1
    action, outcome, kw = events[0]
    assert action == "chat"
    assert outcome == "success"
    assert distinctive_question not in str(kw.values())
    assert distinctive_answer not in str(kw.values())
