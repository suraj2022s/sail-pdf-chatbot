import json


def _parse_ndjson(text: str) -> list:
    return [json.loads(line) for line in text.strip().splitlines() if line.strip()]


def test_chat_stream_endpoint_returns_ndjson_tokens_then_sources(client, auth_headers, monkeypatch):
    fake_context = [{"text": "The sky is blue.", "doc_name": "science.pdf", "page": 2, "collection": "default"}]
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: fake_context)
    monkeypatch.setattr("backend.rag.answer.chat_ollama_stream", lambda *a, **k: iter(["Hello", " world"]))

    r = client.post(
        "/chat/stream", json={"question": "Why is the sky blue?", "collection": "default"}, headers=auth_headers
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/x-ndjson")

    events = _parse_ndjson(r.text)
    assert events[0] == {"type": "token", "content": "Hello"}
    assert events[1] == {"type": "token", "content": " world"}
    assert events[2]["type"] == "done"
    assert len(events[2]["sources"]) == 1
    assert events[2]["sources"][0]["doc_name"] == "science.pdf"


def test_chat_stream_with_no_context_yields_dont_know_message(client, auth_headers, monkeypatch):
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: [])

    r = client.post("/chat/stream", json={"question": "anything", "collection": "default"}, headers=auth_headers)
    assert r.status_code == 200

    events = _parse_ndjson(r.text)
    assert events[0] == {"type": "token", "content": "I don't know based on the provided PDFs."}
    assert events[1] == {"type": "done", "sources": []}


def test_chat_stream_requires_api_key(client):
    r = client.post("/chat/stream", json={"question": "hi"})
    assert r.status_code == 401


def test_chat_stream_with_empty_history_skips_condensation(client, auth_headers, monkeypatch):
    monkeypatch.setattr("backend.main.retrieve_context", lambda **kwargs: [])
    monkeypatch.setattr(
        "backend.main.condense_question", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not be called"))
    )
    r = client.post("/chat/stream", json={"question": "anything", "collection": "default"}, headers=auth_headers)
    assert r.status_code == 200


def test_chat_stream_with_history_condenses_before_retrieval(client, auth_headers, monkeypatch):
    monkeypatch.setattr("backend.main.condense_question", lambda question, history: "standalone question")
    captured = {}

    def fake_retrieve(**kwargs):
        captured["retrieval_question"] = kwargs.get("question")
        return [{"text": "fact", "doc_name": "a.pdf", "page": 1, "collection": "default"}]

    monkeypatch.setattr("backend.main.retrieve_context", fake_retrieve)
    monkeypatch.setattr("backend.rag.answer.chat_ollama_stream", lambda *a, **k: iter(["answer"]))
    history = [{"role": "user", "content": "What is X?"}, {"role": "assistant", "content": "X is a widget."}]
    r = client.post(
        "/chat/stream",
        json={"question": "What color is it?", "collection": "default", "history": history},
        headers=auth_headers,
    )
    assert r.status_code == 200
    assert captured["retrieval_question"] == "standalone question"
    events = _parse_ndjson(r.text)
    assert events[0] == {"type": "token", "content": "answer"}


def test_chat_stream_emits_audit_event(client, auth_headers, monkeypatch):
    monkeypatch.setattr(
        "backend.main.retrieve_context",
        lambda **kwargs: [{"text": "x", "doc_name": "a.pdf", "page": 1, "collection": "default"}],
    )
    monkeypatch.setattr("backend.rag.answer.chat_ollama_stream", lambda *a, **k: iter(["answer"]))
    events = []
    monkeypatch.setattr(
        "backend.main.log_audit_event",
        lambda action, outcome, **kw: events.append((action, outcome, kw)),
    )
    client.post("/chat/stream", json={"question": "hi", "collection": "default"}, headers=auth_headers)

    assert len(events) == 1
    action, outcome, kw = events[0]
    assert action == "chat"
    assert outcome == "success"
    assert kw["collection"] == "default"
