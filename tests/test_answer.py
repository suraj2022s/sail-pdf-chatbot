from backend.rag.answer import DONT_KNOW_ANSWER, answer_question, build_sources, stream_answer


def test_build_sources_shape():
    contexts = [{"doc_name": "report.pdf", "page": 3, "collection": "default", "text": "some fact " * 50}]
    sources = build_sources(contexts)
    assert len(sources) == 1
    assert sources[0]["doc_name"] == "report.pdf"
    assert sources[0]["page"] == 3
    assert len(sources[0]["snippet"]) <= 243  # 240 chars + "..."
    assert sources[0]["href"] is not None


def test_answer_question_and_stream_answer_agree_on_sources_for_empty_context():
    answer, sources = answer_question("q", [])
    assert answer == DONT_KNOW_ANSWER
    assert sources == []

    token_iter, stream_sources = stream_answer("q", [])
    assert list(token_iter) == [DONT_KNOW_ANSWER]
    assert stream_sources == []


def test_answer_question_and_stream_answer_produce_same_sources_for_same_context(monkeypatch):
    monkeypatch.setattr("backend.rag.answer.chat_ollama", lambda *a, **k: "answer text")
    monkeypatch.setattr("backend.rag.answer.chat_ollama_stream", lambda *a, **k: iter(["answer", " text"]))

    contexts = [{"doc_name": "a.pdf", "page": 1, "collection": "default", "text": "x"}]
    _, sources_a = answer_question("q", contexts)
    token_iter, sources_b = stream_answer("q", contexts)
    assert list(token_iter) == ["answer", " text"]
    assert sources_a == sources_b


def test_answer_question_passes_history_to_prompt(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "backend.rag.answer.chat_ollama",
        lambda system_prompt, user_prompt, **k: captured.setdefault("user_prompt", user_prompt) or "answer",
    )
    contexts = [{"doc_name": "a.pdf", "page": 1, "collection": "default", "text": "x"}]
    history = [{"role": "user", "content": "earlier question text"}]
    answer_question("q", contexts, history=history)
    assert "earlier question text" in captured["user_prompt"]


def test_stream_answer_passes_history_to_prompt(monkeypatch):
    captured = {}

    def fake_stream(system_prompt, user_prompt, **k):
        captured["user_prompt"] = user_prompt
        return iter(["answer"])

    monkeypatch.setattr("backend.rag.answer.chat_ollama_stream", fake_stream)
    contexts = [{"doc_name": "a.pdf", "page": 1, "collection": "default", "text": "x"}]
    history = [{"role": "user", "content": "earlier question text"}]
    token_iter, _ = stream_answer("q", contexts, history=history)
    list(token_iter)  # drain the generator so fake_stream actually runs
    assert "earlier question text" in captured["user_prompt"]


def test_answer_question_without_history_is_backward_compatible(monkeypatch):
    monkeypatch.setattr("backend.rag.answer.chat_ollama", lambda *a, **k: "answer")
    contexts = [{"doc_name": "a.pdf", "page": 1, "collection": "default", "text": "x"}]
    answer, sources = answer_question("q", contexts)  # no history kwarg at all
    assert answer == "answer"
