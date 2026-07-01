from backend.config import get_settings
from backend.rag.contextualize import condense_question


def test_condense_question_calls_chat_ollama_with_condensation_prompt_and_settings(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "condensation_temperature", 0.0)
    monkeypatch.setattr(settings, "condensation_max_tokens", 100)

    captured = {}

    def fake_chat_ollama(system_prompt, user_prompt, temperature, max_tokens):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        captured["temperature"] = temperature
        captured["max_tokens"] = max_tokens
        return "What color is the widget?"

    monkeypatch.setattr("backend.rag.contextualize.chat_ollama", fake_chat_ollama)

    history = [{"role": "user", "content": "What is X?"}, {"role": "assistant", "content": "X is a widget."}]
    result = condense_question("What color is it?", history)

    assert result == "What color is the widget?"
    assert "reformulate" in captured["system_prompt"].lower() or "standalone" in captured["system_prompt"].lower()
    assert "What is X?" in captured["user_prompt"]
    assert "What color is it?" in captured["user_prompt"]
    assert captured["temperature"] == 0.0
    assert captured["max_tokens"] == 100


def test_condense_question_returns_llm_output_stripped(monkeypatch):
    monkeypatch.setattr("backend.rag.contextualize.chat_ollama", lambda *a, **k: "  What is X?  \n")
    result = condense_question("q", [{"role": "user", "content": "prior"}])
    assert result == "What is X?"


def test_condense_question_falls_back_to_original_on_empty_llm_output(monkeypatch):
    monkeypatch.setattr("backend.rag.contextualize.chat_ollama", lambda *a, **k: "")
    result = condense_question("original question", [{"role": "user", "content": "prior"}])
    assert result == "original question"


def test_condense_question_falls_back_to_original_on_llm_error(monkeypatch):
    monkeypatch.setattr(
        "backend.rag.contextualize.chat_ollama",
        lambda *a, **k: "[LLM Error: the local language model is unavailable. Please check that Ollama is running.]",
    )
    result = condense_question("original question", [{"role": "user", "content": "prior"}])
    assert result == "original question"
