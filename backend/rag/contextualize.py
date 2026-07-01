"""Condenses a follow-up question (which may reference chat history) into a standalone
question, before retrieval. Mirrors LangChain's history-aware-retriever convention.

Callers are responsible for skipping this entirely when there's no history (see
backend/main.py) — this function itself does not special-case that, keeping it a simple,
fully-testable unit that always does one thing: rewrite given history and reuse the
existing generic `chat_ollama` (no new low-level Ollama function, no new dependency).
"""
from typing import Dict, List

from backend.config import get_settings
from backend.models.llm_ollama import chat_ollama
from backend.rag.prompt import CONDENSE_QUESTION_SYSTEM_PROMPT, build_condense_user_message


def condense_question(question: str, history: List[Dict[str, str]]) -> str:
    """Rewrite `question` as a standalone question given `history`.

    Falls back to the original question if the LLM call fails or returns nothing usable.
    chat_ollama returns an inline "[LLM Error: ...]" string on failure rather than raising,
    so an empty-string check alone isn't enough — without the prefix check below, a
    condensation failure would silently corrupt the retrieval query with that error text.
    """
    settings = get_settings()
    user_prompt = build_condense_user_message(question, history)
    condensed = chat_ollama(
        CONDENSE_QUESTION_SYSTEM_PROMPT,
        user_prompt,
        temperature=settings.condensation_temperature,
        max_tokens=settings.condensation_max_tokens,
    ).strip()
    if not condensed or condensed.startswith("[LLM Error"):
        return question
    return condensed
