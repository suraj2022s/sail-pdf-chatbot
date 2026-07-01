import urllib.parse as urlq
from typing import Dict, Iterator, List, Optional, Tuple

from backend.config import get_settings
from backend.models.llm_ollama import chat_ollama, chat_ollama_stream
from backend.rag.prompt import SYSTEM_PROMPT, build_user_message
from backend.utils.security import sanitize_filename, sign_path, validate_identifier

DONT_KNOW_ANSWER = "I don't know based on the provided PDFs."


def _safe_collection_for_link(collection: str, default: str) -> str:
    """Like validate_identifier, but never raises.

    `collection` here comes from already-retrieved, already-authorized chunk metadata
    (not fresh client input) — a citation link must still render even if that metadata
    is unexpectedly malformed, so this is defense-in-depth, not an authorization boundary.
    """
    try:
        return validate_identifier(collection, default=default)
    except ValueError:
        return default


def _build_href(doc_name: str, collection: str, page: int) -> str:
    settings = get_settings()
    backend_base = settings.backend_public_base.rstrip("/")
    coll = _safe_collection_for_link(collection, settings.default_collection)
    name = sanitize_filename(doc_name or "document.pdf")
    url_path = f"/pdfs/{coll}/{name}"

    query = ""
    if settings.auth_enabled:
        signature, expires = sign_path(url_path, settings.effective_link_secret, settings.pdf_link_ttl_seconds)
        query = f"?sig={signature}&exp={expires}"

    return f"{backend_base}{urlq.quote(url_path)}{query}#page={page}"


def build_sources(contexts: List[Dict]) -> List[Dict]:
    sources = []
    for c in contexts:
        doc = c.get("doc_name", c.get("doc_id", "DOC"))
        page = c.get("page")
        coll = c.get("collection", "default")
        href = _build_href(doc, coll, page) if (doc and page) else None
        sources.append({
            "doc_name": doc,
            "page": page,
            "snippet": (c.get("text", "")[:240] + "...") if c.get("text") else "",
            "href": href
        })
    return sources


def answer_question(
    question: str,
    contexts: List[Dict],
    temperature: float = 0.2,
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, List[Dict]]:
    if not contexts:
        return (DONT_KNOW_ANSWER, [])
    user_prompt = build_user_message(question, contexts, history=history)
    answer = chat_ollama(SYSTEM_PROMPT, user_prompt, temperature=temperature)
    return answer, build_sources(contexts)


def stream_answer(
    question: str,
    contexts: List[Dict],
    temperature: float = 0.2,
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Iterator[str], List[Dict]]:
    """Streaming counterpart to answer_question.

    Sources don't require an LLM call to compute, so they're available immediately
    alongside the token iterator rather than only after the stream is fully consumed.
    """
    if not contexts:
        def _dont_know() -> Iterator[str]:
            yield DONT_KNOW_ANSWER

        return _dont_know(), []
    user_prompt = build_user_message(question, contexts, history=history)
    token_iter = chat_ollama_stream(SYSTEM_PROMPT, user_prompt, temperature=temperature)
    return token_iter, build_sources(contexts)
