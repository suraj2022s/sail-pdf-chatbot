from typing import Dict, List, Optional

SYSTEM_PROMPT = """You are SAIL's on-prem PDF assistant. Answer using ONLY the supplied PDF context.
Rules:
- Cite pages like (DocName p.X) after each factual statement or paragraph.
- If the answer is not present in the context, say: 'I don't know based on the provided PDFs.'
- Prefer concise bullets, steps, and definitions. Be precise and neutral.
"""

# Mirrors the well-established "contextualize question" prompt used by LangChain's
# history-aware retriever: rewrite a follow-up into a standalone question, without
# answering it, so retrieval has something meaningful to embed/search on.
CONDENSE_QUESTION_SYSTEM_PROMPT = """Given a chat history and the latest user question which \
might reference context in the chat history, formulate a standalone question which can be \
understood without the chat history. Do NOT answer the question, just reformulate it if \
needed and otherwise return it as-is."""


def build_context_block(chunks: List[Dict]) -> str:
    lines = []
    for c in chunks:
        name = c.get("doc_name", c.get("doc_id", "DOC"))
        page = c.get("page", "?")
        text = c.get("text", "").strip().replace("\n", " ")
        snippet = text[:1200]
        lines.append(f"[Source: {name} p.{page}]\n{snippet}\n")
    return "\n".join(lines)


def build_history_block(history: List[Dict[str, str]]) -> str:
    """Render prior turns as 'User: .../Assistant: ...' lines, oldest first."""
    lines = []
    for turn in history:
        role_label = "User" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{role_label}: {turn.get('content', '').strip()}")
    return "\n".join(lines)


def build_condense_user_message(question: str, history: List[Dict[str, str]]) -> str:
    return f"""CHAT HISTORY:
{build_history_block(history)}

LATEST QUESTION:
{question}

STANDALONE QUESTION:"""


def build_user_message(question: str, chunks: List[Dict], history: Optional[List[Dict[str, str]]] = None) -> str:
    ctx = build_context_block(chunks)
    history_section = f"CHAT HISTORY:\n{build_history_block(history)}\n\n" if history else ""
    return f"""{history_section}CONTEXT:
{ctx}

USER QUESTION:
{question}

INSTRUCTIONS:
- Use only the CONTEXT.
- Include citations like (DocName p.X).
- If insufficient evidence, say you don't know.
"""
