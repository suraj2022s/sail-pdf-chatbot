from backend.rag.prompt import (
    build_condense_user_message,
    build_context_block,
    build_history_block,
    build_user_message,
)


def test_build_context_block_includes_citation_marker():
    chunks = [{"doc_name": "Report.pdf", "page": 4, "text": "Important finding."}]
    block = build_context_block(chunks)
    assert "[Source: Report.pdf p.4]" in block
    assert "Important finding." in block


def test_build_context_block_truncates_long_text():
    chunks = [{"doc_name": "Big.pdf", "page": 1, "text": "x" * 5000}]
    block = build_context_block(chunks)
    assert len(block) < 5000


def test_build_user_message_includes_question_and_context():
    chunks = [{"doc_name": "Report.pdf", "page": 1, "text": "Some fact."}]
    msg = build_user_message("What happened?", chunks)
    assert "What happened?" in msg
    assert "Some fact." in msg


def test_build_user_message_without_history_is_unchanged():
    chunks = [{"doc_name": "Report.pdf", "page": 1, "text": "Some fact."}]
    with_none = build_user_message("What happened?", chunks, history=None)
    without_arg = build_user_message("What happened?", chunks)
    assert with_none == without_arg
    assert "CHAT HISTORY" not in with_none


def test_build_user_message_includes_history_when_provided():
    chunks = [{"doc_name": "Report.pdf", "page": 1, "text": "Some fact."}]
    history = [{"role": "user", "content": "Earlier question"}, {"role": "assistant", "content": "Earlier answer"}]
    msg = build_user_message("Follow-up?", chunks, history=history)
    assert "CHAT HISTORY:" in msg
    assert "User: Earlier question" in msg
    assert "Assistant: Earlier answer" in msg
    assert msg.index("CHAT HISTORY:") < msg.index("CONTEXT:")


def test_build_history_block_labels_roles():
    block = build_history_block([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert block == "User: hi\nAssistant: hello"


def test_build_condense_user_message_includes_history_and_question():
    history = [{"role": "user", "content": "What is X?"}, {"role": "assistant", "content": "X is a widget."}]
    msg = build_condense_user_message("What color is it?", history)
    assert "What is X?" in msg
    assert "X is a widget." in msg
    assert "What color is it?" in msg
    assert "STANDALONE" in msg
