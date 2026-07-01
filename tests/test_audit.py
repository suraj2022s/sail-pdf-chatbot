import inspect
import logging

from backend.audit import fingerprint_api_key, log_audit_event
from backend.logging_config import configure_logging


def test_fingerprint_api_key_is_one_way_and_stable():
    fp1 = fingerprint_api_key("super-secret-key")
    fp2 = fingerprint_api_key("super-secret-key")
    assert fp1 == fp2
    assert "super-secret-key" not in fp1
    assert len(fp1) == 12


def test_fingerprint_api_key_handles_none():
    assert fingerprint_api_key("") == "anonymous"
    assert fingerprint_api_key(None) == "anonymous"


def test_log_audit_event_emits_expected_fields():
    logger = logging.getLogger("audit")
    records = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record)
    logger.addHandler(handler)
    try:
        log_audit_event(
            "upload", "success", api_key="raw-secret-key", collection="finance", doc_id="abc123"
        )
    finally:
        logger.removeHandler(handler)

    assert len(records) == 1
    payload = records[0].audit_payload
    assert payload["action"] == "upload"
    assert payload["outcome"] == "success"
    assert payload["collection"] == "finance"
    assert payload["doc_id"] == "abc123"
    assert "api_key_fingerprint" in payload
    assert "request_id" in payload
    # The raw key must never appear anywhere in the payload's values.
    assert "raw-secret-key" not in str(payload.values())


def test_log_audit_event_has_no_question_or_answer_parameter():
    """Structural guard: the function signature itself is the enforcement mechanism
    for 'never log document content' - this catches a future accidental regression
    even if no current call site passes content."""
    params = inspect.signature(log_audit_event).parameters
    assert "question" not in params
    assert "answer" not in params
    assert "content" not in params
    assert "text" not in params


def test_audit_logger_does_not_propagate_to_root():
    configure_logging()
    assert logging.getLogger("audit").propagate is False
