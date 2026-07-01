"""Audit trail: who did what, when.

Deliberately separate from the application logger (backend/logging_config.py configures
a dedicated "audit" logger with its own JSON formatter and propagate=False) so audit
records can be routed/retained per compliance policy without depending on general app
log configuration.

HARD RULE: never log PDF content, question text, or answer text here - only metadata
(action, outcome, collection, doc_id, a one-way API key fingerprint, request id).
log_audit_event()'s signature deliberately has no "question"/"answer"/"content"
parameter at all - that absence is itself the enforcement mechanism.
"""
import hashlib
import logging
from typing import Optional

from backend.logging_config import request_id_var

_audit_logger = logging.getLogger("audit")


def fingerprint_api_key(api_key: str) -> str:
    """One-way, non-reversible identifier for an API key, safe to put in logs."""
    if not api_key:
        return "anonymous"
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


def log_audit_event(
    action: str,
    outcome: str,
    *,
    api_key: Optional[str] = None,
    collection: Optional[str] = None,
    doc_id: Optional[str] = None,
    **extra_fields,
) -> None:
    payload = {
        "action": action,
        "outcome": outcome,
        "api_key_fingerprint": fingerprint_api_key(api_key or ""),
        "collection": collection,
        "doc_id": doc_id,
        "request_id": request_id_var.get(),
        **extra_fields,
    }
    # Nested under one "audit_payload" key rather than passed as individual top-level
    # `extra` kwargs: several plausible field names (notably "filename") collide with
    # reserved LogRecord attributes and raise KeyError if used directly.
    _audit_logger.info("audit_event", extra={"audit_payload": payload})
