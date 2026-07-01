"""Structured logging setup with per-request correlation IDs."""
import contextvars
import json
import logging
import sys

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class AuditJsonFormatter(logging.Formatter):
    """Serializes the nested `audit_payload` dict (see backend/audit.py) as one JSON
    line per event, with a timestamp added. Falls back to an empty payload if a stray
    log call on this logger doesn't carry one, rather than raising."""

    def format(self, record: logging.LogRecord) -> str:
        payload = dict(getattr(record, "audit_payload", {}) or {})
        payload["timestamp"] = self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}Z"
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RequestIdFilter())
    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] [req=%(request_id)s] %(message)s"
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers on reload
    root.handlers = [handler]

    # Quiet noisy third-party loggers a little
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

    # Dedicated audit logger: separate stream/format, never mixed with app logs, never
    # duplicated through the root handler above.
    audit_handler = logging.StreamHandler(sys.stdout)
    audit_handler.setFormatter(AuditJsonFormatter())
    audit_logger = logging.getLogger("audit")
    audit_logger.setLevel(logging.INFO)
    audit_logger.handlers = [audit_handler]
    audit_logger.propagate = False
