"""Helpers for safely handling user-supplied names and paths.

Untrusted input (collection names, uploaded filenames) must never be used to
build filesystem paths without sanitization — otherwise a crafted value like
``../../etc`` or an absolute path can escape the intended directory.
"""
import hashlib
import hmac
import os
import re
import time
import unicodedata
from pathlib import Path

_FILENAME_RE = re.compile(r"[^A-Za-z0-9 ._-]")

MAX_IDENTIFIER_LENGTH = 128
MAX_FILENAME_LENGTH = 200

_IDENTIFIER_VALID_RE = re.compile(rf"^[A-Za-z0-9_-]{{1,{MAX_IDENTIFIER_LENGTH}}}$")

PDF_MAGIC = b"%PDF-"


def validate_identifier(value: str, *, default: str = "default") -> str:
    """Validate a collection/identifier name for safe use in filesystem paths and as
    an authorization scoping key.

    Returns `default` if `value` is empty/falsy. Otherwise returns `value` UNCHANGED
    if it already matches the safe character set, or raises ValueError. Deliberately
    does NOT coerce (e.g. replacing spaces with underscores) — coercion means two
    different client-supplied names can collide onto the same stored identifier
    (`"Confidential Reports"` and `"Confidential_Reports"` would both become
    `"Confidential_Reports"`), which is unacceptable when identifiers double as an
    access-control boundary. Rejecting path-traversal payloads outright is also
    strictly safer than the old behavior of stripping them into a plausible-looking
    but different safe token.
    """
    if not value:
        return default
    if not _IDENTIFIER_VALID_RE.match(value):
        raise ValueError(f"Invalid identifier: {value!r} (only letters, numbers, '_', '-' allowed)")
    return value


def sanitize_filename(filename: str) -> str:
    """Strip any path components and unsafe characters, forcing a .pdf extension."""
    name = os.path.basename((filename or "").strip())
    name = unicodedata.normalize("NFKD", name)
    name = _FILENAME_RE.sub("_", name)
    name = name.strip(". ")
    if not name:
        name = "document.pdf"
    if not name.lower().endswith(".pdf"):
        name = f"{name}.pdf"
    return name[:MAX_FILENAME_LENGTH]


def safe_join(base: Path, *parts: str) -> Path:
    """Join path parts under `base`, raising if the result would escape it."""
    base_resolved = Path(base).resolve()
    target = base_resolved.joinpath(*parts).resolve()
    if target != base_resolved and base_resolved not in target.parents:
        raise ValueError(f"Path traversal detected: {parts!r}")
    return target


def looks_like_pdf(header_bytes: bytes) -> bool:
    return header_bytes.startswith(PDF_MAGIC)


def sign_path(path: str, secret: str, ttl_seconds: int) -> tuple[str, int]:
    """Produce an HMAC signature + expiry for a presigned, time-limited URL."""
    expires = int(time.time()) + ttl_seconds
    signature = _sign(path, expires, secret)
    return signature, expires


def verify_signed_path(path: str, expires: int, signature: str, secret: str) -> bool:
    if not signature or time.time() > expires:
        return False
    expected = _sign(path, expires, secret)
    return hmac.compare_digest(expected, signature)


def _sign(path: str, expires: int, secret: str) -> str:
    msg = f"{path}:{expires}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
