import pytest

from backend.utils.security import (
    MAX_IDENTIFIER_LENGTH,
    looks_like_pdf,
    safe_join,
    sanitize_filename,
    sign_path,
    validate_identifier,
    verify_signed_path,
)


def test_validate_identifier_rejects_traversal():
    # Rejecting outright is strictly safer than the old coerce-to-"evil" behavior -
    # no transformation means no way for two different inputs to collide.
    with pytest.raises(ValueError):
        validate_identifier("../../evil")


def test_validate_identifier_empty_falls_back_to_default():
    assert validate_identifier("", default="default") == "default"


def test_validate_identifier_dots_only_is_rejected():
    # No longer silently falls back - dots aren't in the safe charset, so this is now
    # a rejection, not a coercion.
    with pytest.raises(ValueError):
        validate_identifier("...", default="default")


def test_validate_identifier_keeps_safe_names():
    assert validate_identifier("Finance-Reports_2026") == "Finance-Reports_2026"


def test_validate_identifier_rejects_spaces():
    # The actual collision-avoidance case: "Confidential Reports" and
    # "Confidential_Reports" must NOT both resolve to the same stored identifier.
    with pytest.raises(ValueError):
        validate_identifier("Confidential Reports")


def test_validate_identifier_rejects_overlong():
    with pytest.raises(ValueError):
        validate_identifier("a" * (MAX_IDENTIFIER_LENGTH + 1))


def test_validate_identifier_accepts_max_length():
    name = "a" * MAX_IDENTIFIER_LENGTH
    assert validate_identifier(name) == name


def test_sanitize_filename_strips_directories():
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"


def test_sanitize_filename_forces_pdf_extension():
    assert sanitize_filename("report").endswith(".pdf")


def test_sanitize_filename_handles_empty():
    assert sanitize_filename("") == "document.pdf"


def test_safe_join_allows_nested_path(tmp_path):
    result = safe_join(tmp_path, "sub", "file.pdf")
    assert str(result).startswith(str(tmp_path.resolve()))


def test_safe_join_rejects_escape_via_dotdot(tmp_path):
    with pytest.raises(ValueError):
        safe_join(tmp_path, "..", "..", "outside.pdf")


def test_safe_join_rejects_absolute_override(tmp_path):
    escape_target = str(tmp_path.parent / "other_dir" / "file.pdf")
    with pytest.raises(ValueError):
        safe_join(tmp_path, escape_target)


def test_looks_like_pdf():
    assert looks_like_pdf(b"%PDF-1.7\n...")
    assert not looks_like_pdf(b"not a pdf")


def test_sign_and_verify_round_trip():
    sig, exp = sign_path("/pdfs/default/report.pdf", secret="s3cret", ttl_seconds=60)
    assert verify_signed_path("/pdfs/default/report.pdf", exp, sig, secret="s3cret")


def test_verify_rejects_tampered_signature():
    sig, exp = sign_path("/pdfs/default/report.pdf", secret="s3cret", ttl_seconds=60)
    assert not verify_signed_path("/pdfs/default/report.pdf", exp, sig + "x", secret="s3cret")


def test_verify_rejects_wrong_path():
    sig, exp = sign_path("/pdfs/default/report.pdf", secret="s3cret", ttl_seconds=60)
    assert not verify_signed_path("/pdfs/default/other.pdf", exp, sig, secret="s3cret")


def test_verify_rejects_expired_link():
    # ttl_seconds negative => the token is already expired the moment it's minted,
    # but its signature is still internally consistent with that expiry.
    sig, exp = sign_path("/pdfs/default/report.pdf", secret="s3cret", ttl_seconds=-10)
    assert not verify_signed_path("/pdfs/default/report.pdf", exp, sig, secret="s3cret")
