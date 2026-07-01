import pytest

from backend.config import Settings, get_settings, reset_settings_cache


def test_defaults_are_sane():
    # API_KEYS is set in the test environment (see conftest.py), so it must be
    # explicitly cleared here to exercise the true "no keys configured" default.
    s = Settings(_env_file=None, API_KEYS="")
    assert s.app_port == 8000
    assert s.default_collection == "default"
    assert s.auth_enabled is False
    assert s.max_upload_bytes == 50 * 1024 * 1024


def test_cors_origins_list_parses_csv():
    s = Settings(_env_file=None, CORS_ALLOW_ORIGINS="http://a.com, http://b.com ,,")
    assert s.cors_origins_list == ["http://a.com", "http://b.com"]


def test_api_keys_set_parses_csv_and_strips():
    s = Settings(_env_file=None, API_KEYS=" key1 ,key2,,key1")
    assert s.api_keys_set == {"key1", "key2"}


def test_auth_enabled_true_when_keys_present():
    s = Settings(_env_file=None, API_KEYS="key1")
    assert s.auth_enabled is True


def test_empty_default_collection_falls_back():
    s = Settings(_env_file=None, DEFAULT_COLLECTION="")
    assert s.default_collection == "default"


def test_effective_link_secret_prefers_explicit_secret():
    s = Settings(_env_file=None, API_KEYS="key1", LINK_SIGNING_SECRET="explicit")
    assert s.effective_link_secret == "explicit"


def test_effective_link_secret_falls_back_to_api_key():
    s = Settings(_env_file=None, API_KEYS="zzz,aaa")
    assert s.effective_link_secret == "aaa"  # sorted() picks deterministically


def test_effective_link_secret_dev_fallback_when_no_auth():
    s = Settings(_env_file=None, API_KEYS="")
    assert "insecure" in s.effective_link_secret


def test_conversational_memory_defaults_are_sane():
    s = Settings(_env_file=None)
    assert s.history_condensation_enabled is True
    assert s.history_max_turns == 6
    assert s.condensation_temperature == 0.0
    assert s.condensation_max_tokens == 100


def test_history_max_turns_is_clamped():
    s = Settings(_env_file=None, HISTORY_MAX_TURNS=999)
    assert s.history_max_turns == 50
    s2 = Settings(_env_file=None, HISTORY_MAX_TURNS=-5)
    assert s2.history_max_turns == 0


# --- Fix 1: hard-fail on missing API_KEYS -----------------------------------


def test_allow_insecure_no_auth_defaults_false():
    s = Settings(_env_file=None, API_KEYS="")
    assert s.allow_insecure_no_auth is False


def test_get_settings_raises_when_auth_disabled_and_not_explicitly_allowed(monkeypatch):
    monkeypatch.setenv("API_KEYS", "")
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "false")
    reset_settings_cache()
    try:
        with pytest.raises(RuntimeError, match="API_KEYS"):
            get_settings()
    finally:
        reset_settings_cache()


def test_get_settings_allows_no_auth_when_explicitly_opted_in(monkeypatch):
    monkeypatch.setenv("API_KEYS", "")
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "true")
    reset_settings_cache()
    try:
        s = get_settings()
        assert s.auth_enabled is False
    finally:
        reset_settings_cache()


def test_get_settings_does_not_cache_a_failed_validation(monkeypatch):
    """Regression test: a RuntimeError from get_settings() must not poison the
    singleton - a later call with corrected env vars must re-validate from scratch,
    not silently return the earlier invalid, unauthenticated instance."""
    monkeypatch.setenv("API_KEYS", "")
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "false")
    reset_settings_cache()
    try:
        with pytest.raises(RuntimeError):
            get_settings()

        monkeypatch.setenv("API_KEYS", "a-valid-key")
        s = get_settings()
        assert s.auth_enabled is True
    finally:
        reset_settings_cache()


# --- Fix 3: OLLAMA_HOST locality guard ---------------------------------------


def test_require_local_llm_defaults_true():
    s = Settings(_env_file=None)
    assert s.require_local_llm is True


def test_require_local_llm_can_be_disabled():
    s = Settings(_env_file=None, REQUIRE_LOCAL_LLM="false")
    assert s.require_local_llm is False


# --- Fix 2: per-API-key collection scoping DSL -------------------------------


def test_api_key_scopes_bare_keys_get_full_access():
    s = Settings(_env_file=None, API_KEYS="key1,key2")
    assert s.api_key_scopes == {"key1": {"*"}, "key2": {"*"}}


def test_api_key_scopes_parses_plus_separated_collections():
    s = Settings(_env_file=None, API_KEYS="key1:CollA+CollB")
    assert s.api_key_scopes == {"key1": {"CollA", "CollB"}}


def test_api_key_scopes_explicit_star():
    s = Settings(_env_file=None, API_KEYS="key1:*")
    assert s.api_key_scopes == {"key1": {"*"}}


def test_api_key_scopes_mixed_dsl():
    s = Settings(_env_file=None, API_KEYS="key1:collA+collB,key2:*,key3")
    assert s.api_key_scopes == {"key1": {"collA", "collB"}, "key2": {"*"}, "key3": {"*"}}


def test_api_keys_set_ignores_scope_suffix():
    s = Settings(_env_file=None, API_KEYS="key1:CollA")
    assert s.api_keys_set == {"key1"}


def test_key_can_access_collection_full_access():
    s = Settings(_env_file=None, API_KEYS="key1")
    assert s.key_can_access_collection("key1", "anything") is True


def test_key_can_access_collection_scoped_allows_listed():
    s = Settings(_env_file=None, API_KEYS="key1:CollA")
    assert s.key_can_access_collection("key1", "CollA") is True


def test_key_can_access_collection_scoped_denies_unlisted():
    s = Settings(_env_file=None, API_KEYS="key1:CollA")
    assert s.key_can_access_collection("key1", "CollB") is False


def test_key_can_access_collection_unknown_key_denied():
    s = Settings(_env_file=None, API_KEYS="key1")
    assert s.key_can_access_collection("unknown", "anything") is False
