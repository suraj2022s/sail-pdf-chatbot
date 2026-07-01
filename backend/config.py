"""Centralized, validated application configuration.

All environment-driven configuration should be read through `get_settings()`
rather than scattered `os.getenv()` calls, so that defaults, types, and
validation live in exactly one place.
"""
import logging
from pathlib import Path
from typing import Dict, List, Set

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Server
    app_port: int = Field(8000, alias="APP_PORT")
    data_dir: Path = Field(Path("./data"), alias="DATA_DIR")
    index_dir: Path = Field(Path("./data/index"), alias="INDEX_DIR")
    default_collection: str = Field("default", alias="DEFAULT_COLLECTION")

    # OCR
    ocr: bool = Field(False, alias="OCR")
    tesseract_cmd: str = Field("", alias="TESSERACT_CMD")

    # LLM (Ollama)
    ollama_host: str = Field("http://127.0.0.1:11434", alias="OLLAMA_HOST")
    llm_name: str = Field("llama3.1:8b-instruct-q4_K_M", alias="LLM_NAME")
    llm_timeout_seconds: int = Field(120, alias="LLM_TIMEOUT_SECONDS")

    # Embeddings
    embed_model: str = Field("BAAI/bge-small-en-v1.5", alias="EMBED_MODEL")

    # Public base URL used to build clickable PDF citation links
    backend_public_base: str = Field("http://127.0.0.1:8000", alias="BACKEND_PUBLIC_BASE")

    # Security
    cors_allow_origins: str = Field(
        "http://localhost:8501,http://127.0.0.1:8501", alias="CORS_ALLOW_ORIGINS"
    )
    # Comma-separated API keys, each optionally scoped to specific collections:
    #   API_KEYS=key1:collA+collB,key2:*,key3
    # A bare key (no ':') or an explicit '*' means full access to every collection.
    # Empty = auth disabled, which get_settings() refuses to start with unless
    # ALLOW_INSECURE_NO_AUTH=true is explicitly set (see .env.example).
    api_keys: str = Field("", alias="API_KEYS")
    allow_insecure_no_auth: bool = Field(False, alias="ALLOW_INSECURE_NO_AUTH")
    max_upload_mb: int = Field(50, alias="MAX_UPLOAD_MB")
    link_signing_secret: str = Field("", alias="LINK_SIGNING_SECRET")
    pdf_link_ttl_seconds: int = Field(3600, alias="PDF_LINK_TTL_SECONDS")

    # PDF content must never leave the premises — refuse to start unless OLLAMA_HOST
    # resolves to a loopback/private address (see backend/utils/network.py::is_local_host).
    require_local_llm: bool = Field(True, alias="REQUIRE_LOCAL_LLM")

    # Retrieval quality: HNSW tuning (Chroma applies this metadata at collection
    # creation time only — see scripts/reindex_collection.py for migrating existing
    # collections after changing these).
    hnsw_search_ef: int = Field(100, alias="HNSW_SEARCH_EF")
    hnsw_construction_ef: int = Field(200, alias="HNSW_CONSTRUCTION_EF")
    hnsw_m: int = Field(16, alias="HNSW_M")

    # Retrieval quality: hybrid keyword (BM25) + vector search
    hybrid_retrieval_enabled: bool = Field(True, alias="HYBRID_RETRIEVAL_ENABLED")
    hybrid_vector_weight: float = Field(0.6, alias="HYBRID_VECTOR_WEIGHT")
    hybrid_candidate_k: int = Field(30, alias="HYBRID_CANDIDATE_K")

    # Retrieval quality: cross-encoder reranking
    reranker_enabled: bool = Field(True, alias="RERANKER_ENABLED")
    reranker_model: str = Field("cross-encoder/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL")

    # Conversational memory: multi-turn history support (condense-then-retrieve pattern).
    # HISTORY_MAX_TURNS=0 is a full kill switch (also disables condensation, since there's
    # never any history to condense from).
    history_condensation_enabled: bool = Field(True, alias="HISTORY_CONDENSATION_ENABLED")
    history_max_turns: int = Field(6, alias="HISTORY_MAX_TURNS")
    condensation_temperature: float = Field(0.0, alias="CONDENSATION_TEMPERATURE")
    condensation_max_tokens: int = Field(100, alias="CONDENSATION_MAX_TOKENS")

    @field_validator("default_collection")
    @classmethod
    def _default_collection_not_empty(cls, v: str) -> str:
        return v or "default"

    @field_validator("hybrid_vector_weight")
    @classmethod
    def _clamp_hybrid_vector_weight(cls, v: float) -> float:
        return max(0.0, min(1.0, v))

    @field_validator("history_max_turns")
    @classmethod
    def _clamp_history_max_turns(cls, v: int) -> int:
        return max(0, min(v, 50))

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def api_key_scopes(self) -> Dict[str, Set[str]]:
        """Parse API_KEYS into {key: allowed_collections}.

        Backward-compatible DSL: comma separates keys (unchanged from the old flat
        format); an optional `:collA+collB` suffix scopes a key to those collections;
        `*` (as the whole suffix) or no `:` suffix at all means full access. Malformed
        entries (e.g. an empty key before ':') are skipped with a warning rather than
        silently granted broader access than intended.
        """
        scopes: Dict[str, Set[str]] = {}
        for raw in self.api_keys.split(","):
            raw = raw.strip()
            if not raw:
                continue
            if ":" in raw:
                key, _, coll_spec = raw.partition(":")
                key = key.strip()
                if not key:
                    logger.warning("Skipping malformed API_KEYS entry (empty key before ':'): %r", raw)
                    continue
                coll_spec = coll_spec.strip()
                if coll_spec == "*" or not coll_spec:
                    scopes[key] = {"*"}
                else:
                    scopes[key] = {c.strip() for c in coll_spec.split("+") if c.strip()}
            else:
                scopes[raw] = {"*"}
        return scopes

    @property
    def api_keys_set(self) -> Set[str]:
        return set(self.api_key_scopes.keys())

    @property
    def auth_enabled(self) -> bool:
        return len(self.api_keys_set) > 0

    def key_can_access_collection(self, api_key: str, collection: str) -> bool:
        scopes = self.api_key_scopes.get(api_key)
        if scopes is None:
            return False
        return "*" in scopes or collection in scopes

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def raw_pdfs_dir(self) -> Path:
        return self.data_dir / "raw_pdfs"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    def candidate_k_for(self, top_k: int) -> int:
        """How many candidates to pull from the vector store before fusion/reranking.

        Widens the pool whenever a downstream stage (BM25 fusion or reranking) needs
        more than top_k to work with; otherwise just top_k, matching the old behavior.
        """
        if self.hybrid_retrieval_enabled or self.reranker_enabled:
            return max(top_k, self.hybrid_candidate_k)
        return top_k

    @property
    def effective_link_secret(self) -> str:
        """Secret used to sign short-lived /pdfs citation links.

        Falls back to the first configured API key so operators don't need
        to manage a second secret; if auth is disabled entirely this only
        protects against casual URL guessing, not a determined attacker.
        """
        if self.link_signing_secret:
            return self.link_signing_secret
        if self.api_keys_set:
            return sorted(self.api_keys_set)[0]
        return "dev-insecure-secret-set-API_KEYS-in-production"


_settings: "Settings | None" = None


def get_settings() -> Settings:
    """Return the process-wide Settings instance, constructing it on first use.

    Not using functools.lru_cache so tests can reset it deterministically via
    reset_settings_cache() after mutating environment variables.
    """
    global _settings
    if _settings is None:
        candidate = Settings()
        if not candidate.auth_enabled:
            if not candidate.allow_insecure_no_auth:
                # Deliberately do NOT assign to the global `_settings` here - if we did,
                # a failed validation would "stick", and a later call with corrected env
                # vars would keep returning this same invalid, unauthenticated instance
                # instead of re-validating from scratch.
                raise RuntimeError(
                    "API_KEYS is not set. Refusing to start without authentication (fail-safe "
                    "default). Generate a key with: "
                    'python -c "import secrets; print(secrets.token_urlsafe(32))" '
                    "and set API_KEYS in your .env. To intentionally run without auth "
                    "(localhost-only development), set ALLOW_INSECURE_NO_AUTH=true."
                )
            logger.warning(
                "ALLOW_INSECURE_NO_AUTH=true — the API is running WITHOUT authentication. "
                "This must never be used outside local development."
            )
        _settings = candidate
    return _settings


def reset_settings_cache() -> None:
    global _settings
    _settings = None
