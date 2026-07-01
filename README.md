# SAIL PDF Chatbot (Local, On-Prem RAG)

Upload PDFs and chat with them locally. The app parses PDFs (with optional OCR), indexes them into a local vector
store, retrieves relevant passages, and a **local LLM (Ollama)** answers questions **with page-level citations**.
Everything runs on-prem — no document content ever leaves the host.

## Architecture

```
┌────────────┐   HTTP + X-API-Key   ┌──────────────┐        ┌──────────┐
│  Streamlit │ ───────────────────► │   FastAPI    │──────► │  Ollama  │  local LLM
│  UI (8501) │ ◄─────────────────── │ backend(8000)│        └──────────┘
└────────────┘   signed /pdfs link  │              │
                                     │  ┌────────┐  │        ┌──────────┐
                                     │  │ Chroma │◄─┼───────►│  disk    │  vector index
                                     │  └────────┘  │        └──────────┘
                                     └──────────────┘
```

- **backend/** — FastAPI service: upload, background ingestion, retrieval, chat, document management.
- **ui/** — Streamlit front-end (internal tool UI, talks to the backend over HTTP with an API key).
- **data/** — uploaded PDFs, extracted metadata, and the Chroma vector index (gitignored; treat as a data volume).

## Quick Start (local dev, no Docker)

### 0) Prerequisites
- Python 3.10+
- **Tesseract OCR** (optional; only if you set `OCR=1`)
- **Ollama**: https://ollama.com/download

### 1) Create a virtual environment and install dependencies
```bash
python -m venv .venv
# Windows
.\.venv\Scripts\Activate.ps1
# Linux/macOS
source .venv/bin/activate

pip install -r requirements-dev.txt   # includes runtime + test/lint tooling
```

### 2) Pull a local LLM
```bash
ollama serve
ollama pull llama3.1:8b-instruct-q4_K_M
```

### 3) Configure environment
```bash
cp .env.example .env          # Linux/macOS
Copy-Item .env.example .env   # Windows PowerShell
```
**Required**: generate an API key and set it as `API_KEYS` — the backend refuses to start without one (fail-safe
default; PDF confidentiality is a hard requirement for this app):
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```
```
API_KEYS=<paste the generated key here>
```
For solo localhost-only development where you intentionally don't want auth, set `ALLOW_INSECURE_NO_AUTH=true`
instead — but never use that in anything other than a throwaway local setup.

### 4) Run the backend
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### 5) Run the UI (separate terminal)
```bash
streamlit run ui/app_streamlit.py
```
- UI: http://localhost:8501 — paste your `API_KEYS` value into the sidebar "API Key" field.
- Backend: http://localhost:8000 (interactive docs at `/docs`).

### 6) Use it
- Pick or create a **Collection** (a named bucket of documents, e.g. one per department).
- Upload PDFs — each file is ingested as a background job; the UI polls until indexing finishes.
- Ask questions; answers include clickable, time-limited citation links back to the source page.
- Use "Manage documents" in the sidebar to see what's indexed and delete documents.

## Running with Docker (recommended for delivery/handoff)

```bash
cp .env.example .env   # API_KEYS is required - see Quick Start step 3
docker compose up --build
```
The `backend` container will crash-loop with a clear log line if `.env` lacks `API_KEYS` (or the explicit
`ALLOW_INSECURE_NO_AUTH=true` opt-out) — this is intentional, not a bug.

This starts three containers: `ollama` (LLM runtime), `backend` (FastAPI), `ui` (Streamlit). Pull a model into the
Ollama container once, the same way as local dev:
```bash
docker compose exec ollama ollama pull llama3.1:8b-instruct-q4_K_M
```
Data (uploaded PDFs, vector index, Ollama models, HF embedding model cache) persists in named Docker volumes across
restarts. To run backend/UI on GPU-accelerated Ollama, see Ollama's Docker GPU documentation and add the relevant
`deploy.resources` block to the `ollama` service.

## Configuration reference

All configuration is environment-driven (see `.env.example` for the full list with descriptions) and validated at
startup via `backend/config.py`. Key variables:

| Variable | Purpose |
|---|---|
| `API_KEYS` | Comma-separated API keys required via `X-API-Key`, each optionally scoped to specific collections (see "Access control" below). Backend refuses to start if unset unless `ALLOW_INSECURE_NO_AUTH=true`. |
| `ALLOW_INSECURE_NO_AUTH` | Explicit, localhost-only opt-out of the `API_KEYS` requirement. Never use outside throwaway local dev. |
| `CORS_ALLOW_ORIGINS` | Comma-separated browser origins allowed to call the API. |
| `MAX_UPLOAD_MB` | Hard cap on a single PDF upload size. |
| `OLLAMA_HOST`, `LLM_NAME` | Where to reach Ollama and which model to use. |
| `REQUIRE_LOCAL_LLM` | Backend refuses to start unless `OLLAMA_HOST` resolves to a loopback/private address — PDF content must never leave the premises. |
| `EMBED_MODEL` | sentence-transformers model used for embeddings (CPU-friendly default: `bge-small-en-v1.5`). |
| `OCR`, `TESSERACT_CMD` | Enable OCR for scanned PDFs. |
| `LINK_SIGNING_SECRET`, `PDF_LINK_TTL_SECONDS` | Signing key/expiry for citation links to `/pdfs/...`. |
| `HNSW_SEARCH_EF`, `HNSW_CONSTRUCTION_EF`, `HNSW_M` | Vector index recall tuning (see "Retrieval quality" below). |
| `HYBRID_RETRIEVAL_ENABLED`, `HYBRID_VECTOR_WEIGHT`, `HYBRID_CANDIDATE_K` | BM25 + vector hybrid search toggle/weighting. |
| `RERANKER_ENABLED`, `RERANKER_MODEL` | Cross-encoder reranking toggle/model. |
| `HISTORY_CONDENSATION_ENABLED`, `HISTORY_MAX_TURNS`, `CONDENSATION_TEMPERATURE`, `CONDENSATION_MAX_TOKENS` | Multi-turn follow-up question handling (see "Conversational memory" below). |

## Retrieval quality

The retrieval pipeline (`backend/rag/retriever.py`) has three layers, each independently toggleable via env vars for
instant rollback:

1. **Vector search** — cosine similarity over sentence-transformer embeddings (always on).
2. **Hybrid BM25 fusion** (`HYBRID_RETRIEVAL_ENABLED`) — blends in keyword scoring so exact-term queries (document
   codes, proper nouns) aren't missed just because they're semantically generic. Disable by setting it to `false` if
   you need to debug retrieval issues in isolation.
3. **Cross-encoder reranking** (`RERANKER_ENABLED`) — a slower, more precise second pass over the top candidates
   before cutting to the final `top_k`.

**HNSW tuning and migrating existing collections:** `HNSW_SEARCH_EF`/`HNSW_CONSTRUCTION_EF`/`HNSW_M` control the
underlying vector index's recall. Chroma only applies these settings when a collection is *created* — changing them
in `.env` has no effect on a collection that already exists on disk. After changing these values (or after upgrading
from a version of this app that didn't set them), migrate each existing collection once:
```bash
python -m scripts.reindex_collection --collection default
```
This is a one-time, offline-safe operation (delete + recreate + re-add, no re-embedding needed) with brief
unavailability for that specific collection during the swap. Skipping it is safe — the collection keeps working with
its old recall characteristics — but the fix won't take effect until you run it.

## Conversational memory

Follow-up questions ("what page is that on?", "explain that more") are handled with a condense-then-retrieve
pattern (`backend/rag/contextualize.py`), the same convention used by LangChain's history-aware retriever:

1. The client (Streamlit UI) sends prior turns as `history` on every `/chat` and `/chat/stream` request — the
   server itself is stateless and holds no per-session state.
2. If `history` is non-empty and `HISTORY_CONDENSATION_ENABLED=true` (default), one extra LLM call rewrites the
   latest question into a standalone question, used only for retrieval.
3. The final answer is always generated from the user's original wording, the retrieved context, and the
   (truncated) history — never the condensed question — so responses stay natural while still resolving references
   like "it" or "that document".
4. History is truncated server-side to `HISTORY_MAX_TURNS` recent messages regardless of what the client sends.

When there's no history (first turn, or any stateless single-shot caller such as `scripts/eval_qna.py`),
condensation is skipped entirely — zero added latency. Set `HISTORY_CONDENSATION_ENABLED=false` to disable the
extra LLM call instantly without a code change if it misbehaves; `HISTORY_MAX_TURNS=0` disables the feature
entirely (equivalent to today's stateless behavior).

## Access control

Every API key can be scoped to specific collections, so different departments/teams sharing one deployment can't
see each other's documents:
```
API_KEYS=finance-key:Finance+Payroll,readonly-key:*,legacy-key
```
- `finance-key` may only access the `Finance` and `Payroll` collections.
- `readonly-key` (`:*`) and `legacy-key` (no `:` suffix at all) both have full access — a bare key with no scope
  suffix is always full-access, so existing flat `API_KEYS=key1,key2,key3` configs keep working unchanged.
- Collection names must be exactly letters, digits, `_`, or `-` (validated, never silently rewritten — see
  `backend/utils/security.py::validate_identifier`). This is deliberate: earlier versions of this app *coerced*
  invalid names into a safe-looking token (e.g. both `"Confidential Reports"` and `"Confidential_Reports"` became
  `"Confidential_Reports"`), which could silently merge two collections a user believed were separate. An invalid
  name is now rejected with `400 Bad Request` instead.
- A request for a collection outside a key's scope gets `403 Forbidden` (or `404 Not Found` for `/jobs/{id}`,
  since a job id is an opaque, unguessable token rather than a named resource — denying its existence is more
  appropriate than confirming it exists but is off-limits).

## API overview

All endpoints except `/health`, `/docs`, `/openapi.json`, `/redoc` require an `X-API-Key` header when `API_KEYS` is
configured.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + dependency checks (vector store, LLM reachability). |
| GET | `/collections` | List collections. |
| POST | `/upload` | Upload one or more PDFs; returns a background job id per file. |
| GET | `/jobs/{job_id}` | Poll ingestion job status (`pending`/`running`/`done`/`failed`). |
| GET | `/collections/{collection}/documents` | List indexed documents in a collection. |
| DELETE | `/collections/{collection}/documents/{doc_id}` | Remove a document's chunks and underlying file. |
| POST | `/chat` | Ask a question (optionally with `history: [{"role","content"}, ...]` for follow-ups — see "Conversational memory"); returns an answer plus cited sources with links. |
| POST | `/chat/stream` | Same as `/chat`, but streams the answer as newline-delimited JSON token events, ending with a `{"type":"done","sources":[...]}` event. Used by the Streamlit UI by default (`STREAM_ANSWERS=1`). |

Full interactive schema: `GET /docs`.

## Security notes

PDF confidentiality is treated as a hard requirement throughout this app (built for a public-sector deployment
where documents must not be breached). Fail-safe defaults are used everywhere: refuse to start rather than run
insecurely, deny access rather than assume it, and validate rather than silently coerce untrusted input.

- **Authentication is mandatory**: the backend refuses to start without `API_KEYS` set (see "Access control" above
  for per-key scoping). The only bypass is the explicit, loudly-logged `ALLOW_INSECURE_NO_AUTH=true`, intended
  solely for throwaway local development.
- **Per-collection authorization**: every API key can be scoped to specific collections; a request outside a key's
  scope is denied, and `GET /collections` only ever lists collections the calling key can actually access.
- **Strict, non-coercing identifier validation**: collection names are validated against an allow-list character set
  and rejected (`400`) if they don't match — never silently rewritten. This closes both a path-traversal class of
  bug and a name-collision class of bug (two different names that used to coerce to the same stored identifier).
- **PDF content never leaves the premises**: the backend refuses to start unless `OLLAMA_HOST` resolves to a
  loopback or private-network address (`REQUIRE_LOCAL_LLM`, default on) — a misconfigured LLM endpoint can't
  silently exfiltrate document content to an external service.
- **Audit logging**: every upload, delete, and chat request emits a structured JSON audit event (on the `"audit"`
  logger, stdout, one line per event) recording the action, outcome, collection, doc id, a one-way fingerprint of
  the calling API key, and the request id — **never** the PDF content, question text, or answer text. Route/retain
  these per your organization's compliance policy (e.g. India's CERT-In log-retention directions, if applicable).
- **Upload validation**: PDFs are size-capped (`MAX_UPLOAD_MB`) and verified by magic bytes, not just extension.
- **Citation links**: `/pdfs/...` URLs are signed (HMAC) and expire (`PDF_LINK_TTL_SECONDS`), so a browser tab can
  open them directly without carrying the API key, and stale links stop working.
- **TLS**: the base `docker-compose.yml` serves plain HTTP, which is only acceptable for localhost-only development.
  Any networked deployment (even on SAIL's internal network) must apply the `docker-compose.tls.yml` overlay — see
  "TLS / HTTPS" below.
- **No secrets in git**: `.env` and `certs/` are gitignored; only `.env.example`/`certs/README.md` (no real values)
  are committed. Rotate any value that was ever shared before this change.
- Known limitation: job tracking and the Chroma client are in-process/in-memory — this is a single-instance
  deployment model. Horizontal scaling would need a shared job queue (e.g. Redis) and a networked vector DB.
- Known limitation: API keys are shared secrets, not per-user accounts — audit events identify *which key* was
  used, not *which person*. If per-person accountability is required, issue one key per person (via the scoping
  DSL) rather than sharing a single key across a team.

## TLS / HTTPS

The base `docker-compose.yml` binds the backend/UI directly with no TLS — acceptable only for localhost-only
development. Any deployment reachable over a network, even SAIL's internal network, must terminate TLS in front
of it:
```bash
# Place SAIL's internal CA-issued cert.pem/key.pem under ./certs (see certs/README.md) - do NOT
# use a public Let's Encrypt certificate for this internal/air-gapped-capable tool - then:
docker compose -f docker-compose.yml -f docker-compose.tls.yml up --build
```
This adds a Caddy reverse proxy terminating TLS and removes the backend/UI's direct host port bindings, so plain
HTTP is no longer reachable from outside the Docker network. Once TLS is fronting the app, also update:
- `BACKEND_PUBLIC_BASE` → `https://your-hostname` (otherwise citation links point at the wrong origin).
- `CORS_ALLOW_ORIGINS` → the new `https://` origin of the UI.

## Testing

Two-tier suite:

```bash
pip install -r requirements-dev.txt

# Fast suite (default): mocks the embedding model, reranker, and Ollama call — no network,
# no model downloads, no running Ollama instance required. This is what CI runs on every push/PR.
pytest -m "not eval" --cov=backend --cov-report=term-missing
ruff check backend ui scripts tests

# Eval suite: loads the REAL embedding + reranker models and measures actual retrieval
# quality (Hit@k / MRR) against a labeled question set (tests/eval/). Slower, and downloads
# models on first run if not already cached. Run manually or via the CI "eval" workflow_dispatch job.
pytest tests/eval -m eval
```

## Notes on Accuracy
- Uses **bge-small** embeddings (CPU-friendly) blended with BM25 keyword search and cross-encoder reranking (see
  "Retrieval quality" above) rather than cosine similarity alone.
- Prompts constrain the LLM to only use supplied context, with page citations.
- If nothing relevant was retrieved, it says "I don't know / not found in PDFs" instead of guessing.
- Re-uploading an identical PDF is a no-op (content-hash dedupe) rather than duplicating index entries.
- `tests/eval/` is a regression suite that measures actual retrieval accuracy against a labeled question set — run
  it after any change to chunking, embeddings, or retrieval logic.

## Offline / Air-gapped Environments
- Install Python wheels & models once on an internet-connected machine, then copy:
  - `~/.cache/huggingface/` (or the Docker `hf_cache` volume) for the sentence-transformers embedding model
    (`EMBED_MODEL`) and the cross-encoder reranker (`RERANKER_MODEL`, downloaded separately on first use if
    `RERANKER_ENABLED=true`)
  - Ollama model blobs (see Ollama docs) or the `ollama_models` Docker volume
- Set `HF_HOME` to point at a folder containing the offline models if not using the default cache location.

## Troubleshooting
- **Backend refuses to start: "API_KEYS is not set"** → this is intentional fail-safe behavior, not a bug. Generate
  a key (see Quick Start step 3) and set `API_KEYS`, or set `ALLOW_INSECURE_NO_AUTH=true` for throwaway local dev.
- **Backend refuses to start: "OLLAMA_HOST ... does not resolve to a loopback or private address"** → also
  intentional: PDF content must never leave the premises. Point `OLLAMA_HOST` at a local/internal Ollama instance,
  or set `REQUIRE_LOCAL_LLM=false` only after reviewing that your network topology is genuinely safe.
- **403 Forbidden on a collection you expect to access** → your API key is scoped to different collections (see
  "Access control"); check the `API_KEYS` DSL, not a code bug.
- **400 Bad Request on upload/chat with an unusual collection name** → collection names must be letters, digits,
  `_`, or `-` only; this is validated, not auto-corrected (see "Access control" for why).
- **Ollama connection error / `/health` shows `llm: false`** → ensure `ollama serve` is running and `OLLAMA_HOST`
  points to it (in Docker, this is `http://ollama:11434`, handled automatically by `docker-compose.yml`).
- **401 Unauthorized** → set the `X-API-Key` header (or the API Key field in the Streamlit sidebar) to a value from
  `API_KEYS`.
- **413 on upload** → file exceeds `MAX_UPLOAD_MB`; raise the limit or split the PDF.
- **No answers / hallucinations** → confirm the PDF was actually ingested (`GET /collections/{c}/documents`), try a
  smaller `top_k`, or ask a more specific question.
- **OCR needed** → install Tesseract, set `OCR=1`, and point `TESSERACT_CMD` at the binary (unset in Docker; the
  image already has `tesseract-ocr` on `PATH`).
- **A document I know is indexed isn't being retrieved** → confirm `HYBRID_RETRIEVAL_ENABLED=true` (helps with
  exact-term/keyword queries) and that you've run `scripts/reindex_collection.py` after any HNSW setting change (see
  "Retrieval quality"). `tests/eval/` can help diagnose whether it's a retrieval or generation issue.
- **Follow-up questions retrieve the wrong documents** → the condensation step may be rewriting the question
  poorly; try `HISTORY_CONDENSATION_ENABLED=false` to isolate whether it's a condensation or retrieval issue.
