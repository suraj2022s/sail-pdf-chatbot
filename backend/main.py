import json
import logging
import secrets
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware

from backend.audit import log_audit_event
from backend.config import get_settings
from backend.jobs import job_store
from backend.logging_config import configure_logging, request_id_var
from backend.models.llm_ollama import ping_ollama
from backend.rag.answer import answer_question, stream_answer
from backend.rag.bm25_index import invalidate_bm25_index
from backend.rag.contextualize import condense_question
from backend.rag.ingest import ingest_pdf
from backend.rag.retriever import retrieve_context
from backend.rag.store import delete_document, ensure_client, get_collection, is_ready, list_documents
from backend.utils.network import is_local_host
from backend.utils.security import looks_like_pdf, safe_join, sanitize_filename, validate_identifier, verify_signed_path

configure_logging()
logger = logging.getLogger("sail_pdf_chatbot")

settings = get_settings()

if settings.require_local_llm and not is_local_host(settings.ollama_host):
    raise RuntimeError(
        f"OLLAMA_HOST={settings.ollama_host!r} does not resolve to a loopback or private "
        "address. PDF content sent to the LLM must never leave the premises. If this is a "
        "reviewed, intentional network topology, set REQUIRE_LOCAL_LLM=false to override."
    )

settings.raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
settings.index_dir.mkdir(parents=True, exist_ok=True)
ensure_client(str(settings.index_dir))

app = FastAPI(title="SAIL PDF Chatbot", version="2.0.0")

PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Required unless API_KEYS is unset")


class ApiKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        cfg = get_settings()
        if not cfg.auth_enabled or request.method == "OPTIONS" or request.url.path in PUBLIC_PATHS:
            return await call_next(request)

        if request.url.path.startswith("/pdfs/"):
            sig = request.query_params.get("sig", "")
            exp_raw = request.query_params.get("exp", "0")
            try:
                exp = int(exp_raw)
            except ValueError:
                exp = 0
            if verify_signed_path(request.url.path, exp, sig, cfg.effective_link_secret):
                return await call_next(request)
            return JSONResponse(status_code=403, content={"error": "forbidden", "detail": "Invalid or expired link"})

        api_key = request.headers.get("X-API-Key", "")
        matched_key = next((k for k in cfg.api_keys_set if secrets.compare_digest(api_key, k)), None)
        if matched_key is None:
            return JSONResponse(
                status_code=401, content={"error": "unauthorized", "detail": "Missing or invalid X-API-Key header"}
            )
        request.state.api_key = matched_key
        return await call_next(request)


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)
app.add_middleware(RequestIdMiddleware)
app.add_middleware(ApiKeyMiddleware)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    rid = request_id_var.get()
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"error": "internal_server_error", "request_id": rid})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": exc.errors()})


viewer_dir = Path("ui") / "viewer"
viewer_dir.mkdir(parents=True, exist_ok=True)
app.mount("/pdfs", StaticFiles(directory=str(settings.raw_pdfs_dir)), name="pdfs")
app.mount("/viewer", StaticFiles(directory=str(viewer_dir), html=True), name="viewer")


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    collection: Optional[str] = None
    top_k: int = Field(6, ge=1, le=20)
    history: List[ChatMessage] = Field(default_factory=list, max_length=50)


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict[str, Any]]


def _recent_history(history: List[ChatMessage], max_turns: int) -> List[Dict[str, str]]:
    """Server-side truncation to the most recent `max_turns` messages, converted to plain
    dicts for the prompt-building layer. Applied regardless of what the client sends, per
    HISTORY_MAX_TURNS — bounds context-window growth and condensation-call cost."""
    trimmed = history[-max_turns:] if max_turns > 0 else []
    return [{"role": m.role, "content": m.content} for m in trimmed]


def _require_collection_access(request: Request, collection: str) -> None:
    """Enforce per-API-key collection scoping (see Settings.api_key_scopes).

    No-op when auth is disabled entirely (only possible via the explicit
    ALLOW_INSECURE_NO_AUTH opt-out) — there's no key to scope against in that mode.
    """
    cfg = get_settings()
    if not cfg.auth_enabled:
        return
    api_key = getattr(request.state, "api_key", None)
    if api_key is None or not cfg.key_can_access_collection(api_key, collection):
        raise HTTPException(status_code=403, detail="Not authorized for this collection")


def _validate_collection(collection: Optional[str], default: str) -> str:
    try:
        return validate_identifier(collection or default, default=default)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid collection name")


@app.get("/health")
def health():
    checks = {"vector_store": is_ready(), "llm": ping_ollama()}
    status = "ok" if all(checks.values()) else "degraded"
    return {"status": status, "checks": checks}


@app.get("/collections", dependencies=[Security(api_key_header)])
def list_collections(request: Request):
    cfg = get_settings()
    cols = [p.name for p in cfg.raw_pdfs_dir.iterdir() if p.is_dir()] if cfg.raw_pdfs_dir.is_dir() else []
    cols = cols or [cfg.default_collection]
    if cfg.auth_enabled:
        api_key = getattr(request.state, "api_key", None)
        cols = [c for c in cols if cfg.key_can_access_collection(api_key, c)]
    return {"collections": cols}


@app.get("/collections/{collection}/documents", dependencies=[Security(api_key_header)])
def list_collection_documents(collection: str, request: Request):
    cfg = get_settings()
    safe_collection = _validate_collection(collection, cfg.default_collection)
    _require_collection_access(request, safe_collection)
    coll = get_collection(safe_collection)
    return {"collection": safe_collection, "documents": list_documents(coll)}


@app.delete("/collections/{collection}/documents/{doc_id}", dependencies=[Security(api_key_header)])
def delete_collection_document(collection: str, doc_id: str, request: Request):
    cfg = get_settings()
    safe_collection = _validate_collection(collection, cfg.default_collection)
    _require_collection_access(request, safe_collection)
    coll = get_collection(safe_collection)
    docs = {d["doc_id"]: d for d in list_documents(coll)}
    doc = docs.get(doc_id)
    if not doc:
        log_audit_event(
            "delete", "not_found", api_key=getattr(request.state, "api_key", None),
            collection=safe_collection, doc_id=doc_id,
        )
        raise HTTPException(status_code=404, detail="Document not found")

    delete_document(coll, doc_id)
    invalidate_bm25_index(safe_collection)
    try:
        raw_path = safe_join(cfg.raw_pdfs_dir / safe_collection, sanitize_filename(doc.get("doc_name") or ""))
        raw_path.unlink(missing_ok=True)
    except ValueError:
        logger.warning("Skipped deleting raw file for doc_id=%s due to unsafe path", doc_id)
    (cfg.processed_dir / f"{doc_id}.json").unlink(missing_ok=True)

    log_audit_event(
        "delete", "success", api_key=getattr(request.state, "api_key", None),
        collection=safe_collection, doc_id=doc_id,
    )
    return {"ok": True, "deleted": doc_id}


@app.get("/jobs/{job_id}", dependencies=[Security(api_key_header)])
def get_job(job_id: str, request: Request):
    job = job_store.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    cfg = get_settings()
    if cfg.auth_enabled:
        # 404 (not 403) here: a job id is an opaque, unguessable UUID rather than a
        # named/enumerable resource, so denying its existence is more appropriate than
        # openly confirming it exists but is off-limits.
        api_key = getattr(request.state, "api_key", None)
        if api_key is None or not cfg.key_can_access_collection(api_key, job.collection):
            raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


def _run_ingestion_job(job_id: str, pdf_path: str, collection: str, api_key: Optional[str]) -> None:
    # api_key is passed explicitly rather than read from request.state: BackgroundTasks
    # run after the response is sent and don't reliably carry request-scoped context.
    job_store.mark_running(job_id)
    try:
        meta = ingest_pdf(pdf_path, collection=collection)
        if not meta.get("already_indexed"):
            invalidate_bm25_index(collection)
        job_store.mark_done(job_id, meta)
        logger.info("Ingestion complete job_id=%s doc=%s", job_id, meta.get("doc_name"))
        log_audit_event(
            "upload", "success", api_key=api_key, collection=collection, doc_id=meta.get("doc_id"),
        )
    except Exception as e:
        logger.exception("Ingestion failed job_id=%s", job_id)
        job_store.mark_failed(job_id, str(e))
        log_audit_event("upload", "failure", api_key=api_key, collection=collection, detail=str(e))


async def _save_upload_safely(file: UploadFile, dest_path: Path, max_bytes: int) -> None:
    size = 0
    try:
        with open(dest_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413, detail=f"File exceeds max upload size of {max_bytes // (1024 * 1024)}MB"
                    )
                out.write(chunk)

        with open(dest_path, "rb") as f:
            header = f.read(len(b"%PDF-"))
        if not looks_like_pdf(header):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF")
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise


@app.post("/upload", dependencies=[Security(api_key_header)])
async def upload_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    collection: Optional[str] = Form(None),
):
    cfg = get_settings()
    safe_collection = _validate_collection(collection, cfg.default_collection)
    _require_collection_access(request, safe_collection)
    try:
        target_dir = safe_join(cfg.raw_pdfs_dir, safe_collection)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid collection name")
    target_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for f in files:
        safe_name = sanitize_filename(f.filename or "document.pdf")
        try:
            dest = safe_join(target_dir, safe_name)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid filename: {f.filename!r}")

        await _save_upload_safely(f, dest, cfg.max_upload_bytes)

        job = job_store.create(filename=safe_name, collection=safe_collection)
        background_tasks.add_task(
            _run_ingestion_job, job.id, str(dest), safe_collection, getattr(request.state, "api_key", None)
        )
        jobs.append(job.to_dict())

    return {"ok": True, "collection": safe_collection, "jobs": jobs}


@app.post("/chat", response_model=ChatResponse, dependencies=[Security(api_key_header)])
def chat(req: ChatRequest, request: Request):
    cfg = get_settings()
    safe_collection = _validate_collection(req.collection, cfg.default_collection)
    _require_collection_access(request, safe_collection)
    coll = get_collection(safe_collection)

    history = _recent_history(req.history, cfg.history_max_turns)
    retrieval_question = req.question
    if history and cfg.history_condensation_enabled:
        retrieval_question = condense_question(req.question, history)

    retrieved = retrieve_context(question=retrieval_question, collection=coll, top_k=req.top_k)
    ans, sources = answer_question(question=req.question, contexts=retrieved, history=history)
    log_audit_event("chat", "success", api_key=getattr(request.state, "api_key", None), collection=safe_collection)
    return ChatResponse(answer=ans, sources=sources)


@app.post("/chat/stream", dependencies=[Security(api_key_header)])
def chat_stream(req: ChatRequest, request: Request):
    """Streaming counterpart to /chat. Emits newline-delimited JSON events:

    {"type": "token", "content": "..."}   (one per generated token/chunk)
    {"type": "done", "sources": [...]}    (exactly once, at the end)

    /chat is left fully intact for existing callers (e.g. scripts/eval_qna.py) that
    expect a single JSON response.
    """
    cfg = get_settings()
    safe_collection = _validate_collection(req.collection, cfg.default_collection)
    _require_collection_access(request, safe_collection)
    coll = get_collection(safe_collection)

    history = _recent_history(req.history, cfg.history_max_turns)
    retrieval_question = req.question
    if history and cfg.history_condensation_enabled:
        retrieval_question = condense_question(req.question, history)

    retrieved = retrieve_context(question=retrieval_question, collection=coll, top_k=req.top_k)
    token_iter, sources = stream_answer(question=req.question, contexts=retrieved, history=history)
    log_audit_event("chat", "success", api_key=getattr(request.state, "api_key", None), collection=safe_collection)

    def event_stream():
        for token in token_iter:
            yield json.dumps({"type": "token", "content": token}) + "\n"
        yield json.dumps({"type": "done", "sources": sources}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
