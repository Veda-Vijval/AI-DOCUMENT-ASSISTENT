"""FastAPI server, REST API endpoints, pipeline orchestration, and static UI hosting.

Every RAG stage is timed explicitly (`extract_ms`, `chunk_ms`, `embed_ms`) and logged
to the persistent Audit Trail so users and reviewers can inspect the full lifecycle
of every uploaded document and every Q&A response.
"""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import config
from audit_logger import AuditLogger
from chunker import chunk_document
from extractor import ExtractionError, extract_document_with_page_count
from llm_service import generate_answer_with_meta, summarize_document_with_meta
from models import (
    DocumentRecord,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    SummaryRequest,
    SummaryResponse,
)
from vector_store import LocalVectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ai_document_assistant")

app = FastAPI(
    title="AI Document Assistant",
    description="Simple, transparent, and auditable RAG system for grounded document Q&A.",
    version="1.0.0",
)

# Mount static assets (`static/app.js`, etc.)
if config.STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")

# ---------------------------------------------------------------------------
# Runtime Storage State (Reconfigurable for isolated automated testing)
# ---------------------------------------------------------------------------
_upload_dir: Path = config.UPLOAD_DIR
vector_store: LocalVectorStore = LocalVectorStore(
    vector_dir=config.VECTOR_DIR,
    upload_dir=config.UPLOAD_DIR,
)
audit_logger: AuditLogger = AuditLogger(log_path=config.AUDIT_LOG_PATH)
# In-memory cache for generated summaries keyed by (doc_id, style, active_mode)
_summary_cache: dict[tuple[str, str, str], SummaryResponse] = {}


def _invalidate_summary_cache(doc_id: str) -> None:
    """Remove all cached summary entries belonging to `doc_id`."""
    stale_keys = [key for key in _summary_cache if key[0] == doc_id]
    for key in stale_keys:
        _summary_cache.pop(key, None)


def configure_storage(data_dir: Path, api_key: Optional[str] = None) -> None:
    """Rebind local storage directories cleanly (used by pytest to isolate test data)."""
    global _upload_dir, vector_store, audit_logger
    _summary_cache.clear()
    target_data = Path(data_dir)
    _upload_dir = target_data / "uploads"
    target_vector = target_data / "vector_store"
    target_audit = target_data / "audit_log.json"

    config.ensure_directories(
        data_dir=target_data,
        upload_dir=_upload_dir,
        vector_dir=target_vector,
    )
    vector_store = LocalVectorStore(
        vector_dir=target_vector,
        upload_dir=_upload_dir,
        api_key=api_key,
    )
    audit_logger = AuditLogger(log_path=target_audit)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_doc_id() -> str:
    """Generate a compact 12-character document identifier (e.g., doc_a1b2c3d4)."""
    return f"doc_{uuid.uuid4().hex[:8]}"


def _ingest_saved_file(
    saved_path: Path,
    original_filename: str,
    doc_id: str,
    file_size_bytes: int,
) -> tuple[DocumentRecord, dict[str, int], Optional[str]]:
    """Run the explicit 4-stage RAG ingestion pipeline and return timings."""
    # Stage 1: Extract text page-by-page
    t0 = time.perf_counter()
    pages, total_pages = extract_document_with_page_count(saved_path)
    extract_ms = max(1, round((time.perf_counter() - t0) * 1000))

    # Stage 2: Chunk with overlap while preserving boundaries
    t1 = time.perf_counter()
    chunks = chunk_document(
        doc_id=doc_id,
        filename=original_filename,
        pages=pages,
        chunk_size=config.CHUNK_SIZE,
        overlap=config.CHUNK_OVERLAP,
    )
    chunk_ms = max(1, round((time.perf_counter() - t1) * 1000))

    if not chunks:
        raise ExtractionError(f"No indexable text chunks could be created from '{original_filename}'.")

    word_count = sum(len(page["text"].split()) for page in pages)
    ext = saved_path.suffix.lower().lstrip(".")

    draft_record = DocumentRecord(
        doc_id=doc_id,
        filename=original_filename,
        file_type=ext,  # type: ignore[arg-type]
        file_size_bytes=file_size_bytes,
        uploaded_at=_utc_now_iso(),
        page_count=max(1, total_pages),
        word_count=word_count,
        chunk_count=len(chunks),
        embedding_mode=vector_store.active_mode,  # type: ignore[arg-type]
    )

    # Stage 3 & 4: Embed passages and persist vectors locally
    t2 = time.perf_counter()
    indexed_doc, warning = vector_store.add_document(draft_record, chunks)
    embed_ms = max(1, round((time.perf_counter() - t2) * 1000))

    timings = {
        "extract_ms": extract_ms,
        "chunk_ms": chunk_ms,
        "embed_ms": embed_ms,
        "total_ms": extract_ms + chunk_ms + embed_ms,
    }
    return indexed_doc, timings, warning


def _deduplicate_citations(
    retrieved_chunks: list[RetrievedChunk],
    grounded: bool,
) -> list[dict[str, Any]]:
    """Build a clean, deduplicated citation list supporting a grounded answer."""
    if not grounded:
        return []

    seen_chunk_ids: set[str] = set()
    citations: list[dict[str, Any]] = []
    for chunk in retrieved_chunks:
        if chunk.chunk_id in seen_chunk_ids:
            continue
        seen_chunk_ids.add(chunk.chunk_id)
        citations.append({
            "chunk_id": chunk.chunk_id,
            "filename": chunk.filename,
            "page": chunk.page,
            "score": chunk.score,
        })
    return citations


# ---------------------------------------------------------------------------
# Global Exception Handlers (Consistent JSON Errors)
# ---------------------------------------------------------------------------
@app.exception_handler(ExtractionError)
async def handle_extraction_error(_request: Request, exc: ExtractionError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal error occurred. Please check server logs."},
    )


# ---------------------------------------------------------------------------
# Frontend Entrypoint & Health Endpoint
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page HTML5 dashboard."""
    index_path = config.STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def get_health() -> dict[str, Any]:
    """Return active AI mode, model names, index counters, and audit KPIs."""
    active_mode = vector_store.active_mode
    model_name = (
        config.GEMINI_LLM_MODEL if active_mode == "gemini" else "local-tfidf-extractive"
    )
    return {
        "status": "ok",
        "mode": active_mode,
        "model": model_name,
        "embedding_model": (
            config.GEMINI_EMBEDDING_MODEL if active_mode == "gemini" else "local-tfidf"
        ),
        "document_count": vector_store.total_documents,
        "chunk_count": vector_store.total_chunks,
        "max_file_size_mb": config.MAX_FILE_SIZE_MB,
        "audit_stats": audit_logger.get_stats(),
    }


# ---------------------------------------------------------------------------
# Document Management Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/documents", response_model=list[DocumentRecord])
async def list_documents() -> list[DocumentRecord]:
    """List all indexed documents sorted newest-first."""
    return vector_store.list_documents()


@app.post("/api/documents/upload")
async def upload_documents(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Validate, extract, chunk, embed, and store one or more uploaded documents."""
    if not files:
        raise HTTPException(status_code=400, detail="Please select at least one file to upload.")

    _upload_dir.mkdir(parents=True, exist_ok=True)
    uploaded_docs: list[DocumentRecord] = []
    per_file_timings: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []

    total_extract_ms = 0
    total_chunk_ms = 0
    total_embed_ms = 0

    for upload in files:
        raw_name = Path(upload.filename or "unnamed").name
        ext = Path(raw_name).suffix.lower()

        if ext not in config.ALLOWED_EXTENSIONS:
            msg = f"'{raw_name}': unsupported file type '{ext}'. Allowed: .pdf, .docx, .txt."
            errors.append(msg)
            audit_logger.log_event(
                event_type="UPLOAD",
                status="ERROR",
                summary=f"Rejected unsupported file: {raw_name}",
                details={"filename": raw_name, "error": msg},
            )
            continue

        content = await upload.read()
        size_bytes = len(content)
        if size_bytes == 0:
            msg = f"'{raw_name}': file is empty (0 bytes)."
            errors.append(msg)
            audit_logger.log_event(
                event_type="UPLOAD",
                status="ERROR",
                summary=f"Rejected empty file: {raw_name}",
                details={"filename": raw_name, "error": msg},
            )
            continue

        if size_bytes > config.MAX_FILE_SIZE_BYTES:
            msg = (
                f"'{raw_name}': file exceeds the {config.MAX_FILE_SIZE_MB} MB limit "
                f"({size_bytes / (1024 * 1024):.1f} MB)."
            )
            errors.append(msg)
            audit_logger.log_event(
                event_type="UPLOAD",
                status="ERROR",
                summary=f"Rejected oversized file: {raw_name}",
                details={"filename": raw_name, "file_size_bytes": size_bytes, "error": msg},
            )
            continue

        doc_id = _new_doc_id()
        safe_disk_name = f"{doc_id}_{raw_name}"
        saved_path = _upload_dir / safe_disk_name
        saved_path.write_bytes(content)

        try:
            doc_record, timings, warning = _ingest_saved_file(
                saved_path=saved_path,
                original_filename=raw_name,
                doc_id=doc_id,
                file_size_bytes=size_bytes,
            )
            uploaded_docs.append(doc_record)
            total_extract_ms += timings["extract_ms"]
            total_chunk_ms += timings["chunk_ms"]
            total_embed_ms += timings["embed_ms"]
            per_file_timings.append({
                "doc_id": doc_record.doc_id,
                "filename": doc_record.filename,
                **timings,
            })
            if warning:
                warnings.append(warning)

            audit_logger.log_event(
                event_type="UPLOAD",
                status="SUCCESS",
                summary=(
                    f"Indexed {doc_record.filename} "
                    f"({doc_record.page_count} pages, {doc_record.chunk_count} chunks)"
                ),
                details={
                    "doc_id": doc_record.doc_id,
                    "filename": doc_record.filename,
                    "file_type": doc_record.file_type,
                    "file_size_bytes": doc_record.file_size_bytes,
                    "pages": doc_record.page_count,
                    "words": doc_record.word_count,
                    "chunks": doc_record.chunk_count,
                    "embedding_mode": doc_record.embedding_mode,
                    "stage_timings_ms": timings,
                },
            )
        except ExtractionError as exc:
            saved_path.unlink(missing_ok=True)
            msg = f"'{raw_name}': {exc}"
            errors.append(msg)
            audit_logger.log_event(
                event_type="UPLOAD",
                status="ERROR",
                summary=f"Extraction failed for {raw_name}",
                details={"filename": raw_name, "error": str(exc)},
            )
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            logger.exception("Failed ingesting %s", raw_name)
            msg = f"'{raw_name}': indexing failed ({exc})."
            errors.append(msg)
            audit_logger.log_event(
                event_type="UPLOAD",
                status="ERROR",
                summary=f"Indexing failed for {raw_name}",
                details={"filename": raw_name, "error": str(exc)},
            )

    if not uploaded_docs and errors:
        raise HTTPException(status_code=400, detail=" ".join(errors))

    return {
        "documents": [doc.model_dump() for doc in uploaded_docs],
        "pipeline_timings": {
            "extract_ms": total_extract_ms,
            "chunk_ms": total_chunk_ms,
            "embed_ms": total_embed_ms,
            "total_ms": total_extract_ms + total_chunk_ms + total_embed_ms,
            "per_file": per_file_timings,
        },
        "errors": errors,
        "warning": warnings[0] if warnings else None,
    }


@app.post("/api/documents/load-samples")
async def load_sample_documents() -> dict[str, Any]:
    """Load bundled sample documents from sample_docs/, skipping duplicates by filename."""
    if not config.SAMPLE_DOCS_DIR.exists():
        raise HTTPException(status_code=404, detail="Sample documents folder is missing.")

    sample_files = sorted(
        p for p in config.SAMPLE_DOCS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in config.ALLOWED_EXTENSIONS
    )
    if not sample_files:
        raise HTTPException(status_code=404, detail="No sample documents found.")

    _upload_dir.mkdir(parents=True, exist_ok=True)
    loaded_docs: list[DocumentRecord] = []
    skipped_files: list[str] = []
    warnings: list[str] = []

    total_extract_ms = 0
    total_chunk_ms = 0
    total_embed_ms = 0

    for sample_path in sample_files:
        if vector_store.get_document_by_filename(sample_path.name) is not None:
            skipped_files.append(sample_path.name)
            continue

        doc_id = _new_doc_id()
        dest_path = _upload_dir / f"{doc_id}_{sample_path.name}"
        shutil.copy2(sample_path, dest_path)

        doc_record, timings, warning = _ingest_saved_file(
            saved_path=dest_path,
            original_filename=sample_path.name,
            doc_id=doc_id,
            file_size_bytes=dest_path.stat().st_size,
        )
        loaded_docs.append(doc_record)
        total_extract_ms += timings["extract_ms"]
        total_chunk_ms += timings["chunk_ms"]
        total_embed_ms += timings["embed_ms"]
        if warning:
            warnings.append(warning)

    summary = (
        f"Loaded {len(loaded_docs)} sample document(s)"
        if loaded_docs
        else "Sample documents were already loaded (skipped duplicates)"
    )
    audit_logger.log_event(
        event_type="SAMPLE_LOAD",
        status="SUCCESS",
        summary=summary,
        details={
            "loaded": [
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "pages": d.page_count,
                    "chunks": d.chunk_count,
                }
                for d in loaded_docs
            ],
            "skipped": skipped_files,
            "stage_timings_ms": {
                "extract_ms": total_extract_ms,
                "chunk_ms": total_chunk_ms,
                "embed_ms": total_embed_ms,
                "total_ms": total_extract_ms + total_chunk_ms + total_embed_ms,
            },
        },
    )

    return {
        "documents": [doc.model_dump() for doc in loaded_docs],
        "skipped": skipped_files,
        "pipeline_timings": {
            "extract_ms": total_extract_ms,
            "chunk_ms": total_chunk_ms,
            "embed_ms": total_embed_ms,
            "total_ms": total_extract_ms + total_chunk_ms + total_embed_ms,
        },
        "warning": warnings[0] if warnings else None,
    }


@app.get("/api/documents/{doc_id}/chunks")
async def get_document_chunks(
    doc_id: str,
    search: Optional[str] = Query(default=None, description="Optional keyword filter."),
) -> dict[str, Any]:
    """Return a document and its indexed chunks for the Chunk Explorer tab."""
    doc = vector_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    chunks = vector_store.get_chunks(doc_id, search=search)
    return {
        "document": doc.model_dump(),
        "chunks": [c.model_dump() for c in chunks],
    }


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict[str, Any]:
    """Delete a document along with all of its chunks, vectors, cached summaries, and raw file."""
    removed = vector_store.delete_document(doc_id)
    if removed is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    _invalidate_summary_cache(doc_id)

    audit_logger.log_event(
        event_type="DELETE",
        status="SUCCESS",
        summary=f"Deleted {removed.filename} ({removed.chunk_count} chunks removed)",
        details={
            "doc_id": removed.doc_id,
            "filename": removed.filename,
            "chunks_removed": removed.chunk_count,
        },
    )
    return {"deleted": True, "doc_id": doc_id, "filename": removed.filename}


@app.post("/api/documents/{doc_id}/summarize", response_model=SummaryResponse)
async def summarize_uploaded_document(
    doc_id: str,
    request: Optional[SummaryRequest] = Body(default=None),
) -> SummaryResponse:
    """Generate (or return cached) full-document, page-cited summary for `doc_id`."""
    doc = vector_store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    chunks = vector_store.get_chunks(doc_id)
    if not chunks:
        raise HTTPException(
            status_code=400,
            detail=f"Document '{doc.filename}' has no indexed text chunks to summarize.",
        )

    payload = request if request is not None else SummaryRequest()
    style = payload.style
    active_mode = vector_store.active_mode
    cache_key = (doc_id, style, active_mode)

    t_start = time.perf_counter()
    cached_entry = _summary_cache.get(cache_key)

    if cached_entry is not None:
        latency_ms = max(1, round((time.perf_counter() - t_start) * 1000))
        timestamp = _utc_now_iso()
        response = cached_entry.model_copy(
            update={
                "cached": True,
                "latency_ms": latency_ms,
                "timestamp": timestamp,
            }
        )
    else:
        summary_markdown, key_highlights, actual_mode, _warning = summarize_document_with_meta(
            filename=doc.filename,
            chunks=chunks,
            mode=active_mode,
            style=style,
        )
        latency_ms = max(1, round((time.perf_counter() - t_start) * 1000))
        timestamp = _utc_now_iso()
        response = SummaryResponse(
            doc_id=doc.doc_id,
            filename=doc.filename,
            style=style,
            page_count=doc.page_count,
            summary_markdown=summary_markdown,
            key_highlights=key_highlights,
            mode=actual_mode,  # type: ignore[arg-type]
            cached=False,
            latency_ms=latency_ms,
            timestamp=timestamp,
        )
        # Cache under actual_mode so a transient Gemini fallback never poisons the gemini cache key
        _summary_cache[(doc_id, style, actual_mode)] = response

    page_word = "page" if doc.page_count == 1 else "pages"
    audit_logger.log_event(
        event_type="SUMMARY",
        status="SUCCESS",
        summary=(
            f"Summarized {doc.filename} ({style}, {doc.page_count} {page_word}"
            f"{', cached' if response.cached else ''})"
        ),
        details={
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "style": style,
            "page_count": doc.page_count,
            "mode": response.mode,
            "cached": response.cached,
            "latency_ms": response.latency_ms,
        },
    )
    return response


# ---------------------------------------------------------------------------
# Grounded RAG Query Endpoint
# ---------------------------------------------------------------------------
@app.post("/api/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Retrieve relevant passages and generate a strictly grounded, cited answer."""
    if vector_store.total_documents == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "No documents are indexed yet. Upload a PDF, DOCX, or TXT file—or click "
                "'Load Sample Documents'—before asking a question."
            ),
        )

    # Validate document filter if specified
    doc_ids = request.doc_ids if request.doc_ids else None
    if doc_ids is not None:
        valid_ids = [did for did in doc_ids if vector_store.get_document(did) is not None]
        if not valid_ids:
            raise HTTPException(
                status_code=400,
                detail="None of the selected documents are currently indexed. Update your Search Scope.",
            )
        doc_ids = valid_ids

    t_start = time.perf_counter()

    # Use explicit caller `min_score` if provided; otherwise use mode-calibrated default
    explicit_min_score = (
        request.min_score if "min_score" in request.model_fields_set else None
    )

    retrieved_chunks, _meets_threshold = vector_store.search(
        query=request.question,
        top_k=request.top_k,
        doc_ids=doc_ids,
        min_score=explicit_min_score,
    )

    search_warning = vector_store.last_warning
    answer, grounded, actual_mode, llm_warning = generate_answer_with_meta(
        question=request.question,
        retrieved_chunks=retrieved_chunks,
        mode=vector_store.active_mode,
        min_score=explicit_min_score,
    )

    latency_ms = max(1, round((time.perf_counter() - t_start) * 1000))
    query_id = f"qry_{uuid.uuid4().hex[:10]}"
    timestamp = _utc_now_iso()
    citations = _deduplicate_citations(retrieved_chunks, grounded=grounded)
    combined_warning = llm_warning or search_warning

    doc_filter_names = (
        [vector_store.documents[did].filename for did in doc_ids if did in vector_store.documents]
        if doc_ids
        else ["All Documents"]
    )

    audit_logger.log_event(
        event_type="QUERY",
        status="SUCCESS",
        summary=f"Q: {request.question[:90]}{'...' if len(request.question) > 90 else ''}",
        details={
            "query_id": query_id,
            "question": request.question,
            "answer_preview": answer[:220],
            "answer": answer,
            "grounded": grounded,
            "doc_filter": doc_filter_names,
            "doc_ids": doc_ids or [],
            "top_k": request.top_k,
            "retrieved_chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "filename": c.filename,
                    "page": c.page,
                    "score": c.score,
                }
                for c in retrieved_chunks
            ],
            "citations_count": len(citations),
            "mode": actual_mode,
            "latency_ms": latency_ms,
            "warning": combined_warning,
        },
    )

    return QueryResponse(
        query_id=query_id,
        question=request.question,
        answer=answer,
        grounded=grounded,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
        mode=actual_mode,  # type: ignore[arg-type]
        latency_ms=latency_ms,
        timestamp=timestamp,
        warning=combined_warning,
    )


# ---------------------------------------------------------------------------
# Audit Trail & Compliance Export Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/audit-logs")
async def get_audit_logs(
    event_type: Optional[str] = Query(
        default=None,
        description="Optional filter: UPLOAD, QUERY, SUMMARY, DELETE, or SAMPLE_LOAD.",
    ),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    """Return chronological audit trail events (newest-first) and summary stats."""
    events = audit_logger.get_events(event_type=event_type, limit=limit)
    return {
        "events": [e.model_dump() for e in events],
        "count": len(events),
        "stats": audit_logger.get_stats(),
    }


@app.get("/api/audit-logs/export")
async def export_audit_logs(
    format: str = Query(default="json", description="Export format: 'json' or 'csv'."),
) -> Response:
    """Download the complete audit history as JSON or CSV."""
    fmt = format.strip().lower()
    if fmt == "json":
        return Response(
            content=audit_logger.export_json(),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="audit_log.json"'},
        )
    if fmt == "csv":
        return Response(
            content=audit_logger.export_csv(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="audit_log.csv"'},
        )
    raise HTTPException(
        status_code=400,
        detail="Unsupported export format. Use '?format=json' or '?format=csv'.",
    )
