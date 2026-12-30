"""Comprehensive unit and API integration tests for AI Document Assistant.

All tests isolate persistence inside pytest's temporary directory (`tmp_path`)
so running the test suite never mutates the workspace's live `data/` folder.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

# Ensure the project root is importable when running `pytest` from any cwd
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
import main  # noqa: E402
from audit_logger import AuditLogger  # noqa: E402
from chunker import chunk_document  # noqa: E402
from extractor import ExtractionError, extract_pages  # noqa: E402
from models import DocumentRecord  # noqa: E402
from vector_store import LocalVectorStore  # noqa: E402


@pytest.fixture()
def isolated_client(tmp_path: Path):
    """Provide a FastAPI TestClient backed by an isolated temporary data directory."""
    main.configure_storage(tmp_path / "data", api_key="")
    with TestClient(main.app) as client:
        yield client


# ===========================================================================
# UNIT TESTS
# ===========================================================================
def test_extract_txt_preserves_pages(tmp_path: Path) -> None:
    """TXT extraction should produce non-empty 1-indexed numbered pages."""
    sample_path = config.SAMPLE_DOCS_DIR / "university_research_policy.txt"
    pages = extract_pages(sample_path)

    assert len(pages) >= 2
    assert [p["page"] for p in pages] == list(range(1, len(pages) + 1))
    assert all(isinstance(p["text"], str) and len(p["text"].strip()) > 0 for p in pages)

    # Also verify explicit form-feed page breaks are honored cleanly
    ff_file = tmp_path / "formfeed.txt"
    ff_file.write_text("First page content.\fSecond page content.", encoding="utf-8")
    ff_pages = extract_pages(ff_file)
    assert len(ff_pages) == 2
    assert ff_pages[0]["page"] == 1 and "First page" in ff_pages[0]["text"]
    assert ff_pages[1]["page"] == 2 and "Second page" in ff_pages[1]["text"]


def test_extract_empty_file_raises_error(tmp_path: Path) -> None:
    """Empty files, whitespace-only files, and unsupported extensions must raise ExtractionError."""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_pages(empty_file)

    blank_file = tmp_path / "blank.txt"
    blank_file.write_text("   \n\t\n  ", encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_pages(blank_file)

    bad_ext = tmp_path / "notes.csv"
    bad_ext.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ExtractionError):
        extract_pages(bad_ext)


def test_extract_docx_includes_paragraphs_and_tables(tmp_path: Path) -> None:
    """DOCX extraction should capture both narrative paragraphs and table cells."""
    docx_path = tmp_path / "protocol.docx"
    doc = DocxDocument()
    doc.add_paragraph("Calibration Policy Overview for clinical equipment.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Unit Type"
    table.cell(0, 1).text = "Target Range"
    table.cell(1, 0).text = "Ultra-Low Freezer"
    table.cell(1, 1).text = "-80C plus or minus 3C"
    doc.save(str(docx_path))

    pages = extract_pages(docx_path)
    combined = "\n".join(p["text"] for p in pages)
    assert "Calibration Policy Overview" in combined
    assert "Ultra-Low Freezer" in combined
    assert "-80C plus or minus 3C" in combined


def test_chunking_size_and_overlap() -> None:
    """Chunks should respect size limits, avoid mid-word cuts, and preserve overlap."""
    sentences = [
        f"Policy rule number {i} defines retention, security verification, and audit logging standards."
        for i in range(1, 22)
    ]
    pages = [{"page": 1, "text": " ".join(sentences)}]

    chunks = chunk_document(
        doc_id="doc_test1234",
        filename="policy.txt",
        pages=pages,
        chunk_size=300,
        overlap=80,
    )

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"doc_test1234_p1_c{idx}"
        assert chunk.chunk_index == idx
        assert chunk.char_count == len(chunk.text)
        assert chunk.word_count == len(chunk.text.split())
        # Respect target chunk_size cleanly
        assert chunk.char_count <= 300

    # Verify consecutive chunks share verbatim overlapping text and start on clean words
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_tail = prev_chunk.text[-100:]
        next_head_words = next_chunk.text.split()[:5]
        shared = " ".join(next_head_words[:3])
        assert shared in prev_tail, f"Expected overlap '{shared}' in previous chunk tail"


def test_vector_store_index_search_delete(tmp_path: Path) -> None:
    """Vector store should index, rank the right chunk #1, filter by doc_id, and delete cleanly."""
    store = LocalVectorStore(
        vector_dir=tmp_path / "vector_store",
        upload_dir=tmp_path / "uploads",
        api_key="",  # Force pure-NumPy TF-IDF Demo Mode
    )

    doc1_chunks = chunk_document(
        doc_id="doc_11111111",
        filename="research_policy.txt",
        pages=[{
            "page": 1,
            "text": (
                "Externally funded clinical research data must be retained for 7 years. "
                "Suspected security breaches must be reported to security@northbridge.edu within 24 hours."
            ),
        }],
    )
    doc1 = DocumentRecord(
        doc_id="doc_11111111",
        filename="research_policy.txt",
        file_type="txt",
        file_size_bytes=200,
        uploaded_at="2026-01-01T00:00:00Z",
        page_count=1,
        word_count=26,
        chunk_count=len(doc1_chunks),
        embedding_mode="demo",
    )

    doc2_chunks = chunk_document(
        doc_id="doc_22222222",
        filename="lab_sop.txt",
        pages=[{
            "page": 1,
            "text": (
                "Ultra-low freezers storing biological specimens must stay at -80C with an alarm "
                "tolerance of 3C. Notify the laboratory supervisor within 2 hours of a deviation."
            ),
        }],
    )
    doc2 = DocumentRecord(
        doc_id="doc_22222222",
        filename="lab_sop.txt",
        file_type="txt",
        file_size_bytes=190,
        uploaded_at="2026-01-02T00:00:00Z",
        page_count=1,
        word_count=27,
        chunk_count=len(doc2_chunks),
        embedding_mode="demo",
    )

    store.add_document(doc1, doc1_chunks)
    store.add_document(doc2, doc2_chunks)
    assert store.total_documents == 2
    assert store.total_chunks == 2

    # Query targeting lab_sop.txt should rank doc_22222222 #1
    results, meets_threshold = store.search("What temperature for ultra-low freezers biological specimens?", top_k=2)
    assert meets_threshold is True
    assert len(results) >= 1
    assert results[0].doc_id == "doc_22222222"
    assert results[0].score > 0.1

    # Document filtering should restrict results strictly to doc_11111111
    filtered, _ = store.search("research retention 7 years", top_k=4, doc_ids=["doc_11111111"])
    assert len(filtered) == 1
    assert all(r.doc_id == "doc_11111111" for r in filtered)

    # Deletion should remove document and its chunks cleanly
    removed = store.delete_document("doc_22222222")
    assert removed is not None and removed.doc_id == "doc_22222222"
    assert store.total_documents == 1
    assert store.total_chunks == 1
    assert store.get_chunks("doc_22222222") == []


def test_audit_logger_record_and_export(tmp_path: Path) -> None:
    """AuditLogger should persist events, filter by type, compute KPIs, and export JSON/CSV."""
    logger_instance = AuditLogger(log_path=tmp_path / "audit_log.json")

    logger_instance.log_event(
        event_type="UPLOAD",
        status="SUCCESS",
        summary="Indexed policy.txt",
        details={"filename": "policy.txt", "chunks": 6},
    )
    logger_instance.log_event(
        event_type="QUERY",
        status="SUCCESS",
        summary="Q: Retention period?",
        details={"grounded": True, "latency_ms": 42, "retrieved_chunks": ["doc_1_p1_c0"]},
    )
    logger_instance.log_event(
        event_type="QUERY",
        status="SUCCESS",
        summary="Q: Chocolate cake?",
        details={"grounded": False, "latency_ms": 18, "retrieved_chunks": []},
    )

    all_events = logger_instance.get_events()
    assert len(all_events) == 3
    # Returned newest-first
    assert all_events[0].summary == "Q: Chocolate cake?"

    query_only = logger_instance.get_events(event_type="QUERY")
    assert len(query_only) == 2
    assert all(e.event_type == "QUERY" for e in query_only)

    stats = logger_instance.get_stats()
    assert stats["total_uploads"] == 1
    assert stats["total_queries"] == 2
    assert stats["grounded_rate_pct"] == 50.0
    assert stats["avg_latency_ms"] == 30

    # Valid JSON export
    exported_json = json.loads(logger_instance.export_json())
    assert isinstance(exported_json, list)
    assert len(exported_json) == 3

    # Valid CSV export
    csv_text = logger_instance.export_csv()
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 3
    assert set(rows[0].keys()) == {
        "event_id",
        "timestamp",
        "event_type",
        "status",
        "summary",
        "details_json",
    }


# ===========================================================================
# API INTEGRATION TESTS
# ===========================================================================
def test_health_endpoint(isolated_client: TestClient) -> None:
    """GET /api/health should report ok status, mode, and zero initial documents."""
    resp = isolated_client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["mode"] == "demo"
    assert data["document_count"] == 0
    assert data["chunk_count"] == 0
    assert "audit_stats" in data


def test_load_samples_and_list_documents(isolated_client: TestClient) -> None:
    """Loading sample docs should index both bundled files and skip duplicates on reload."""
    resp = isolated_client.post("/api/documents/load-samples")
    assert resp.status_code == 200
    payload = resp.json()
    assert len(payload["documents"]) == 2
    assert payload["skipped"] == []

    # Second call should skip both to prevent duplicates
    second = isolated_client.post("/api/documents/load-samples")
    assert second.status_code == 200
    assert second.json()["documents"] == []
    assert len(second.json()["skipped"]) == 2

    docs_resp = isolated_client.get("/api/documents")
    assert docs_resp.status_code == 200
    docs = docs_resp.json()
    assert len(docs) == 2
    filenames = {d["filename"] for d in docs}
    assert filenames == {"university_research_policy.txt", "clinical_lab_sop.txt"}


def test_grounded_query_returns_citations(isolated_client: TestClient) -> None:
    """Factual query on bundled policy should return grounded=True, citations, and key facts."""
    isolated_client.post("/api/documents/load-samples")

    resp = isolated_client.post(
        "/api/query",
        json={"question": "What is the retention period for raw research data?", "top_k": 4},
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["grounded"] is True
    assert len(data["citations"]) >= 1
    assert len(data["retrieved_chunks"]) >= 1
    assert data["mode"] == "demo"
    assert "7 years" in data["answer"] or "5 years" in data["answer"]
    assert any(c["filename"] == "university_research_policy.txt" for c in data["citations"])


def test_unrelated_query_triggers_guardrail(isolated_client: TestClient) -> None:
    """Out-of-scope query must trigger the refusal guardrail with grounded=False."""
    isolated_client.post("/api/documents/load-samples")

    resp = isolated_client.post(
        "/api/query",
        json={"question": "What is the recipe for chocolate cake?", "top_k": 4},
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["grounded"] is False
    assert data["citations"] == []
    assert "could not find reliable information" in data["answer"].lower()


def test_chunk_explorer_and_audit_export_endpoints(isolated_client: TestClient) -> None:
    """Chunk Explorer search and Audit CSV/JSON export endpoints should return 200 OK with valid data."""
    load_resp = isolated_client.post("/api/documents/load-samples")
    docs = load_resp.json()["documents"]
    sop_doc = next(d for d in docs if d["filename"] == "clinical_lab_sop.txt")

    # Inspect all chunks
    chunks_resp = isolated_client.get(f"/api/documents/{sop_doc['doc_id']}/chunks")
    assert chunks_resp.status_code == 200
    chunks_payload = chunks_resp.json()
    assert chunks_payload["document"]["doc_id"] == sop_doc["doc_id"]
    assert len(chunks_payload["chunks"]) == sop_doc["chunk_count"]

    # Keyword-filtered chunks
    filtered_resp = isolated_client.get(
        f"/api/documents/{sop_doc['doc_id']}/chunks",
        params={"search": "DF-09"},
    )
    assert filtered_resp.status_code == 200
    filtered_chunks = filtered_resp.json()["chunks"]
    assert len(filtered_chunks) >= 1
    assert all("df-09" in c["text"].lower() for c in filtered_chunks)

    # Trigger one query so audit log has both SAMPLE_LOAD and QUERY events
    isolated_client.post(
        "/api/query",
        json={"question": "What temperature must biological samples be stored at?"},
    )

    # Audit CSV export
    csv_resp = isolated_client.get("/api/audit-logs/export", params={"format": "csv"})
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) >= 2
    assert any(r["event_type"] == "QUERY" for r in rows)

    # Audit JSON export
    json_resp = isolated_client.get("/api/audit-logs/export", params={"format": "json"})
    assert json_resp.status_code == 200
    exported = json_resp.json()
    assert isinstance(exported, list)
    assert len(exported) >= 2


def test_upload_and_delete_document_lifecycle(isolated_client: TestClient) -> None:
    """Uploading a custom TXT file, querying it, and deleting it should work end-to-end."""
    upload_resp = isolated_client.post(
        "/api/documents/upload",
        files={
            "files": (
                "grant_guidelines.txt",
                b"All travel reimbursement claims must be submitted within 14 days using Form TR-05.",
                "text/plain",
            )
        },
    )
    assert upload_resp.status_code == 200
    uploaded = upload_resp.json()["documents"][0]
    doc_id = uploaded["doc_id"]

    query_resp = isolated_client.post(
        "/api/query",
        json={"question": "Which form is used for travel reimbursement claims?", "doc_ids": [doc_id]},
    )
    assert query_resp.status_code == 200
    assert query_resp.json()["grounded"] is True
    assert "TR-05" in query_resp.json()["answer"]

    del_resp = isolated_client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    docs_after = isolated_client.get("/api/documents").json()
    assert docs_after == []


def test_extract_blank_pdf_raises_scanned_error(tmp_path: Path) -> None:
    """A PDF with zero extractable text should raise the friendly scanned-PDF ExtractionError."""
    from pypdf import PdfWriter

    blank_pdf = tmp_path / "scanned.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with blank_pdf.open("wb") as fh:
        writer.write(fh)

    with pytest.raises(ExtractionError, match="scanned image-only"):
        extract_pages(blank_pdf)


def test_multi_document_escalation_query_cites_both_files(isolated_client: TestClient) -> None:
    """Cross-document escalation query should retrieve and cite both bundled policy documents."""
    isolated_client.post("/api/documents/load-samples")

    resp = isolated_client.post(
        "/api/query",
        json={"question": "Compare escalation steps across both policies", "top_k": 4},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    cited_files = {c["filename"] for c in data["citations"]}
    assert cited_files == {"university_research_policy.txt", "clinical_lab_sop.txt"}


def test_frontend_assets_and_dom_ids_align(isolated_client: TestClient) -> None:
    """Verify static index.html and app.js are served cleanly and all static DOM IDs match."""
    import re

    index_resp = isolated_client.get("/")
    assert index_resp.status_code == 200
    assert "AI Document Assistant" in index_resp.text

    js_resp = isolated_client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "load-samples-btn" in js_resp.text

    html_ids = set(re.findall(r'id="([^"]+)"', index_resp.text))
    # Static single-quoted getElementById calls in app.js (ignoring dynamic template literals)
    js_ids = set(re.findall(r"getElementById\('([^']+)'\)", js_resp.text))
    missing = js_ids - html_ids
    assert not missing, f"app.js references missing HTML IDs: {missing}"


def test_summarize_helpers_overlap_and_batching() -> None:
    """Verify overlap-free page reconstruction, Map-Reduce batching, and direct summarize_document API."""
    from llm_service import (
        _reconstruct_document_pages,
        _split_pages_into_batches,
        summarize_document,
    )

    page1_text = (
        "Section 1 defines institutional retention standards for clinical datasets. "
        "Externally funded clinical research data must be retained for 7 years following study completion. "
        "All Level 3 and Level 4 files must remain on encrypted managed storage clusters."
    )
    page2_text = (
        "Section 2 covers incident escalation timelines and annual audits. "
        "Suspected data breaches must be reported to security@northbridge.edu within 24 hours. "
        "Every October the Office of Research Integrity conducts an annual compliance audit."
    )
    chunks = chunk_document(
        doc_id="doc_sum00001",
        filename="policy_test.txt",
        pages=[
            {"page": 1, "text": page1_text},
            {"page": 2, "text": page2_text},
        ],
        chunk_size=140,
        overlap=40,
    )
    # Shuffle chunks to verify reconstruction sorts strictly by (page, chunk_index)
    shuffled = list(reversed(chunks))
    reconstructed = _reconstruct_document_pages(shuffled)
    assert [p for p, _ in reconstructed] == [1, 2]
    assert reconstructed[0][1].count("retained for 7 years") == 1
    assert reconstructed[1][1].count("security@northbridge.edu") == 1

    # Verify direct summarize_document signature & return contract
    summary_md, highlights = summarize_document(
        filename="policy_test.txt",
        chunks=chunks,
        mode="demo",
        style="detailed",
    )
    assert summary_md.strip()
    assert len(highlights) >= 2
    assert "[Page 1]" in summary_md and "[Page 2]" in summary_md

    # Verify long-document batching splits >25k chars into clean page-labeled batches
    long_pages = [(i, f"Detailed technical record on page {i}. " * 140) for i in range(1, 10)]
    batches = _split_pages_into_batches(long_pages, target_chars=18_000)
    assert len(batches) >= 2
    assert all("[Page " in batch for batch in batches)
    assert "[Page 1]" in batches[0]
    assert "[Page 9]" in batches[-1]


def test_summarize_document_all_styles(isolated_client: TestClient) -> None:
    """POST /api/documents/{doc_id}/summarize should support brief, detailed, and bullets with page citations."""
    load_resp = isolated_client.post("/api/documents/load-samples")
    assert load_resp.status_code == 200
    docs = load_resp.json()["documents"]
    policy_doc = next(d for d in docs if d["filename"] == "university_research_policy.txt")
    doc_id = policy_doc["doc_id"]

    # Default empty body should default to style="detailed"
    default_resp = isolated_client.post(f"/api/documents/{doc_id}/summarize")
    assert default_resp.status_code == 200
    default_data = default_resp.json()
    assert default_data["style"] == "detailed"
    assert default_data["doc_id"] == doc_id
    assert default_data["filename"] == "university_research_policy.txt"
    assert default_data["page_count"] == policy_doc["page_count"]
    assert default_data["mode"] == "demo"
    assert default_data["cached"] is False

    for style in ("brief", "detailed", "bullets"):
        resp = isolated_client.post(
            f"/api/documents/{doc_id}/summarize",
            json={"style": style},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc_id"] == doc_id
        assert data["filename"] == "university_research_policy.txt"
        assert data["style"] == style
        assert data["page_count"] >= 2
        assert isinstance(data["summary_markdown"], str) and len(data["summary_markdown"].strip()) > 40
        assert isinstance(data["key_highlights"], list) and 3 <= len(data["key_highlights"]) <= 6
        assert "[Page " in data["summary_markdown"]
        assert all("[Page " in item for item in data["key_highlights"])
        # Confirm multi-page coverage (not only Page 1)
        assert "[Page 1]" in data["summary_markdown"]
        assert f"[Page {data['page_count']}]" in data["summary_markdown"]
        assert data["latency_ms"] >= 0
        assert data["timestamp"]


def test_summarize_caching_and_invalidation(isolated_client: TestClient) -> None:
    """Identical summarize requests should hit cache, and deleting the doc should clear cache and return 404."""
    load_resp = isolated_client.post("/api/documents/load-samples")
    doc_id = load_resp.json()["documents"][0]["doc_id"]

    first = isolated_client.post(
        f"/api/documents/{doc_id}/summarize",
        json={"style": "brief"},
    )
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["cached"] is False

    # Identical call should be served from cache
    second = isolated_client.post(
        f"/api/documents/{doc_id}/summarize",
        json={"style": "brief"},
    )
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["cached"] is True
    assert second_data["summary_markdown"] == first_data["summary_markdown"]
    assert second_data["key_highlights"] == first_data["key_highlights"]

    # Different style should be a fresh cache miss
    other_style = isolated_client.post(
        f"/api/documents/{doc_id}/summarize",
        json={"style": "bullets"},
    )
    assert other_style.status_code == 200
    assert other_style.json()["cached"] is False

    # Deleting the document must clear all cached entries for this doc_id
    del_resp = isolated_client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert not any(key[0] == doc_id for key in main._summary_cache)

    # Subsequent summarize request for deleted doc must return 404
    after_delete = isolated_client.post(
        f"/api/documents/{doc_id}/summarize",
        json={"style": "brief"},
    )
    assert after_delete.status_code == 404
    assert "not found" in after_delete.json()["detail"].lower()


def test_summarize_logs_audit_event(isolated_client: TestClient) -> None:
    """Summarizing a document must record a SUMMARY audit event visible in logs and exports."""
    load_resp = isolated_client.post("/api/documents/load-samples")
    doc = load_resp.json()["documents"][0]
    doc_id = doc["doc_id"]

    sum_resp = isolated_client.post(
        f"/api/documents/{doc_id}/summarize",
        json={"style": "detailed"},
    )
    assert sum_resp.status_code == 200

    # Check unfiltered audit logs
    logs_resp = isolated_client.get("/api/audit-logs")
    assert logs_resp.status_code == 200
    events = logs_resp.json()["events"]
    summary_events = [e for e in events if e["event_type"] == "SUMMARY"]
    assert len(summary_events) == 1

    ev = summary_events[0]
    assert ev["status"] == "SUCCESS"
    details = ev["details"]
    assert details["doc_id"] == doc_id
    assert details["filename"] == doc["filename"]
    assert details["style"] == "detailed"
    assert details["page_count"] == doc["page_count"]
    assert details["mode"] == "demo"
    assert details["cached"] is False
    assert isinstance(details["latency_ms"], int) and details["latency_ms"] >= 0

    # Check filtered audit logs
    filtered_resp = isolated_client.get("/api/audit-logs", params={"event_type": "SUMMARY"})
    assert filtered_resp.status_code == 200
    assert filtered_resp.json()["count"] == 1
    assert filtered_resp.json()["events"][0]["event_type"] == "SUMMARY"

    # Verify included in JSON and CSV exports
    json_export = isolated_client.get("/api/audit-logs/export", params={"format": "json"}).json()
    assert any(item["event_type"] == "SUMMARY" for item in json_export)

    csv_export = isolated_client.get("/api/audit-logs/export", params={"format": "csv"}).text
    rows = list(csv.DictReader(io.StringIO(csv_export)))
    assert any(row["event_type"] == "SUMMARY" for row in rows)
