"""Strongly typed Pydantic data models shared across the RAG pipeline and API.

Every document, chunk, retrieval result, query payload, and audit log entry
uses an explicit schema so inputs and outputs are validated and self-documenting.
"""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class DocumentRecord(BaseModel):
    """Metadata describing an uploaded and indexed source document."""

    doc_id: str = Field(..., description="Short unique document identifier (12 chars, e.g., doc_a1b2c3d4).")
    filename: str = Field(..., description="Original filename provided by the user.")
    file_type: Literal["pdf", "docx", "txt"] = Field(..., description="Normalized file extension without leading dot.")
    file_size_bytes: int = Field(..., ge=0, description="Raw file size in bytes.")
    uploaded_at: str = Field(..., description="ISO-8601 UTC timestamp when the document was indexed.")
    page_count: int = Field(..., ge=1, description="Number of pages (PDF) or logical sections (DOCX/TXT).")
    word_count: int = Field(..., ge=0, description="Total word count extracted across all pages.")
    chunk_count: int = Field(..., ge=0, description="Number of overlapping chunks generated from this document.")
    embedding_mode: Literal["gemini", "demo"] = Field(..., description="Embedding engine used to vectorize this document.")


class ChunkRecord(BaseModel):
    """A single indexed text passage extracted from a document."""

    chunk_id: str = Field(..., description="Deterministic ID formatted as doc_<shortid>_p<page>_c<index>.")
    doc_id: str = Field(..., description="Parent document ID.")
    filename: str = Field(..., description="Parent document filename for human-readable citations.")
    page: int = Field(..., ge=1, description="1-indexed page or logical section number.")
    chunk_index: int = Field(..., ge=0, description="0-indexed sequential counter within the document.")
    char_count: int = Field(..., ge=0, description="Character length of the chunk text.")
    word_count: int = Field(..., ge=0, description="Word count of the chunk text.")
    text: str = Field(..., description="Cleaned verbatim passage text.")


class RetrievedChunk(ChunkRecord):
    """A chunk returned by vector similarity search along with its cosine score."""

    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity between the query and chunk vector, rounded to 4 decimals.",
    )


class QueryRequest(BaseModel):
    """Payload submitted by the user when asking a question over indexed documents."""

    question: str = Field(..., min_length=2, max_length=1000, description="User question to answer from documents.")
    top_k: int = Field(default=4, ge=1, le=10, description="Maximum number of passages to retrieve.")
    min_score: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score threshold required to treat retrieved passages as evidence.",
    )
    doc_ids: Optional[list[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict search scope. None or empty searches all documents.",
    )

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank questions."""
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters.")
        return cleaned


class QueryResponse(BaseModel):
    """Grounded answer, citations, retrieved evidence, and execution metadata."""

    query_id: str
    question: str
    answer: str
    grounded: bool = Field(..., description="False when no retrieved passages met the relevance threshold.")
    citations: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Deduplicated list of {chunk_id, filename, page, score} entries supporting the answer.",
    )
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    mode: Literal["gemini", "demo"]
    latency_ms: int = Field(..., ge=0)
    timestamp: str
    warning: Optional[str] = Field(
        default=None,
        description="Optional runtime notice (for example, if Gemini fell back to Demo Mode).",
    )


class SummaryRequest(BaseModel):
    """Optional request payload selecting the summary presentation style."""

    style: Literal["brief", "detailed", "bullets"] = Field(
        default="detailed",
        description="Summary formatting style: 'brief', 'detailed', or 'bullets'.",
    )


class SummaryResponse(BaseModel):
    """Complete grounded document summary with inline page citations and highlights."""

    doc_id: str
    filename: str
    style: Literal["brief", "detailed", "bullets"]
    page_count: int = Field(..., ge=1)
    summary_markdown: str = Field(
        ...,
        description="Structured summary with inline [Page X] citations.",
    )
    key_highlights: list[str] = Field(
        default_factory=list,
        description="3–6 concise bullet takeaways with [Page X] references.",
    )
    mode: Literal["gemini", "demo"]
    cached: bool
    latency_ms: int = Field(..., ge=0)
    timestamp: str


class AuditEvent(BaseModel):
    """Single immutable audit trail record for accountability and compliance export."""

    event_id: str
    timestamp: str = Field(..., description="ISO-8601 UTC timestamp.")
    event_type: Literal["UPLOAD", "DELETE", "QUERY", "SAMPLE_LOAD", "SUMMARY"]
    status: Literal["SUCCESS", "ERROR"]
    summary: str = Field(..., description="Concise human-readable description of the event.")
    details: dict[str, Any] = Field(default_factory=dict, description="Structured audit payload.")
