"""Page- and section-aware text extraction for PDF, DOCX, and TXT files.

Why preserve page numbers during extraction?
Downstream chunking and citations rely on accurate page/section metadata so users
can immediately verify every claim against the exact location in the source file.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from config import ALLOWED_EXTENSIONS

# Logical page size (in words) used for formats without physical page breaks (DOCX & TXT)
LOGICAL_PAGE_WORDS: int = 350

# Pattern recognizing explicit section headings in plain-text policies/SOPs
_SECTION_HEADER_RE = re.compile(
    r"^(?:SECTION\s+\d+|PART\s+\d+|CHAPTER\s+\d+|#{1,3}\s+\S|={3,}|-{5,})",
    re.IGNORECASE,
)


class ExtractionError(Exception):
    """Raised when a file cannot be parsed or contains no readable text."""


def _clean_raw_text(text: str) -> str:
    """Strip null bytes and normalize line endings while preserving paragraph structure."""
    cleaned = text.replace("\x00", "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    return cleaned.strip()


def _group_blocks_into_pages(blocks: list[str], target_words: int = LOGICAL_PAGE_WORDS) -> list[dict]:
    """Group paragraphs or sections into numbered logical pages of ~350 words.

    Grouping preserves whole paragraphs and respects explicit section headings
    when the current page is already reasonably full, keeping citations natural.
    """
    pages: list[dict] = []
    current_blocks: list[str] = []
    current_words = 0

    for block in blocks:
        block_clean = block.strip()
        if not block_clean:
            continue

        block_words = len(block_clean.split())
        is_heading = bool(_SECTION_HEADER_RE.match(block_clean))

        # Start a new logical page if:
        # 1) Adding this block exceeds our target word budget (and we already have text), OR
        # 2) A major section heading appears after we already have at least 60% of a page.
        exceeds_budget = current_blocks and (current_words + block_words > target_words)
        clean_section_break = (
            current_blocks
            and is_heading
            and current_words >= int(target_words * 0.6)
        )

        if exceeds_budget or clean_section_break:
            pages.append({"page": len(pages) + 1, "text": "\n\n".join(current_blocks)})
            current_blocks = []
            current_words = 0

        current_blocks.append(block_clean)
        current_words += block_words

    if current_blocks:
        pages.append({"page": len(pages) + 1, "text": "\n\n".join(current_blocks)})

    return pages


def _extract_pdf(file_path: Path) -> tuple[list[dict], int]:
    """Extract text page-by-page from a PDF using pypdf."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Could not open PDF '{file_path.name}': {exc}") from exc

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ExtractionError(f"PDF '{file_path.name}' contains zero pages.")

    pages: list[dict] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        cleaned = _clean_raw_text(raw)
        if cleaned:
            pages.append({"page": page_num, "text": cleaned})

    if not pages:
        raise ExtractionError(
            "No readable text found in this PDF. It may be a scanned image-only file."
        )

    return pages, total_pages


def _extract_docx(file_path: Path) -> tuple[list[dict], int]:
    """Extract paragraphs and tables in reading order from a DOCX document."""
    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise ExtractionError(f"Could not read DOCX '{file_path.name}': {exc}") from exc

    blocks: list[str] = []

    # Walk top-level XML children of document body so tables stay in true reading order
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = _clean_raw_text(para.text)
            if text:
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            row_lines: list[str] = []
            for row in table.rows:
                cells = [_clean_raw_text(cell.text).replace("\n", " ") for cell in row.cells]
                # Collapse duplicate merged cells while keeping column order
                deduped_cells = [c for c in cells if c]
                if deduped_cells:
                    row_lines.append(" | ".join(deduped_cells))
            if row_lines:
                blocks.append("\n".join(row_lines))

    if not blocks:
        raise ExtractionError(f"No readable text found in DOCX '{file_path.name}'.")

    pages = _group_blocks_into_pages(blocks, target_words=LOGICAL_PAGE_WORDS)
    return pages, len(pages)


def _extract_txt(file_path: Path) -> tuple[list[dict], int]:
    """Extract text from a plain-text file, respecting explicit form feeds or section grouping."""
    try:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise ExtractionError(f"Could not read TXT file '{file_path.name}': {exc}") from exc

    cleaned = _clean_raw_text(raw_text)
    if not cleaned:
        raise ExtractionError(f"Text file '{file_path.name}' is empty.")

    # If the file contains explicit page-break form feeds (\f), honor them directly
    if "\f" in cleaned:
        raw_pages = [p.strip() for p in cleaned.split("\f") if p.strip()]
        pages = [{"page": idx, "text": text} for idx, text in enumerate(raw_pages, start=1)]
        return pages, len(pages)

    # Otherwise split on blank lines into paragraphs and group into ~350-word logical pages
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    pages = _group_blocks_into_pages(paragraphs, target_words=LOGICAL_PAGE_WORDS)
    return pages, len(pages)


def extract_document_with_page_count(file_path: Path) -> tuple[list[dict], int]:
    """Extract pages and total page count for a supported PDF, DOCX, or TXT file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ExtractionError(f"File not found: {path}")

    if path.stat().st_size == 0:
        raise ExtractionError(f"File '{path.name}' is empty (0 bytes).")

    ext = path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ExtractionError(
            f"Unsupported file type '{ext}'. Allowed formats: {supported}."
        )

    if ext == ".pdf":
        return _extract_pdf(path)
    if ext == ".docx":
        return _extract_docx(path)
    return _extract_txt(path)


def extract_pages(file_path: Path) -> list[dict]:
    """Extract numbered pages from PDF, DOCX, or TXT.

    Returns:
        List of dicts formatted as `[{"page": 1, "text": "..."}, ...]`.
    """
    pages, _ = extract_document_with_page_count(file_path)
    return pages
