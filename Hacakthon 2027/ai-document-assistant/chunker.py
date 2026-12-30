"""Text normalization and boundary-aware overlapping chunker.

Why overlap chunks?
When a key sentence or rule spans a chunk boundary, overlapping consecutive windows
(e.g., carrying over the last ~120 characters) preserves local context so retrieval
does not miss facts split across two adjacent passages.
"""

from __future__ import annotations

import re

from config import CHUNK_OVERLAP, CHUNK_SIZE
from models import ChunkRecord

# Sentence boundary regex matching '.', '?', or '!' followed by whitespace
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s)")


def normalize_text(text: str) -> str:
    """Clean extracted text while preserving paragraph breaks.

    - Normalizes line endings (`\r\n` / `\r` -> `\n`)
    - Collapses repeated spaces/tabs on each line
    - Collapses 3+ consecutive newlines into a clean paragraph break (`\n\n`)
    """
    normalized = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    # Collapse horizontal whitespace inside each line without destroying newlines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    # Preserve single paragraph breaks while collapsing excess blank lines
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _find_clean_split_point(text: str, start: int, target_end: int, lookback: int = 120) -> int:
    """Choose a natural split index near `target_end` without cutting words in half.

    Priority order (searching backwards up to `lookback` characters):
      1. Paragraph break (`\n\n`)
      2. Sentence ending (`. `, `? `, `! `, or punctuation before newline)
      3. Word boundary (space or single newline)
      4. Hard cut at `target_end` (fallback only for unbroken tokens > lookback chars)
    """
    if target_end >= len(text):
        return len(text)

    search_start = max(start + 1, target_end - lookback)
    window = text[search_start:target_end]

    # 1. Paragraph break
    para_idx = window.rfind("\n\n")
    if para_idx != -1:
        candidate = search_start + para_idx + 2
        if candidate > start:
            return candidate

    # 2. Sentence ending (include the punctuation mark itself in the current chunk)
    sentence_matches = list(_SENTENCE_END_RE.finditer(window))
    if sentence_matches:
        candidate = search_start + sentence_matches[-1].end()
        if candidate > start:
            return candidate

    # 3. Single newline or space so words are never sliced mid-word
    for sep in ("\n", " "):
        sep_idx = window.rfind(sep)
        if sep_idx != -1:
            candidate = search_start + sep_idx + 1
            if candidate > start:
                return candidate

    # 4. Fallback: hard split if there is no whitespace in the lookback window
    return target_end


def _align_overlap_start(text: str, raw_next_start: int, chunk_end: int) -> int:
    """Nudge an overlapped start index to the start of a whole word when possible."""
    if raw_next_start <= 0 or raw_next_start >= chunk_end:
        return raw_next_start

    # If raw_next_start landed in the middle of a word, advance past the partial word
    if not text[raw_next_start - 1].isspace() and not text[raw_next_start].isspace():
        next_space = text.find(" ", raw_next_start, chunk_end)
        next_newline = text.find("\n", raw_next_start, chunk_end)
        candidates = [idx for idx in (next_space, next_newline) if idx != -1]
        if candidates:
            aligned = min(candidates) + 1
            if aligned < chunk_end:
                return aligned

    # Skip leading whitespace at the start of the next chunk
    cursor = raw_next_start
    while cursor < chunk_end and text[cursor].isspace():
        cursor += 1
    return cursor if cursor < chunk_end else raw_next_start


def chunk_document(
    doc_id: str,
    filename: str,
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[ChunkRecord]:
    """Split extracted document pages into overlapping, boundary-aware ChunkRecords.

    Args:
        doc_id: Short unique document ID (e.g., `doc_a1b2c3d4`).
        filename: Original filename stored alongside every chunk for citation rendering.
        pages: Ordered list of `{"page": int, "text": str}` dictionaries.
        chunk_size: Target maximum length of each chunk in characters.
        overlap: Approximate number of trailing characters carried into the next chunk.

    Returns:
        Ordered list of `ChunkRecord` objects with deterministic chunk IDs.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    # Guard against invalid overlap values so forward progress is always guaranteed
    effective_overlap = max(0, min(overlap, chunk_size - 1))
    lookback = min(120, max(20, chunk_size // 2))

    chunks: list[ChunkRecord] = []
    global_idx = 0

    for page_entry in pages:
        page_num = int(page_entry["page"])
        text = normalize_text(str(page_entry.get("text", "")))
        if not text:
            continue

        start = 0
        text_len = len(text)

        while start < text_len:
            target_end = min(start + chunk_size, text_len)
            end = _find_clean_split_point(text, start, target_end, lookback=lookback)

            # Safety guard: always advance by at least 1 character
            if end <= start:
                end = target_end

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{doc_id}_p{page_num}_c{global_idx}",
                        doc_id=doc_id,
                        filename=filename,
                        page=page_num,
                        chunk_index=global_idx,
                        char_count=len(chunk_text),
                        word_count=len(chunk_text.split()),
                        text=chunk_text,
                    )
                )
                global_idx += 1

            # Reached the end of this page
            if end >= text_len:
                break

            # Step backwards by `effective_overlap` to carry context into the next chunk
            raw_next_start = max(start + 1, end - effective_overlap)
            next_start = _align_overlap_start(text, raw_next_start, end)

            # Final progress check to eliminate any possibility of an infinite loop
            start = next_start if next_start > start else end

    return chunks
