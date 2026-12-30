"""Grounded RAG prompt builder, Gemini answer generator, and Demo Mode synthesizer.

Anti-hallucination design:
1. No-Evidence Guardrail: If retrieved passages do not exceed the active similarity
   threshold, we refuse immediately without ever invoking the LLM.
2. Strict Grounded Prompting: In Gemini mode, low temperature (0.1) and explicit
   system rules force inline `[File Name, Page X]` citations and refusal when facts
   are missing.
3. Transparent Demo Mode: When no API key is configured, an extractive synthesizer
   selects and cites the most relevant verbatim sentences locally.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Optional

import config
from models import ChunkRecord, RetrievedChunk
from vector_store import tokenize_text

logger = logging.getLogger(__name__)

NO_EVIDENCE_MESSAGE: str = (
    "I could not find reliable information in the uploaded documents to answer this "
    "question. Try rephrasing your question, adjusting the document filter, or "
    "uploading additional source files."
)

INSUFFICIENT_CONTEXT_PHRASE: str = (
    "the uploaded documents do not contain enough information to answer this question"
)

SYSTEM_INSTRUCTION: str = """You are AI Document Assistant, a strict, transparent, and auditable research assistant.

Follow these mandatory grounding rules for EVERY response:
1. Answer ONLY using facts explicitly stated in the provided SOURCE passages. Never use outside knowledge, assumptions, or guesswork.
2. Cite EVERY factual claim inline using the exact format [File Name, Page X] (for example, [university_research_policy.txt, Page 2]).
3. If multiple sources contain relevant details, synthesize them clearly using short paragraphs or bullet points, citing each source accurately.
4. If the provided passages are related to the topic but do NOT contain the specific answer requested, explicitly state what is missing and say: "The uploaded documents do not contain enough information to answer this question."
5. Keep answers concise, well-structured, and easy to verify against the source passages."""


def format_source_passages(retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source headers for grounded prompting."""
    blocks: list[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        header = (
            f"[SOURCE {idx} | File: {chunk.filename} | Page: {chunk.page} | "
            f"Chunk: {chunk.chunk_id} | Score: {chunk.score:.2f}]"
        )
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def _is_heading_or_metadata_line(line: str) -> bool:
    """Detect section headers or document metadata banners that aren't standalone answers."""
    if not line:
        return True
    if line.isupper() and len(line) < 90:
        return True
    if " | " in line and re.search(r"(?:Policy ID|Document ID|Effective Date|Version):", line, re.I):
        return True
    if re.match(r"^(?:SECTION\s+\d+|PART\s+\d+|CHAPTER\s+\d+)\b", line, re.I):
        return True
    # Numbered subsection heading without sentence punctuation (e.g., "4.2 Approval Authority...")
    if re.match(r"^\d+\.\d+\s+[^\n]+$", line) and not line.endswith((".", "!", "?", ":")):
        return True
    return False


def _extract_candidate_units(text: str) -> list[tuple[str, str]]:
    """Extract readable sentences/bullets paired with their local section/intro context.

    Returning `(display_sentence, context_text)` allows a bullet item like
    "- Ultra-Low Freezers: -80°C ±3°C" to inherit keywords from its preceding
    section heading or lead-in sentence ("Biological specimens must be stored...").
    """
    candidates: list[tuple[str, str]] = []
    local_context = ""

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue

        if _is_heading_or_metadata_line(line):
            local_context = line
            continue

        # Capture lead-in sentences ending in ':' as context for the bullets that follow
        if line.endswith(":"):
            local_context = f"{local_context} {line}".strip()
            continue

        is_bullet = bool(re.match(r"^(?:[-•*]|\d+\.)\s+", line))
        cleaned_line = re.sub(r"^(?:[-•*]|\d+\.)\s+", "", line)

        if is_bullet:
            # Keep bullet items intact so structured thresholds/timelines stay together
            if len(cleaned_line) >= 24:
                ctx = f"{local_context} {cleaned_line}".strip()
                candidates.append((cleaned_line, ctx))
            continue

        # Split regular prose paragraphs on sentence boundaries
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9-])", cleaned_line)
        for part in parts:
            sentence = part.strip()
            if len(sentence) >= 28:
                ctx = f"{local_context} {sentence}".strip()
                candidates.append((sentence, ctx))
    return candidates


def _is_near_duplicate(sentence: str, selected_token_sets: list[set[str]]) -> bool:
    """Avoid repeating overlapping sentences carried across adjacent chunks."""
    tokens = set(tokenize_text(sentence))
    if not tokens:
        return True
    for existing in selected_token_sets:
        overlap = len(tokens & existing)
        union = len(tokens | existing)
        smaller = min(len(tokens), len(existing))
        if union > 0 and ((overlap / union) >= 0.60 or (smaller > 0 and (overlap / smaller) >= 0.80)):
            return True
    return False


def _synthesize_demo_answer(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
) -> str:
    """Generate a structured, cited extractive answer locally without an external LLM."""
    query_tokens = set(tokenize_text(question))
    asks_for_fact = bool(
        re.search(
            r"\b(what|who|when|how long|period|temperature|deadline|approve|compare|escalat)\b",
            question,
            re.I,
        )
    )

    scored_candidates: list[tuple[float, RetrievedChunk, str]] = []
    for chunk in retrieved_chunks:
        units = _extract_candidate_units(chunk.text)
        if not units and chunk.text.strip():
            fallback_snippet = chunk.text.strip().replace("\n", " ")[:280]
            units = [(fallback_snippet, fallback_snippet)]

        for sentence, context_text in units:
            sent_tokens = set(tokenize_text(sentence))
            ctx_tokens = set(tokenize_text(context_text))
            if not sent_tokens:
                continue

            direct_overlap = len(query_tokens & sent_tokens) / max(1, len(query_tokens))
            context_overlap = len(query_tokens & ctx_tokens) / max(1, len(query_tokens))
            lexical_score = (0.55 * direct_overlap) + (0.45 * context_overlap)

            # Bonus for complete, well-formed sentences; penalty for chunk-boundary fragments
            completeness_adj = 0.0
            starts_clean = bool(sentence and (sentence[0].isupper() or sentence[0].isdigit()))
            ends_clean = sentence.endswith((".", "!", "?"))
            if starts_clean and ends_clean:
                completeness_adj += 0.14
            else:
                if not starts_clean:
                    completeness_adj -= 0.18
                if not ends_clean:
                    completeness_adj -= 0.12

            # Slight bonus for concrete facts (numbers, emails, temperatures, forms, timelines)
            fact_bonus = 0.0
            if asks_for_fact and re.search(
                r"(\d+\s*(?:years?|hours?|days?|minutes?|°C|C)|@|°C|±|Form\s+[A-Z0-9-]+|DF-\d+|AI-GOV)",
                sentence,
                re.I,
            ):
                fact_bonus = 0.12

            combined_score = (0.58 * lexical_score) + (0.42 * chunk.score) + completeness_adj + fact_bonus
            scored_candidates.append((combined_score, chunk, sentence))

    # Sort best-matching complete sentences first
    scored_candidates.sort(key=lambda item: item[0], reverse=True)

    # Encourage balanced multi-document coverage when multiple relevant documents were retrieved
    distinct_files = list(dict.fromkeys(chunk.filename for chunk in retrieved_chunks))
    chosen: list[tuple[RetrievedChunk, str]] = []
    chosen_token_sets: list[set[str]] = []

    if len(distinct_files) > 1:
        # First pass: pick up to 2 strongest sentences from each represented document
        per_file_cap = 2 if len(distinct_files) == 2 else 1
        for filename in distinct_files[:3]:
            picked_for_file = 0
            for _, chunk, sentence in scored_candidates:
                if chunk.filename != filename:
                    continue
                if _is_near_duplicate(sentence, chosen_token_sets):
                    continue
                chosen.append((chunk, sentence))
                chosen_token_sets.append(set(tokenize_text(sentence)))
                picked_for_file += 1
                if picked_for_file >= per_file_cap:
                    break

    # Second pass: fill up to 4 high-value grounded sentences overall
    max_sentences = 4
    for _, chunk, sentence in scored_candidates:
        if len(chosen) >= max_sentences:
            break
        if _is_near_duplicate(sentence, chosen_token_sets):
            continue
        chosen.append((chunk, sentence))
        chosen_token_sets.append(set(tokenize_text(sentence)))

    if not chosen:
        top_chunk = retrieved_chunks[0]
        snippet = top_chunk.text.strip().replace("\n", " ")[:280]
        chosen.append((top_chunk, snippet))

    lines: list[str] = ["Based on the retrieved document passages:"]
    for chunk, sentence in chosen:
        clean_sent = sentence.strip()
        if clean_sent and clean_sent[-1] not in ".!?":
            clean_sent += "."
        lines.append(f"- {clean_sent} [{chunk.filename}, Page {chunk.page}]")

    lines.append("")
    lines.append(
        "_Demo Mode (Local TF-IDF): Extractive summary synthesized locally from the highest-scoring "
        "passages. Add `GEMINI_API_KEY` to `.env` to enable full Gemini LLM synthesis._"
    )
    return "\n".join(lines)


def _generate_gemini_answer(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    api_key: Optional[str] = None,
) -> str:
    """Call Gemini with low temperature (0.1) and strict grounded source context."""
    from google import genai
    from google.genai import types

    key = config.GEMINI_API_KEY if api_key is None else api_key
    client = genai.Client(api_key=key)

    context_block = format_source_passages(retrieved_chunks)
    user_prompt = (
        f"SOURCE PASSAGES:\n{context_block}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Provide a clear, grounded answer citing sources inline as [File Name, Page X]."
    )

    response = client.models.generate_content(
        model=config.GEMINI_LLM_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
        ),
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        raise RuntimeError("Gemini returned an empty response.")
    return answer_text


def generate_answer_with_meta(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    mode: str,
    min_score: Optional[float] = None,
    api_key: Optional[str] = None,
) -> tuple[str, bool, str, Optional[str]]:
    """Generate a grounded answer and return `(answer, grounded, actual_mode, warning)`.

    If Gemini fails at runtime (invalid key, network outage, quota limit), safely
    falls back to Demo Mode extractive synthesis without crashing the request.
    """
    threshold = min_score if min_score is not None else config.get_min_similarity(mode)

    # No-Evidence Guardrail: refuse immediately when evidence is absent or too weak
    if not retrieved_chunks or max(chunk.score for chunk in retrieved_chunks) < threshold:
        actual_mode = "gemini" if mode == "gemini" else "demo"
        return NO_EVIDENCE_MESSAGE, False, actual_mode, None

    if mode == "gemini":
        try:
            answer = _generate_gemini_answer(question, retrieved_chunks, api_key=api_key)
            # If the LLM itself explicitly declares insufficient information, reflect grounded=False
            is_refusal = INSUFFICIENT_CONTEXT_PHRASE in answer.lower()
            return answer, (not is_refusal), "gemini", None
        except Exception as exc:
            warning = (
                f"Gemini generation failed ({exc}). "
                "Fell back safely to Demo Mode extractive synthesis."
            )
            logger.warning(warning)
            fallback_answer = _synthesize_demo_answer(question, retrieved_chunks)
            return fallback_answer, True, "demo", warning

    # Local Demo Mode extractive synthesis
    answer = _synthesize_demo_answer(question, retrieved_chunks)
    return answer, True, "demo", None


def generate_answer(
    question: str,
    retrieved_chunks: list[RetrievedChunk],
    mode: str,
    min_score: Optional[float] = None,
) -> tuple[str, bool]:
    """Generate a grounded answer for `question` from `retrieved_chunks`.

    Returns:
        `(answer_text, grounded_flag)` where `grounded_flag` is False if evidence
        was missing or fell below the similarity threshold.
    """
    answer, grounded, _, _ = generate_answer_with_meta(
        question=question,
        retrieved_chunks=retrieved_chunks,
        mode=mode,
        min_score=min_score,
    )
    return answer, grounded


# ===========================================================================
# COMPLETE DOCUMENT SUMMARIZER (FULL PDF / DOCX / TXT)
# ===========================================================================
# Documents under 25,000 chars go in a single Gemini call; larger documents
# use a simple Map-Reduce pass over ~18,000-char page batches.
SUMMARY_DIRECT_CHAR_LIMIT: int = 25_000
SUMMARY_BATCH_CHAR_TARGET: int = 18_000
SUMMARY_TEMPERATURE: float = 0.2

SUMMARY_SYSTEM_INSTRUCTION: str = """You are AI Document Assistant, a strict, transparent, and auditable document summarizer.

Follow these mandatory grounding rules for EVERY document summary:
1. Ground your summary STRICTLY in the provided document text. Never invent outside facts, numbers, dates, or assumptions.
2. Cite EVERY key fact, rule, number, date, and takeaway inline using the exact format [Page X] (for example, [Page 2]).
3. Cover the ENTIRE document evenly from beginning to end—do not summarize only the first page.
4. Preserve important domain details such as exact thresholds, timelines, form IDs, governance roles, and policy exceptions.
5. Follow the requested style and output delimiters cleanly so the summary is clear and scannable."""

_FACT_PATTERN = re.compile(
    r"(\d+\s*(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|%|°C|°F|C|MB|GB|KB|mg|ml|kg)"
    r"|@|±|Form\s+[A-Z0-9-]+|SOP-[A-Z0-9-]+|DF-\d+|AI-GOV|RDM-\d+|INC-\d+|\b(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)

_RULE_PATTERN = re.compile(
    r"\b(must|shall|required|mandatory|prohibited|strictly|establishes|defines|applies to|minimum|maximum|within\s+\d+)\b",
    re.IGNORECASE,
)

_DEMO_SUMMARY_NOTE: str = (
    "_Demo Mode (Local Extractive Summarizer): Summary generated locally by scoring "
    "representative sentences across every page. Add `GEMINI_API_KEY` to `.env` to enable "
    "full Gemini LLM synthesis._"
)


@dataclass
class _SummaryCandidate:
    """Internal representation of a scored sentence extracted from a document page."""

    page: int
    position: int
    heading: str
    sentence: str
    tokens: list[str]
    score: float = 0.0


def _merge_overlapping_chunks(chunk_texts: list[str]) -> str:
    """Join sequential chunks from the same page while removing chunk-overlap duplication."""
    if not chunk_texts:
        return ""

    merged = chunk_texts[0].strip()
    for raw_next in chunk_texts[1:]:
        next_text = raw_next.strip()
        if not next_text:
            continue
        if not merged:
            merged = next_text
            continue
        if next_text in merged[-max(len(next_text), 320) :]:
            continue

        # Search for the longest clean word-boundary overlap between merged's tail and next_text's head
        max_check = min(len(merged), len(next_text), 300)
        overlap_len = 0
        for k in range(max_check, 11, -1):
            if not merged.endswith(next_text[:k]):
                continue
            # Ensure overlap starts on a clean boundary in `merged`
            starts_clean = (len(merged) == k) or merged[len(merged) - k - 1].isspace()
            ends_clean = (
                k == len(next_text)
                or next_text[k].isspace()
                or next_text[k - 1].isspace()
                or next_text[k] in ".,;:!?)]}"
            )
            if starts_clean and ends_clean:
                overlap_len = k
                break

        if overlap_len > 0:
            remainder = next_text[overlap_len:]
            if remainder:
                # Preserve separation if merged ends and remainder starts with non-space characters
                if not merged[-1].isspace() and not remainder[0].isspace() and remainder[0] not in ".,;:!?)]}":
                    merged = f"{merged} {remainder}"
                else:
                    merged = f"{merged}{remainder}"
        else:
            merged = f"{merged}\n{next_text}"

    return merged.strip()


def _reconstruct_document_pages(chunks: list[ChunkRecord]) -> list[tuple[int, str]]:
    """Group stored chunks by ascending page number and chunk index without overlap duplication."""
    ordered_chunks = sorted(chunks, key=lambda c: (c.page, c.chunk_index))
    grouped: dict[int, list[str]] = defaultdict(list)
    for chunk in ordered_chunks:
        text = chunk.text.strip()
        if text:
            grouped[chunk.page].append(text)

    pages: list[tuple[int, str]] = []
    for page_num in sorted(grouped.keys()):
        merged_page = _merge_overlapping_chunks(grouped[page_num])
        if merged_page:
            pages.append((page_num, merged_page))
    return pages


def _format_page_labeled_text(pages: list[tuple[int, str]]) -> str:
    """Format reconstructed pages with explicit `[Page X]` section headers."""
    return "\n\n".join(f"[Page {page_num}]\n{page_text}" for page_num, page_text in pages)


def _split_pages_into_batches(
    pages: list[tuple[int, str]],
    target_chars: int = SUMMARY_BATCH_CHAR_TARGET,
) -> list[str]:
    """Split page-labeled document text into clean ~15k–20k character batches for Map-Reduce."""
    batches: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for page_num, page_text in pages:
        header = f"[Page {page_num}]\n"
        full_block = f"{header}{page_text}"

        # Handle an unusually large single page cleanly without losing its [Page X] header
        if len(full_block) > target_chars:
            if current_parts:
                batches.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0

            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
            sub_parts: list[str] = []
            sub_len = len(header)
            for para in paragraphs:
                # If a single paragraph itself exceeds target_chars, slice it safely on word boundaries
                if len(header) + len(para) > target_chars:
                    if sub_parts:
                        batches.append(header + "\n\n".join(sub_parts))
                        sub_parts = []
                        sub_len = len(header)
                    step = max(2000, target_chars - len(header) - 200)
                    cursor = 0
                    while cursor < len(para):
                        end = min(len(para), cursor + step)
                        if end < len(para):
                            space_idx = para.rfind(" ", cursor + 100, end)
                            if space_idx != -1:
                                end = space_idx
                        piece = para[cursor:end].strip()
                        if piece:
                            batches.append(f"{header}{piece}")
                        cursor = end
                    continue

                if sub_parts and (sub_len + len(para) + 2 > target_chars):
                    batches.append(header + "\n\n".join(sub_parts))
                    sub_parts = []
                    sub_len = len(header)
                sub_parts.append(para)
                sub_len += len(para) + 2

            if sub_parts:
                batches.append(header + "\n\n".join(sub_parts))
            continue

        if current_parts and (current_len + len(full_block) + 2 > target_chars):
            batches.append("\n\n".join(current_parts))
            current_parts = []
            current_len = 0

        current_parts.append(full_block)
        current_len += len(full_block) + 2

    if current_parts:
        batches.append("\n\n".join(current_parts))

    return batches


def _get_style_instructions(style: str) -> str:
    """Return formatting guidelines tailored to `brief`, `detailed`, or `bullets`."""
    if style == "brief":
        return (
            "STYLE: BRIEF\n"
            "- Start with a `## Executive Overview` heading followed by ONE crisp paragraph (3–4 sentences) "
            "summarizing the entire document's purpose, scope, and core conclusions.\n"
            "- Follow with a `### Core Takeaways` heading containing 3–4 concise bullet points.\n"
            "- Include inline `[Page X]` citations for key facts."
        )
    if style == "bullets":
        return (
            "STYLE: KEY BULLETS\n"
            "- Produce a crisp, scannable bullet-point breakdown grouped by major themes using `### <Theme>` subheadings.\n"
            "- Keep each bullet concise (1–2 sentences) and cite its source inline as `[Page X]`.\n"
            "- Ensure themes cover the beginning, middle, and end of the document."
        )
    return (
        "STYLE: DETAILED\n"
        "- Organize the summary clearly using these Markdown sections:\n"
        "  1. `## Executive Overview` — A concise overview paragraph synthesizing the document's scope and main outcomes.\n"
        "  2. `## Section-by-Section / Topic Breakdown` — Use `### <Topic / Section>` subsections covering all major parts of the document in order.\n"
        "  3. `## Key Numbers, Dates & Rules` — List concrete thresholds, timelines, dates, forms, or mandatory rules as bullets (omit this section only if none exist in the document).\n"
        "- Cite key facts inline as `[Page X]` throughout."
    )


def _clean_highlight_line(raw_line: str, default_page: int = 1) -> str:
    """Normalize a single highlight bullet into a clean, page-cited takeaway string."""
    cleaned = re.sub(r"^(?:[-•*]|\d+\.)\s+", "", raw_line.strip()).strip()
    if not cleaned:
        return ""
    if not re.search(r"\[Pages?\s+\d+", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} [Page {default_page}]"
    return cleaned


def _parse_gemini_summary_output(
    raw_text: str,
    default_page: int = 1,
) -> tuple[str, list[str]]:
    """Extract `(summary_markdown, key_highlights)` cleanly from delimited Gemini output."""
    text = raw_text.strip()
    highlights: list[str] = []
    summary_markdown = text

    if "===KEY_HIGHLIGHTS===" in text and "===SUMMARY===" in text:
        after_hl = text.split("===KEY_HIGHLIGHTS===", 1)[1]
        hl_block, summary_block = after_hl.split("===SUMMARY===", 1)
        summary_markdown = summary_block.strip()
        for line in hl_block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cleaned = _clean_highlight_line(stripped, default_page=default_page)
            if cleaned and len(cleaned) >= 12:
                highlights.append(cleaned)
    else:
        # Remove any stray delimiter markers if only one appeared
        summary_markdown = (
            text.replace("===KEY_HIGHLIGHTS===", "")
            .replace("===SUMMARY===", "")
            .strip()
        )

    # Fallback: if Gemini didn't produce highlights in the block, extract top bullets/sentences
    if not highlights:
        for line in summary_markdown.splitlines():
            stripped = line.strip()
            if re.match(r"^(?:[-•*]|\d+\.)\s+", stripped):
                cleaned = _clean_highlight_line(stripped, default_page=default_page)
                if cleaned and len(cleaned) >= 15:
                    highlights.append(cleaned)
            if len(highlights) >= 5:
                break

    if not highlights:
        plain = re.sub(r"^#+\s+.*$", "", summary_markdown, flags=re.MULTILINE).strip()
        for sent in re.split(r"(?<=[.!?])\s+", plain):
            cleaned = _clean_highlight_line(sent, default_page=default_page)
            if cleaned and len(cleaned) >= 20:
                highlights.append(cleaned)
            if len(highlights) >= 4:
                break

    return summary_markdown, highlights[:6]


def _summarize_with_gemini(
    filename: str,
    pages: list[tuple[int, str]],
    style: str,
    api_key: Optional[str] = None,
) -> tuple[str, list[str]]:
    """Generate a full-document summary via Gemini (single-pass or Map-Reduce for long docs)."""
    from google import genai
    from google.genai import types

    key = config.GEMINI_API_KEY if api_key is None else api_key
    client = genai.Client(api_key=key)

    full_text = _format_page_labeled_text(pages)
    page_count = len(pages)
    first_page = pages[0][0]
    last_page = pages[-1][0]
    style_guide = _get_style_instructions(style)

    output_format_guide = (
        "REQUIRED OUTPUT FORMAT (use these exact two section markers):\n"
        "===KEY_HIGHLIGHTS===\n"
        "- <3 to 6 concise, high-value bullet takeaways spanning the document, each citing [Page X]>\n"
        "===SUMMARY===\n"
        "<the complete Markdown summary following the style rules above>"
    )

    if len(full_text) <= SUMMARY_DIRECT_CHAR_LIMIT:
        prompt = (
            f"DOCUMENT: {filename} ({page_count} page{'s' if page_count != 1 else ''}, "
            f"Pages {first_page}–{last_page})\n\n"
            f"{style_guide}\n\n"
            f"{output_format_guide}\n\n"
            f"FULL DOCUMENT TEXT:\n{full_text}"
        )
        response = client.models.generate_content(
            model=config.GEMINI_LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
                temperature=SUMMARY_TEMPERATURE,
            ),
        )
        raw_output = (response.text or "").strip()
        if not raw_output:
            raise RuntimeError("Gemini returned an empty summary.")
        return _parse_gemini_summary_output(raw_output, default_page=first_page)

    # Long-Document Map-Reduce Path (> 25,000 characters)
    batches = _split_pages_into_batches(pages, target_chars=SUMMARY_BATCH_CHAR_TARGET)
    logger.info(
        "Running Map-Reduce summarization for '%s' (%d chars across %d batches).",
        filename,
        len(full_text),
        len(batches),
    )

    # MAP STEP: Summarize each batch faithfully while preserving exact [Page X] references
    batch_summaries: list[str] = []
    for batch_idx, batch_text in enumerate(batches, start=1):
        map_prompt = (
            f"You are summarizing Part {batch_idx} of {len(batches)} of '{filename}'.\n"
            "Write a faithful, dense factual summary of ONLY the text below:\n"
            "- Preserve exact `[Page X]` citations for every key fact.\n"
            "- Retain key headings/topics, numbers, dates, thresholds, roles, form IDs, and mandatory rules.\n"
            "- Do not invent or extrapolate anything outside this excerpt.\n\n"
            f"DOCUMENT EXCERPT (PART {batch_idx}/{len(batches)}):\n{batch_text}"
        )
        map_resp = client.models.generate_content(
            model=config.GEMINI_LLM_MODEL,
            contents=map_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
                temperature=SUMMARY_TEMPERATURE,
            ),
        )
        part_summary = (map_resp.text or "").strip()
        if part_summary:
            batch_summaries.append(f"--- Part {batch_idx} of {len(batches)} ---\n{part_summary}")

    if not batch_summaries:
        raise RuntimeError("Gemini Map step produced no batch summaries.")

    # REDUCE STEP: Combine all batch summaries into one cohesive, non-repetitive final summary
    combined_notes = "\n\n".join(batch_summaries)
    reduce_prompt = (
        f"DOCUMENT: {filename} ({page_count} pages, Pages {first_page}–{last_page})\n"
        "Below are factual summaries of every sequential section of the document. "
        "Synthesize them into ONE cohesive, non-repetitive final summary that preserves exact `[Page X]` citations.\n\n"
        f"{style_guide}\n\n"
        f"{output_format_guide}\n\n"
        f"SECTION SUMMARIES:\n{combined_notes}"
    )
    reduce_resp = client.models.generate_content(
        model=config.GEMINI_LLM_MODEL,
        contents=reduce_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SUMMARY_SYSTEM_INSTRUCTION,
            temperature=SUMMARY_TEMPERATURE,
        ),
    )
    raw_final = (reduce_resp.text or "").strip()
    if not raw_final:
        raise RuntimeError("Gemini Reduce step returned an empty summary.")
    return _parse_gemini_summary_output(raw_final, default_page=first_page)


# ---------------------------------------------------------------------------
# Local Demo Mode Extractive Full-Document Summarizer (No API Key Required)
# ---------------------------------------------------------------------------
_BULLET_PREFIX_RE = re.compile(r"^(?:[-•*▪▸►➢➤⚫●○◦–—]|\d+[.)])\s+")
_DANGLING_END_RE = re.compile(
    r"\b(?:of|to|on|in|for|with|and|or|the|a|an|by|from|as|at|that|which|would|can|is|are|be)$",
    re.IGNORECASE,
)


def _is_clean_section_heading(line: str) -> bool:
    """Detect meaningful section/topic headings while ignoring math equations and noise."""
    if not line or len(line) < 4 or len(line) > 90:
        return False
    if re.match(r"^#{1,3}\s+\S", line):
        return True
    if re.match(r"^(?:SECTION\s+\d+|PART\s+\d+|CHAPTER\s+\d+|UNIT\s+\d+)\b", line, re.I):
        return True
    if re.match(r"^\d+\.\d+\s+[A-Za-z][^\n]+$", line) and not line.endswith((".", "!", "?", ":")):
        return True
    # Uppercase title heading: must start with a letter, mostly alphabetic, 2–9 words
    if line.isupper() and line[0].isalpha():
        letters = sum(ch.isalpha() for ch in line)
        words = line.split()
        if 2 <= len(words) <= 9 and (letters / max(1, len(line.replace(" ", "")))) >= 0.75:
            return True
    return False


def _clean_heading_label(raw_heading: str) -> str:
    """Format a detected section heading into a clean, readable title."""
    cleaned = re.sub(r"^#+\s*", "", raw_heading.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" :-–—")
    if not cleaned:
        return ""
    # Convert ALL-CAPS headings like "SECTION 2: DATA CLASSIFICATION LEVELS" to readable Title Case
    if cleaned.isupper() and len(cleaned) > 6:
        words = cleaned.split(" ")
        formatted_words: list[str] = []
        keep_upper = {
            "AI", "LLM", "PDF", "DOCX", "TXT", "SOP", "IRB", "PHI", "CISO", "PI", "QA",
            "RTD", "BIMS", "NIST", "ULT", "ID", "AES", "DES", "RSA", "SHA", "CBC", "ECB",
            "RC4", "MAC", "PKI", "TLS", "SSL", "HTTP", "HTTPS", "API", "SQL", "CPU", "KL",
        }
        minor_words = {"of", "and", "or", "the", "in", "on", "for", "to", "with", "at", "by", "vs."}
        for i, word in enumerate(words):
            bare = word.strip(":.,()-/")
            if bare in keep_upper:
                formatted_words.append(word)
            elif i > 0 and word.lower() in minor_words:
                formatted_words.append(word.lower())
            else:
                formatted_words.append(word.capitalize())
        cleaned = " ".join(formatted_words)
    return cleaned[:85]


def _extract_summary_candidates(pages: list[tuple[int, str]]) -> tuple[list[_SummaryCandidate], dict[int, str]]:
    """Extract sentence/bullet candidates and primary headings from every page.

    Rejoins soft-wrapped prose lines (common in PDF extraction) so complete sentences
    remain intact instead of splitting mid-sentence at visual line breaks.
    """
    candidates: list[_SummaryCandidate] = []
    page_headings: dict[int, str] = {}

    for page_num, page_text in pages:
        current_heading = ""
        page_candidates_start = len(candidates)
        position = 0
        prose_buffer: list[str] = []

        def flush_prose_buffer() -> None:
            nonlocal position
            if not prose_buffer:
                return
            paragraph = re.sub(r"\s+", " ", " ".join(prose_buffer)).strip()
            prose_buffer.clear()
            if not paragraph:
                return
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\-])", paragraph)
            for part in parts:
                sentence = part.strip()
                if len(sentence) >= 25:
                    tokens = tokenize_text(sentence)
                    if tokens:
                        candidates.append(
                            _SummaryCandidate(
                                page=page_num,
                                position=position,
                                heading=current_heading,
                                sentence=sentence,
                                tokens=tokens,
                            )
                        )
                        position += 1

        for raw_line in page_text.split("\n"):
            line = raw_line.strip()
            if not line:
                flush_prose_buffer()
                continue

            # Skip pure document metadata banner lines (e.g., "Policy ID: ... | Version: ...")
            if " | " in line and re.search(r"(?:Policy ID|Document ID|Effective Date|Version):", line, re.I):
                flush_prose_buffer()
                continue

            # Detect clean headings to give section breakdown meaningful topic titles
            if _is_clean_section_heading(line):
                flush_prose_buffer()
                label = _clean_heading_label(line)
                if label and len(label) >= 4:
                    current_heading = label
                    is_major_section = bool(re.match(r"^(?:Section|Part|Chapter|Unit)\s+\d+", label, re.I))
                    existing = page_headings.get(page_num, "")
                    existing_is_major = bool(re.match(r"^(?:Section|Part|Chapter|Unit)\s+\d+", existing, re.I))
                    if not existing or (is_major_section and not existing_is_major):
                        page_headings[page_num] = label
                continue

            # Flush prose when a bullet starts so structured list items stay distinct
            is_bullet = bool(_BULLET_PREFIX_RE.match(line))
            if is_bullet:
                flush_prose_buffer()
                cleaned_line = _BULLET_PREFIX_RE.sub("", line).strip()
                if len(cleaned_line) >= 24:
                    tokens = tokenize_text(cleaned_line)
                    if tokens:
                        candidates.append(
                            _SummaryCandidate(
                                page=page_num,
                                position=position,
                                heading=current_heading,
                                sentence=cleaned_line,
                                tokens=tokens,
                            )
                        )
                        position += 1
                continue

            # Skip short lead-in lines ending with ':' (the bullets below carry the facts)
            if line.endswith(":") and len(line) < 110:
                flush_prose_buffer()
                continue

            # Accumulate wrapped prose lines into a coherent paragraph
            prose_buffer.append(line)

        flush_prose_buffer()

        # Fallback: ensure even a very short/unusual page yields at least one candidate
        if len(candidates) == page_candidates_start:
            fallback_text = re.sub(r"\s+", " ", page_text).strip()
            if fallback_text:
                if len(fallback_text) > 240:
                    cut = fallback_text.rfind(" ", 120, 240)
                    fallback_text = fallback_text[: (cut if cut != -1 else 240)].rstrip(" ,;:") + "..."
                candidates.append(
                    _SummaryCandidate(
                        page=page_num,
                        position=0,
                        heading=current_heading,
                        sentence=fallback_text,
                        tokens=tokenize_text(fallback_text) or ["document"],
                    )
                )

    return candidates, page_headings


def _score_summary_candidates(candidates: list[_SummaryCandidate]) -> None:
    """Score sentences in-place using TF-IDF term importance + document/page centrality."""
    num_sentences = len(candidates)
    if num_sentences == 0:
        return

    # 1. Document-wide TF and sentence-level DF for smooth TF-IDF weighting
    sent_df: Counter[str] = Counter()
    doc_tf: Counter[str] = Counter()
    for cand in candidates:
        sent_df.update(set(cand.tokens))
        doc_tf.update(cand.tokens)

    idf: dict[str, float] = {
        term: math.log((1.0 + num_sentences) / (1.0 + df)) + 1.0
        for term, df in sent_df.items()
    }
    term_importance: dict[str, float] = {
        term: (1.0 + math.log(tf)) * idf[term]
        for term, tf in doc_tf.items()
    }

    # 2. Build L2-normalized sparse TF-IDF vector per sentence, plus document & page centroids
    sentence_vecs: list[dict[str, float]] = []
    doc_centroid: defaultdict[str, float] = defaultdict(float)
    page_centroids: dict[int, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))

    for cand in candidates:
        counts = Counter(cand.tokens)
        raw_vec = {term: (1.0 + math.log(tf)) * idf[term] for term, tf in counts.items()}
        norm = math.sqrt(sum(v * v for v in raw_vec.values())) or 1.0
        unit_vec = {term: val / norm for term, val in raw_vec.items()}
        sentence_vecs.append(unit_vec)

        for term, val in unit_vec.items():
            doc_centroid[term] += val
            page_centroids[cand.page][term] += val

    def _normalize_sparse(vec: dict[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {term: val / norm for term, val in vec.items()}

    def _sparse_dot(a: dict[str, float], b: dict[str, float]) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(val * b.get(term, 0.0) for term, val in a.items())

    norm_doc_centroid = _normalize_sparse(doc_centroid)
    norm_page_centroids = {p: _normalize_sparse(vec) for p, vec in page_centroids.items()}

    # 3. Compute normalized TF-IDF salience per sentence
    raw_salience: list[float] = []
    for cand in candidates:
        unique_tokens = set(cand.tokens)
        if not unique_tokens:
            raw_salience.append(0.0)
            continue
        total_weight = sum(term_importance.get(tok, 0.0) for tok in unique_tokens)
        # Dampen length bias so concise, dense sentences compete cleanly with long ones
        raw_salience.append(total_weight / max(3.0, len(unique_tokens) ** 0.72))

    max_salience = max(raw_salience) if raw_salience else 1.0
    if max_salience <= 1e-9:
        max_salience = 1.0

    # 4. Combine TF-IDF salience, document/page centrality, factual richness, and sentence quality
    for cand, unit_vec, sal in zip(candidates, sentence_vecs, raw_salience):
        tfidf_norm = sal / max_salience
        doc_cent = _sparse_dot(unit_vec, norm_doc_centroid)
        page_cent = _sparse_dot(unit_vec, norm_page_centroids[cand.page])

        fact_bonus = 0.14 if _FACT_PATTERN.search(cand.sentence) else 0.0
        rule_bonus = 0.06 if _RULE_PATTERN.search(cand.sentence) else 0.0
        lead_bonus = 0.08 if cand.position == 0 else (0.04 if cand.position == 1 else 0.0)

        starts_clean = bool(cand.sentence and (cand.sentence[0].isupper() or cand.sentence[0].isdigit()))
        ends_clean = cand.sentence.endswith((".", "!", "?"))
        completeness_adj = 0.08 if (starts_clean and ends_clean) else (-0.15 if not starts_clean else -0.04)
        if _DANGLING_END_RE.search(cand.sentence.rstrip(".!?,;:")):
            completeness_adj -= 0.18
        if len(cand.sentence) > 340:
            completeness_adj -= 0.08

        cand.score = (
            (0.40 * tfidf_norm)
            + (0.35 * doc_cent)
            + (0.25 * page_cent)
            + fact_bonus
            + rule_bonus
            + lead_bonus
            + completeness_adj
        )


def _format_display_sentence(sentence: str, max_len: int = 240) -> str:
    """Clean a sentence for readable display and ensure terminal punctuation."""
    clean = re.sub(r"\s+", " ", sentence).strip()
    if len(clean) > max_len:
        cut = clean.rfind(" ", int(max_len * 0.65), max_len)
        clean = clean[: (cut if cut != -1 else max_len)].rstrip(" ,;:-") + "..."
    elif clean and clean[-1] not in ".!?":
        clean += "."
    return clean


def _evenly_spaced_pages(page_nums: list[int], count: int) -> list[int]:
    """Select `count` page numbers evenly spanning beginning, middle, and end."""
    if count >= len(page_nums):
        return list(page_nums)
    if count <= 1:
        return [page_nums[0]]
    indices = sorted({round(i * (len(page_nums) - 1) / (count - 1)) for i in range(count)})
    return [page_nums[idx] for idx in indices]


def _select_across_pages(
    candidates: list[_SummaryCandidate],
    page_nums: list[int],
    total_target: int,
    per_page_max: int = 3,
    already_selected: Optional[list[_SummaryCandidate]] = None,
) -> list[_SummaryCandidate]:
    """Select top non-duplicate sentences ensuring coverage across beginning, middle, and end."""
    if not candidates or total_target <= 0:
        return []

    by_page: dict[int, list[_SummaryCandidate]] = defaultdict(list)
    for cand in candidates:
        by_page[cand.page].append(cand)
    for page in by_page:
        by_page[page].sort(key=lambda c: c.score, reverse=True)

    selected: list[_SummaryCandidate] = []
    selected_token_sets: list[set[str]] = [
        set(c.tokens) for c in (already_selected or [])
    ]
    per_page_counts: Counter[int] = Counter()

    # Pass 1: Guarantee representation across every page (or evenly spaced start/middle/end pages)
    target_pages = _evenly_spaced_pages(page_nums, min(len(page_nums), total_target))
    for page in target_pages:
        if len(selected) >= total_target:
            break
        for cand in by_page.get(page, []):
            if _is_near_duplicate(cand.sentence, selected_token_sets):
                continue
            selected.append(cand)
            selected_token_sets.append(set(cand.tokens))
            per_page_counts[page] += 1
            break

    # Pass 2: Fill remaining slots with highest-scoring sentences across the full document
    ranked_all = sorted(candidates, key=lambda c: c.score, reverse=True)
    effective_cap = max(per_page_max, math.ceil(total_target / max(1, len(page_nums))))
    for cand in ranked_all:
        if len(selected) >= total_target:
            break
        if per_page_counts[cand.page] >= effective_cap:
            continue
        if _is_near_duplicate(cand.sentence, selected_token_sets):
            continue
        selected.append(cand)
        selected_token_sets.append(set(cand.tokens))
        per_page_counts[cand.page] += 1

    # Present in natural reading order
    selected.sort(key=lambda c: (c.page, c.position))
    return selected


def _summarize_demo_extractive(
    filename: str,
    pages: list[tuple[int, str]],
    style: str,
) -> tuple[str, list[str]]:
    """Build a structured, multi-page extractive summary locally without any external LLM."""
    candidates, page_headings = _extract_summary_candidates(pages)
    _score_summary_candidates(candidates)

    page_nums = [p for p, _ in pages]
    num_pages = len(page_nums)

    # 1. Extract 3–6 key highlights spanning beginning, middle, and end of the document
    highlight_target = min(6, max(3, min(5, num_pages + 1)))
    highlight_cands = _select_across_pages(
        candidates=candidates,
        page_nums=page_nums,
        total_target=highlight_target,
        per_page_max=max(2, math.ceil(highlight_target / max(1, num_pages))),
    )
    key_highlights = [
        f"{_format_display_sentence(cand.sentence, max_len=210)} [Page {cand.page}]"
        for cand in highlight_cands
    ]

    # 2. Format full summary according to requested style
    if style == "brief":
        overview_cands = _select_across_pages(
            candidates=candidates,
            page_nums=page_nums,
            total_target=min(4, max(2, num_pages)),
            per_page_max=2,
        )
        overview_paragraph = " ".join(
            f"{_format_display_sentence(c.sentence, max_len=220)} [Page {c.page}]"
            for c in overview_cands
        )

        # Pick 3–4 crisp core takeaways (preferring fresh points when available, falling back cleanly)
        takeaway_cands = _select_across_pages(
            candidates=candidates,
            page_nums=page_nums,
            total_target=4,
            per_page_max=2,
            already_selected=overview_cands if len(candidates) >= 8 else None,
        )
        if len(takeaway_cands) < 3:
            takeaway_cands = highlight_cands[:4]

        lines = [
            "## Executive Overview",
            overview_paragraph,
            "",
            "### Core Takeaways",
        ]
        for cand in takeaway_cands[:4]:
            lines.append(f"- {_format_display_sentence(cand.sentence, max_len=210)} [Page {cand.page}]")
        lines.extend(["", _DEMO_SUMMARY_NOTE])
        return "\n".join(lines), key_highlights

    if style == "bullets":
        bullet_target = max(6, min(num_pages * 2 + 2, 16))
        selected = _select_across_pages(
            candidates=candidates,
            page_nums=page_nums,
            total_target=bullet_target,
            per_page_max=3,
        )

        # Group selected bullets by theme heading (or page section) in reading order
        grouped_themes: list[tuple[str, list[_SummaryCandidate]]] = []
        theme_index: dict[str, int] = {}
        for cand in selected:
            theme = cand.heading or page_headings.get(cand.page) or f"Page {cand.page} Overview"
            if theme not in theme_index:
                theme_index[theme] = len(grouped_themes)
                grouped_themes.append((theme, []))
            grouped_themes[theme_index[theme]][1].append(cand)

        lines = [f"## Key Points — {filename}"]
        for theme, items in grouped_themes:
            lines.append("")
            lines.append(f"### {theme}")
            for cand in items:
                lines.append(f"- {_format_display_sentence(cand.sentence, max_len=220)} [Page {cand.page}]")
        lines.extend(["", _DEMO_SUMMARY_NOTE])
        return "\n".join(lines), key_highlights

    # Default: `detailed` style
    overview_cands = _select_across_pages(
        candidates=candidates,
        page_nums=page_nums,
        total_target=min(4, max(2, num_pages)),
        per_page_max=2,
    )
    overview_paragraph = " ".join(
        f"{_format_display_sentence(c.sentence, max_len=220)} [Page {c.page}]"
        for c in overview_cands
    )

    section_target = max(6, min(num_pages * 2 + 2, 18))
    section_cands = _select_across_pages(
        candidates=candidates,
        page_nums=page_nums,
        total_target=section_target,
        per_page_max=3,
    )

    lines = [
        "## Executive Overview",
        overview_paragraph,
        "",
        "## Section-by-Section / Topic Breakdown",
    ]

    by_page_selected: dict[int, list[_SummaryCandidate]] = defaultdict(list)
    for cand in section_cands:
        by_page_selected[cand.page].append(cand)

    for page_num in sorted(by_page_selected.keys()):
        heading = page_headings.get(page_num) or next(
            (c.heading for c in by_page_selected[page_num] if c.heading),
            "",
        )
        subhead = f"### Page {page_num} — {heading}" if heading else f"### Page {page_num}"
        lines.append("")
        lines.append(subhead)
        for cand in by_page_selected[page_num]:
            lines.append(f"- {_format_display_sentence(cand.sentence, max_len=230)} [Page {cand.page}]")

    # Key Numbers, Dates & Rules section (included whenever concrete rules/figures are present)
    fact_candidates = [
        c for c in candidates
        if _FACT_PATTERN.search(c.sentence) or _RULE_PATTERN.search(c.sentence)
    ]
    if fact_candidates:
        fact_selected = _select_across_pages(
            candidates=fact_candidates,
            page_nums=page_nums,
            total_target=min(6, max(3, num_pages)),
            per_page_max=2,
        )
        if fact_selected:
            lines.extend(["", "## Key Numbers, Dates & Rules"])
            for cand in fact_selected:
                lines.append(
                    f"- {_format_display_sentence(cand.sentence, max_len=220)} [Page {cand.page}]"
                )

    lines.extend(["", _DEMO_SUMMARY_NOTE])
    return "\n".join(lines), key_highlights


def summarize_document_with_meta(
    filename: str,
    chunks: list[ChunkRecord],
    mode: str,
    style: str = "detailed",
    api_key: Optional[str] = None,
) -> tuple[str, list[str], str, Optional[str]]:
    """Summarize an entire document and return `(summary_markdown, key_highlights, actual_mode, warning)`.

    Falls back safely to Local Demo Mode extractive summarization if Gemini fails at runtime.
    """
    normalized_style = style if style in ("brief", "detailed", "bullets") else "detailed"
    pages = _reconstruct_document_pages(chunks)
    if not pages:
        raise ValueError(f"Document '{filename}' contains no readable text chunks to summarize.")

    if mode == "gemini":
        try:
            summary_md, highlights = _summarize_with_gemini(
                filename=filename,
                pages=pages,
                style=normalized_style,
                api_key=api_key,
            )
            return summary_md, highlights, "gemini", None
        except Exception as exc:
            warning = (
                f"Gemini summarization failed ({exc}). "
                "Fell back safely to Demo Mode extractive summarizer."
            )
            logger.warning(warning)
            summary_md, highlights = _summarize_demo_extractive(
                filename=filename,
                pages=pages,
                style=normalized_style,
            )
            return summary_md, highlights, "demo", warning

    summary_md, highlights = _summarize_demo_extractive(
        filename=filename,
        pages=pages,
        style=normalized_style,
    )
    return summary_md, highlights, "demo", None


def summarize_document(
    filename: str,
    chunks: list[ChunkRecord],
    mode: str,
    style: str = "detailed",
) -> tuple[str, list[str]]:
    """Generate a grounded, page-cited summary of an entire document from its stored chunks.

    Returns:
        Tuple of `(summary_markdown, key_highlights)`.
    """
    summary_md, highlights, _, _ = summarize_document_with_meta(
        filename=filename,
        chunks=chunks,
        mode=mode,
        style=style,
    )
    return summary_md, highlights
