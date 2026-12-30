# AI Document Assistant

A simple, transparent, and auditable **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI**, **pure Python + NumPy**, and **HTML5 + Tailwind CSS + Vanilla JS**.

Designed to be beginner-friendly, easy to walk through line-by-line in a code review or viva, and immediately runnable out of the box—no external vector databases, no black-box AI frameworks, and no API key required to get started.

---

## 1. Overview & Pain Points Solved (Problem Statement #28)

Students, researchers, and working professionals regularly search across lengthy, scattered PDFs, policies, SOPs, and reports—often struggling with slow manual lookups, unreliable AI hallucinations, and zero audit trail of how an answer was reached.

| Pain Point | How AI Document Assistant Solves It |
| :--- | :--- |
| **Scattered, lengthy documents** | Centralized workspace supporting multi-file upload (`.pdf`, `.docx`, `.txt`) and flexible Search Scope filtering across all or selected files. |
| **Slow manual searching** | Explicit end-to-end RAG pipeline (**Extract -> Chunk -> Embed -> Retrieve -> Answer**) returning relevant passages in milliseconds. |
| **Unreliable / hallucinated AI answers** | Strict grounded prompting, calibrated similarity thresholds, inline `[File Name, Page X]` citations, and an explicit refusal guardrail when evidence is missing. |
| **Lack of transparency ("black box")** | Live 4-step ingestion tracker with per-stage timings, a **Chunk Explorer** to inspect exact chunk splits/overlap, and clickable **Source Passage Cards** with cosine similarity bars. |
| **No auditability or accountability** | Persistent, timestamped **Audit Trail** logging every upload, deletion, and Q&A interaction (including retrieved chunk IDs, scores, and latency), exportable to **JSON** and **CSV**. |

---

## 2. Architecture & RAG Pipeline

```text
  +--------------------+
  |  Upload PDF / DOCX |
  |  or TXT Documents  |
  +---------+----------+
            |
            v
  +--------------------+      extractor.py
  | 1. Extract Text    | ---> Page- and section-aware text extraction
  +---------+----------+
            |
            v
  +--------------------+      chunker.py
  | 2. Overlap Chunk   | ---> Boundary-aware 600-char chunks (120-char overlap)
  +---------+----------+
            |
            v
  +--------------------+      vector_store.py
  | 3. Embed & Persist | ---> Gemini `gemini-embedding-001` OR Local NumPy TF-IDF
  +---------+----------+      Saved locally to data/vector_store/ (JSON + .npz)
            |
            v
  +--------------------+      vector_store.py
  | 4. Cosine Search   | ---> Fast NumPy dot product (`matrix @ query_vec`)
  +---------+----------+
            |
            v
  +--------------------+      llm_service.py
  | 5. Grounded Answer | ---> Guardrail threshold check -> Gemini `gemini-2.5-flash`
  +---------+----------+      (or Local Extractive Synthesizer) with inline citations
            |
            v
  +--------------------+      audit_logger.py
  | 6. Citations &     | ---> Clickable source passages + persistent audit_log.json
  |    Audit Trail     |      exportable as JSON & CSV
  +--------------------+
```

---

## 3. Project File Guide

| File | Responsibility |
| :--- | :--- |
| `main.py` | FastAPI server, REST API endpoints, stage timing orchestration, error handlers, and static UI serving. |
| `config.py` | Loads `.env`, manages local `data/` directories, and defines tunable RAG parameters. |
| `models.py` | Strongly typed Pydantic schemas for documents, chunks, retrieval results, queries, and audit events. |
| `extractor.py` | Page- and section-aware text extraction for `.pdf` (`pypdf`), `.docx` (`python-docx`, including tables), and `.txt`. |
| `chunker.py` | Text normalizer and sentence/paragraph boundary-aware overlapping chunker. |
| `vector_store.py` | Self-contained vector store supporting Gemini batch embeddings, pure-NumPy TF-IDF fallback, cosine search, mode consistency guard, and atomic disk persistence. |
| `llm_service.py` | Grounded RAG prompt builder, low-temperature Gemini answer generator, no-evidence refusal guardrail, and local Demo Mode extractive synthesizer. |
| `audit_logger.py` | Thread-safe persistent JSON audit logger with event filtering, KPI metrics, and JSON/CSV export. |
| `static/index.html` | Responsive split-screen dashboard UI (Ask Questions, Chunk Explorer, Audit Trail) using Tailwind CDN. |
| `static/app.js` | Modular vanilla JavaScript state manager, API client, citation click-to-highlight, and safe DOM renderer. |
| `sample_docs/university_research_policy.txt` | Realistic ~1,000-word university data management & AI governance policy for instant demos. |
| `sample_docs/clinical_lab_sop.txt` | Realistic ~800-word clinical biospecimen cold-chain SOP for multi-document querying. |
| `tests/test_pipeline.py` | Automated pytest unit and FastAPI `TestClient` integration tests (isolated in temp storage). |
| `requirements.txt` | Minimal, fast-installing Python dependencies. |
| `.env.example` | Environment variable template for optional Gemini API configuration and RAG tuning. |

---

## 4. Quick Start Guide

### Prerequisites
- **Python 3.10+**

### 1. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
cd ai-document-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
cd ai-document-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Optional) Configure Live Gemini Mode
The app works **immediately** without any API key in **Local Demo Mode**. To upgrade to Live Gemini Mode:
```powershell
copy .env.example .env
# Open .env and set GEMINI_API_KEY=your_real_key
```

### 3. Start the server (One-Command Launch)
Using the included `npm run` launcher (automatically uses `.venv`, verifies all files, and boots both backend & UI):
```powershell
npm run start        # Standard server on http://127.0.0.1:8000
npm run dev          # Auto-reload mode for development
npm run test         # Run full pytest suite
```

Or launch Uvicorn directly:
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000
```

### 4. Open in your browser
Navigate to **http://127.0.0.1:8000**, click **"Load Sample Documents"** in the left sidebar, and click any starter question chip!

---

## 5. Live Gemini Mode vs. Local Demo Mode

| Feature | Local Demo Mode (Default) | Live Gemini Mode (`.env` Key) |
| :--- | :--- | :--- |
| **Setup Required** | None — works immediately out of the box | Add `GEMINI_API_KEY` to `.env` & restart |
| **Header Badge** | Amber: `Demo Mode: Local TF-IDF` | Green: `Live: Gemini API` |
| **Embeddings** | Pure-Python + NumPy sublinear TF-IDF vectors | Google `gemini-embedding-001` (batched) |
| **Similarity Search** | Vectorized NumPy cosine dot product | Vectorized NumPy cosine dot product |
| **Answer Generation** | Local extractive sentence synthesizer with inline citations | `gemini-2.5-flash` (`temperature=0.1`) with strict grounded prompting |
| **Runtime Resilience** | 100% offline & deterministic | Automatically falls back to Demo Mode if API call fails |
| **Mode Switching** | Auto-reindexes saved chunks cleanly if you add or remove `GEMINI_API_KEY` | Same seamless auto-reindex guard |

---

## 6. Running Tests

Run the full automated unit and API integration suite with:

```powershell
pytest -v
```

What `tests/test_pipeline.py` verifies:
- Page-aware TXT & DOCX (paragraphs + tables) extraction and error handling on empty/invalid files
- Chunk size boundaries, clean word splits, and consecutive overlap preservation
- Vector indexing, cosine similarity ranking, document-scoped filtering, and clean deletion
- Persistent audit event logging, filtering, KPI calculations, and valid JSON/CSV exports
- Live API routes: `/api/health`, `/api/documents/load-samples`, `/api/documents/upload`, `/api/documents/{id}/chunks`, `/api/query` (grounded citations + out-of-scope guardrail refusal), `/api/audit-logs`, and `/api/audit-logs/export`
