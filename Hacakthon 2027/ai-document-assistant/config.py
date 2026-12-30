"""Application configuration, directory paths, and tunable RAG parameters.

All settings can be customized through a local `.env` file without touching code.
If `GEMINI_API_KEY` is omitted or left as a placeholder, the application
automatically starts in Local Demo Mode using pure NumPy TF-IDF search.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the project (where main.py lives)
BASE_DIR: Path = Path(__file__).resolve().parent

# Load environment variables from `.env` if present
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# AI Provider Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_LLM_MODEL: str = os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash").strip()
GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()

# Placeholder keys that should never be treated as real credentials
_PLACEHOLDER_KEYS = {
    "",
    "your_api_key_here",
    "your-api-key-here",
    "your_gemini_api_key_here",
    "paste_your_gemini_api_key_here",
    "replace_me",
    "changeme",
}

# ---------------------------------------------------------------------------
# RAG Pipeline Tunables
# ---------------------------------------------------------------------------
# Chunk size in characters (~100-120 words keeps passages focused and readable)
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
# Overlap in characters so facts split near boundaries stay intact in both chunks
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))
# Default number of passages retrieved for every question
DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "4"))

# Minimum cosine similarity thresholds to consider a passage relevant evidence.
# Dense neural embeddings (Gemini) produce higher baseline cosine similarities
# than sparse TF-IDF vectors, so each mode uses its own calibrated threshold.
MIN_SIMILARITY_GEMINI: float = float(os.getenv("MIN_SIMILARITY_GEMINI", "0.35"))
MIN_SIMILARITY_DEMO: float = float(os.getenv("MIN_SIMILARITY_DEMO", "0.08"))

# Upload guardrails
MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "15"))
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt"}

# ---------------------------------------------------------------------------
# Local Persistence Paths (Zero External Database Required)
# ---------------------------------------------------------------------------
DATA_DIR: Path = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
UPLOAD_DIR: Path = DATA_DIR / "uploads"
VECTOR_DIR: Path = DATA_DIR / "vector_store"
AUDIT_LOG_PATH: Path = DATA_DIR / "audit_log.json"
SAMPLE_DOCS_DIR: Path = BASE_DIR / "sample_docs"
STATIC_DIR: Path = BASE_DIR / "static"


def ensure_directories(
    data_dir: Path | None = None,
    upload_dir: Path | None = None,
    vector_dir: Path | None = None,
) -> None:
    """Create local data directories on startup if they do not yet exist."""
    target_data = data_dir or DATA_DIR
    target_upload = upload_dir or (target_data / "uploads")
    target_vector = vector_dir or (target_data / "vector_store")

    target_data.mkdir(parents=True, exist_ok=True)
    target_upload.mkdir(parents=True, exist_ok=True)
    target_vector.mkdir(parents=True, exist_ok=True)


def is_gemini_enabled(api_key: str | None = None) -> bool:
    """Return True only when a non-empty, non-placeholder Gemini API key is configured."""
    key = (GEMINI_API_KEY if api_key is None else api_key).strip()
    lowered = key.lower()
    if lowered in _PLACEHOLDER_KEYS:
        return False
    if lowered.startswith("your_") or lowered.startswith("your-"):
        return False
    return True


def get_min_similarity(mode: str) -> float:
    """Return the calibrated relevance threshold for the active retrieval mode."""
    return MIN_SIMILARITY_GEMINI if mode == "gemini" else MIN_SIMILARITY_DEMO


# Ensure default runtime directories exist when imported
ensure_directories()
