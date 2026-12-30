"""Transparent local vector store with Gemini embeddings, pure-NumPy TF-IDF fallback,
vectorized cosine similarity search, and self-contained disk persistence.

Why write this explicitly instead of using a black-box vector database?
Every step—text tokenization, TF-IDF weighting, L2 normalization, batch Gemini
embedding, and cosine similarity (`matrix @ query_vector`)—is readable in ~300
lines of plain Python + NumPy with zero external server dependencies.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

import config
from models import ChunkRecord, DocumentRecord, RetrievedChunk

logger = logging.getLogger(__name__)

# Batch size for Gemini embedding API requests (handles 100+ page documents safely)
GEMINI_EMBED_BATCH_SIZE: int = 50

# Compact English stopword list removed during local TF-IDF tokenization
STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "across", "after", "again", "against", "all", "also",
    "am", "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did", "do",
    "does", "doing", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "may", "me", "might", "more", "most", "must", "my", "myself", "nor",
    "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "same", "shall", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_token(token: str) -> str:
    """Apply lightweight, transparent suffix normalization for better TF-IDF matching.

    Examples: `policies -> policy`, `samples -> sample`, `approves -> approve`,
    `datasets -> dataset`. Leaves short tokens and numeric codes untouched.
    """
    if len(token) <= 4 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5:
        return token[:-2]
    if token.endswith("es") and len(token) > 5 and not token.endswith(("ees", "ies")):
        # Handles words like "approves" -> "approve", "policies" already handled above
        if token[-3] in ("s", "x", "z", "h"):
            return token[:-2]
        return token[:-1]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize_text(text: str) -> list[str]:
    """Convert text into normalized, stopword-filtered alphanumeric tokens."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS:
            continue
        norm = _normalize_token(tok)
        if norm and norm not in STOPWORDS:
            tokens.append(norm)
    return tokens


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Scale each row vector to unit L2 length so dot product == cosine similarity."""
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Avoid division by zero for empty/zero vectors
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32)


class SimpleTfidfVectorizer:
    """Pure Python + NumPy TF-IDF vectorizer (zero ML framework dependencies).

    Math used:
      - Sublinear TF: `1 + log(tf)` so repeated words have diminishing weight
      - Smooth IDF:   `log((1 + N) / (1 + df)) + 1` so rare domain terms rank higher
      - L2 Normalization: unit vectors so cosine similarity is `matrix @ query_vec`
    """

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros((0,), dtype=np.float32)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Build vocabulary + IDF weights from all chunks and return L2-normalized matrix."""
        num_docs = len(texts)
        if num_docs == 0:
            self.vocab = {}
            self.idf = np.zeros((0,), dtype=np.float32)
            return np.zeros((0, 0), dtype=np.float32)

        tokenized_docs = [tokenize_text(t) for t in texts]
        doc_freq: Counter[str] = Counter()
        for tokens in tokenized_docs:
            doc_freq.update(set(tokens))

        # Deterministic sorted vocabulary for reproducible matrices
        sorted_terms = sorted(doc_freq.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        vocab_size = len(sorted_terms)

        if vocab_size == 0:
            self.idf = np.zeros((0,), dtype=np.float32)
            return np.zeros((num_docs, 0), dtype=np.float32)

        # Smooth IDF: log((1 + N) / (1 + df)) + 1
        idf_values = np.array(
            [math.log((1.0 + num_docs) / (1.0 + doc_freq[term])) + 1.0 for term in sorted_terms],
            dtype=np.float32,
        )
        self.idf = idf_values

        matrix = np.zeros((num_docs, vocab_size), dtype=np.float32)
        for row_idx, tokens in enumerate(tokenized_docs):
            counts = Counter(tokens)
            for term, tf in counts.items():
                col_idx = self.vocab[term]
                # Sublinear TF weighting
                matrix[row_idx, col_idx] = (1.0 + math.log(tf)) * idf_values[col_idx]

        return l2_normalize_rows(matrix)

    def transform_query(self, query: str) -> np.ndarray:
        """Encode a query string into a unit-length TF-IDF vector in the same space."""
        vocab_size = len(self.vocab)
        if vocab_size == 0:
            return np.zeros((0,), dtype=np.float32)

        vec = np.zeros((vocab_size,), dtype=np.float32)
        counts = Counter(tokenize_text(query))
        for term, tf in counts.items():
            col_idx = self.vocab.get(term)
            if col_idx is not None:
                vec[col_idx] = (1.0 + math.log(tf)) * self.idf[col_idx]

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return vec.astype(np.float32)


class LocalVectorStore:
    """Self-contained vector store backed by JSON + NumPy `.npz` files on disk."""

    def __init__(
        self,
        vector_dir: Path | None = None,
        upload_dir: Path | None = None,
        api_key: str | None = None,
    ) -> None:
        self.vector_dir: Path = Path(vector_dir) if vector_dir is not None else config.VECTOR_DIR
        self.upload_dir: Path = Path(upload_dir) if upload_dir is not None else config.UPLOAD_DIR
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

        self._api_key: str = config.GEMINI_API_KEY if api_key is None else api_key.strip()
        self._desired_mode: str = "gemini" if config.is_gemini_enabled(self._api_key) else "demo"
        self.active_mode: str = self._desired_mode

        self.documents_path: Path = self.vector_dir / "documents.json"
        self.chunks_path: Path = self.vector_dir / "chunks.json"
        self.embeddings_path: Path = self.vector_dir / "embeddings.npz"

        self._lock = threading.RLock()
        self._tfidf = SimpleTfidfVectorizer()
        self._genai_client = None

        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: list[ChunkRecord] = []
        self.embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.last_warning: Optional[str] = None

        self._load_from_disk()

    # ------------------------------------------------------------------
    # Properties & Read Helpers
    # ------------------------------------------------------------------
    @property
    def total_documents(self) -> int:
        with self._lock:
            return len(self.documents)

    @property
    def total_chunks(self) -> int:
        with self._lock:
            return len(self.chunks)

    def list_documents(self) -> list[DocumentRecord]:
        """Return all indexed documents sorted newest-first."""
        with self._lock:
            return sorted(
                self.documents.values(),
                key=lambda doc: doc.uploaded_at,
                reverse=True,
            )

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        with self._lock:
            return self.documents.get(doc_id)

    def get_document_by_filename(self, filename: str) -> Optional[DocumentRecord]:
        with self._lock:
            for doc in self.documents.values():
                if doc.filename.lower() == filename.lower():
                    return doc
            return None

    def get_chunks(self, doc_id: str, search: Optional[str] = None) -> list[ChunkRecord]:
        """Return ordered chunks for a document, optionally filtered by keyword."""
        with self._lock:
            doc_chunks = [c for c in self.chunks if c.doc_id == doc_id]
            if search and search.strip():
                needle = search.strip().lower()
                doc_chunks = [
                    c for c in doc_chunks
                    if needle in c.text.lower() or needle in c.chunk_id.lower()
                ]
            return doc_chunks

    # ------------------------------------------------------------------
    # Gemini Embedding Client
    # ------------------------------------------------------------------
    def _get_genai_client(self):
        """Lazily create a Google GenAI SDK client when Gemini mode is enabled."""
        if self._genai_client is None:
            from google import genai  # Lazy import keeps Demo Mode fast and clean

            self._genai_client = genai.Client(api_key=self._api_key)
        return self._genai_client

    def _embed_texts_gemini(self, texts: list[str]) -> np.ndarray:
        """Embed a list of passages using Gemini in safe batches of 50."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        client = self._get_genai_client()
        vectors: list[list[float]] = []

        for start in range(0, len(texts), GEMINI_EMBED_BATCH_SIZE):
            batch = texts[start : start + GEMINI_EMBED_BATCH_SIZE]
            response = client.models.embed_content(
                model=config.GEMINI_EMBEDDING_MODEL,
                contents=batch,
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embedding response contained no vectors.")
            for embedding in response.embeddings:
                vectors.append(list(embedding.values))

        matrix = np.asarray(vectors, dtype=np.float32)
        return l2_normalize_rows(matrix)

    # ------------------------------------------------------------------
    # Disk Persistence & Mode Consistency Guard
    # ------------------------------------------------------------------
    def _atomic_write_json(self, path: Path, payload: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)

    def _persist_to_disk(self) -> None:
        """Save documents.json, chunks.json, and embeddings.npz atomically."""
        self.vector_dir.mkdir(parents=True, exist_ok=True)

        docs_payload = {doc_id: doc.model_dump() for doc_id, doc in self.documents.items()}
        chunks_payload = [chunk.model_dump() for chunk in self.chunks]

        self._atomic_write_json(self.documents_path, docs_payload)
        self._atomic_write_json(self.chunks_path, chunks_payload)

        # Save NumPy matrix + active mode metadata together in embeddings.npz
        tmp_npz = self.vector_dir / "embeddings_tmp.npz"
        np.savez(
            tmp_npz,
            embeddings=self.embeddings.astype(np.float32),
            mode=np.array(self.active_mode),
        )
        os.replace(tmp_npz, self.embeddings_path)

    def _load_from_disk(self) -> None:
        """Restore persisted documents, chunks, and embeddings with mode consistency checks."""
        with self._lock:
            if self.documents_path.exists():
                try:
                    raw_docs = json.loads(self.documents_path.read_text(encoding="utf-8"))
                    self.documents = {
                        k: DocumentRecord.model_validate(v) for k, v in raw_docs.items()
                    }
                except Exception as exc:
                    logger.warning("Could not load documents.json (%s); starting empty.", exc)
                    self.documents = {}

            if self.chunks_path.exists():
                try:
                    raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
                    self.chunks = [ChunkRecord.model_validate(item) for item in raw_chunks]
                except Exception as exc:
                    logger.warning("Could not load chunks.json (%s); starting empty.", exc)
                    self.chunks = []

            saved_mode: Optional[str] = None
            if self.embeddings_path.exists():
                try:
                    with np.load(self.embeddings_path, allow_pickle=False) as archive:
                        self.embeddings = archive["embeddings"].astype(np.float32)
                        saved_mode = str(archive["mode"].item()) if "mode" in archive else None
                except Exception as exc:
                    logger.warning("Could not load embeddings.npz (%s); will rebuild.", exc)
                    self.embeddings = np.zeros((0, 0), dtype=np.float32)

            if not self.chunks:
                self.embeddings = np.zeros((0, 0), dtype=np.float32)
                self.active_mode = self._desired_mode
                return

            # Mode Consistency Guard:
            # If the user switched between Demo Mode and Gemini Mode (changing vector dimensions),
            # or if saved embeddings do not match the number of chunks, re-index cleanly.
            rows_match = self.embeddings.ndim == 2 and self.embeddings.shape[0] == len(self.chunks)
            mode_matches = saved_mode == self._desired_mode

            if not rows_match or not mode_matches:
                logger.info(
                    "Re-indexing %d chunks to match active mode '%s' (was '%s').",
                    len(self.chunks),
                    self._desired_mode,
                    saved_mode,
                )
                self._reindex_all(target_mode=self._desired_mode)
            else:
                self.active_mode = saved_mode or self._desired_mode
                if self.active_mode == "demo":
                    # Re-fit in-memory TF-IDF vocabulary & IDF weights (takes milliseconds)
                    self.embeddings = self._tfidf.fit_transform([c.text for c in self.chunks])

    def _reindex_all(self, target_mode: str) -> Optional[str]:
        """Rebuild the full embedding matrix in `target_mode`, falling back safely to Demo Mode."""
        warning: Optional[str] = None
        texts = [c.text for c in self.chunks]

        if not texts:
            self.embeddings = np.zeros((0, 0), dtype=np.float32)
            self.active_mode = target_mode
            self._persist_to_disk()
            return None

        if target_mode == "gemini":
            try:
                self.embeddings = self._embed_texts_gemini(texts)
                self.active_mode = "gemini"
            except Exception as exc:
                warning = (
                    f"Gemini embedding request failed ({exc}). "
                    "Switched safely to Local Demo Mode (TF-IDF)."
                )
                logger.warning(warning)
                self.last_warning = warning
                self.embeddings = self._tfidf.fit_transform(texts)
                self.active_mode = "demo"
        else:
            self.embeddings = self._tfidf.fit_transform(texts)
            self.active_mode = "demo"

        # Keep DocumentRecord.embedding_mode synchronized with the active vector matrix
        for doc_id, doc in list(self.documents.items()):
            if doc.embedding_mode != self.active_mode:
                self.documents[doc_id] = doc.model_copy(update={"embedding_mode": self.active_mode})

        self._persist_to_disk()
        return warning

    # ------------------------------------------------------------------
    # Write Operations: Add & Delete Documents
    # ------------------------------------------------------------------
    def add_document(
        self,
        doc_record: DocumentRecord,
        new_chunks: list[ChunkRecord],
    ) -> tuple[DocumentRecord, Optional[str]]:
        """Embed and persist a new document and its chunks."""
        warning: Optional[str] = None

        with self._lock:
            self.chunks.extend(new_chunks)
            self.documents[doc_record.doc_id] = doc_record

            if self.active_mode == "gemini":
                try:
                    # Guard against dimension drift before stacking
                    existing_count = len(self.chunks) - len(new_chunks)
                    new_matrix = self._embed_texts_gemini([c.text for c in new_chunks])

                    if existing_count == 0:
                        self.embeddings = new_matrix
                    elif (
                        self.embeddings.ndim == 2
                        and self.embeddings.shape[0] == existing_count
                        and self.embeddings.shape[1] == new_matrix.shape[1]
                    ):
                        self.embeddings = np.vstack([self.embeddings, new_matrix]).astype(np.float32)
                    else:
                        # Dimensions diverged (e.g., model changed in .env) -> full clean re-index
                        self.embeddings = self._embed_texts_gemini([c.text for c in self.chunks])
                except Exception as exc:
                    warning = (
                        f"Gemini embedding failed during upload ({exc}). "
                        "Automatically fell back to Local Demo Mode (TF-IDF)."
                    )
                    logger.warning(warning)
                    self.last_warning = warning
                    self.active_mode = "demo"
                    self.embeddings = self._tfidf.fit_transform([c.text for c in self.chunks])
                    # Update all stored documents to reflect Demo Mode vectors
                    for existing_id, existing_doc in list(self.documents.items()):
                        self.documents[existing_id] = existing_doc.model_copy(
                            update={"embedding_mode": "demo"}
                        )
            else:
                # Demo Mode: rebuild TF-IDF across all chunks so IDF weights stay exact
                self.embeddings = self._tfidf.fit_transform([c.text for c in self.chunks])

            updated_doc = self.documents[doc_record.doc_id].model_copy(
                update={"embedding_mode": self.active_mode}
            )
            self.documents[doc_record.doc_id] = updated_doc
            self._persist_to_disk()
            return updated_doc, warning

    def delete_document(self, doc_id: str) -> Optional[DocumentRecord]:
        """Delete a document, its chunks, its embeddings, and its raw uploaded file."""
        with self._lock:
            removed_doc = self.documents.pop(doc_id, None)
            if removed_doc is None:
                return None

            keep_mask = [c.doc_id != doc_id for c in self.chunks]
            self.chunks = [c for c, keep in zip(self.chunks, keep_mask) if keep]

            if not self.chunks:
                self.embeddings = np.zeros((0, 0), dtype=np.float32)
                self._tfidf = SimpleTfidfVectorizer()
            elif self.active_mode == "demo":
                # Recompute TF-IDF so IDF scores reflect the updated corpus
                self.embeddings = self._tfidf.fit_transform([c.text for c in self.chunks])
            else:
                # In Gemini mode, simply filter out deleted rows from the float32 matrix
                if self.embeddings.ndim == 2 and self.embeddings.shape[0] == len(keep_mask):
                    self.embeddings = self.embeddings[np.array(keep_mask, dtype=bool)]
                else:
                    self._reindex_all(target_mode=self.active_mode)

            self._persist_to_disk()

        # Remove raw uploaded file(s) from data/uploads/ if present
        if self.upload_dir.exists():
            for file_path in self.upload_dir.glob(f"{doc_id}_*"):
                try:
                    file_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not delete raw upload file %s", file_path)

        return removed_doc

    # ------------------------------------------------------------------
    # Vector Similarity Retrieval (Cosine Similarity via NumPy Dot Product)
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        doc_ids: Optional[list[str]] = None,
        min_score: Optional[float] = None,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Find the top-k most similar chunks using cosine similarity.

        Because every stored embedding and query vector is L2-normalized to unit
        length, cosine similarity simplifies to a fast matrix-vector dot product:
            `scores = candidate_matrix @ query_vector`

        Returns:
            Tuple of `(retrieved_chunks, meets_relevance_threshold)`.
        """
        with self._lock:
            self.last_warning = None
            if not self.chunks or self.embeddings.size == 0:
                return [], False

            # Filter candidate chunk indices by selected document IDs (if specified)
            if doc_ids:
                allowed_ids = set(doc_ids)
                candidate_indices = [
                    idx for idx, chunk in enumerate(self.chunks) if chunk.doc_id in allowed_ids
                ]
            else:
                candidate_indices = list(range(len(self.chunks)))

            if not candidate_indices:
                return [], False

            # Embed the query in the exact same vector space as the indexed chunks
            if self.active_mode == "gemini":
                try:
                    query_vec = self._embed_texts_gemini([query])[0]
                except Exception as exc:
                    warning = (
                        f"Gemini query embedding failed ({exc}). "
                        "Re-indexed locally and switched safely to Demo Mode (TF-IDF)."
                    )
                    logger.warning(warning)
                    self._reindex_all(target_mode="demo")
                    self.last_warning = warning
                    query_vec = self._tfidf.transform_query(query)
            else:
                if not self._tfidf.vocab:
                    self.embeddings = self._tfidf.fit_transform([c.text for c in self.chunks])
                query_vec = self._tfidf.transform_query(query)

            if query_vec.size == 0 or float(np.linalg.norm(query_vec)) <= 1e-12:
                return [], False

            # Vectorized cosine similarity across candidate chunks
            candidate_matrix = self.embeddings[candidate_indices]
            raw_scores = candidate_matrix @ query_vec

            # Sort candidate positions descending by similarity score
            ranked_order = np.argsort(raw_scores)[::-1]

            threshold = (
                min_score if min_score is not None else config.get_min_similarity(self.active_mode)
            )

            retrieved: list[RetrievedChunk] = []
            for pos in ranked_order[: max(1, top_k)]:
                score_val = float(raw_scores[pos])
                # Skip exact zero matches (e.g. completely unrelated TF-IDF queries)
                if score_val <= 1e-6:
                    continue
                clipped = round(max(0.0, min(1.0, score_val)), 4)
                chunk = self.chunks[candidate_indices[int(pos)]]
                retrieved.append(
                    RetrievedChunk(
                        **chunk.model_dump(),
                        score=clipped,
                    )
                )

            meets_threshold = bool(retrieved and retrieved[0].score >= threshold)
            return retrieved, meets_threshold
