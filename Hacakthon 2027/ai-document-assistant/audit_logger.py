"""Persistent, thread-safe audit logger with filtering, analytics, and JSON/CSV export.

Every document upload, deletion, sample load, and Q&A interaction is recorded with
timestamps, retrieved chunk IDs, similarity scores, and latency so teams can audit
exactly how an AI answer was produced.
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from config import AUDIT_LOG_PATH
from models import AuditEvent


def _utc_now_iso() -> str:
    """Return current UTC timestamp formatted as clean ISO-8601."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AuditLogger:
    """Append-only JSON audit trail stored on disk with atomic writes."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path: Path = Path(log_path) if log_path is not None else AUDIT_LOG_PATH
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._events: list[AuditEvent] = self._load_events()

    def _load_events(self) -> list[AuditEvent]:
        """Load existing audit events from disk, starting cleanly if none exist."""
        if not self.log_path.exists():
            return []
        try:
            raw = self.log_path.read_text(encoding="utf-8").strip()
            if not raw:
                return []
            data = json.loads(raw)
            if not isinstance(data, list):
                return []
            return [AuditEvent.model_validate(item) for item in data]
        except Exception:
            # Never crash startup if a log file was corrupted; start fresh in memory
            return []

    def _persist_events(self) -> None:
        """Atomically write the full audit event list to disk."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.log_path.with_suffix(".json.tmp")
        payload = [event.model_dump() for event in self._events]
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, self.log_path)

    def log_event(
        self,
        event_type: Literal["UPLOAD", "DELETE", "QUERY", "SAMPLE_LOAD", "SUMMARY"],
        status: Literal["SUCCESS", "ERROR"],
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Record a new audit event and immediately persist it to disk."""
        event = AuditEvent(
            event_id=f"evt_{uuid.uuid4().hex[:10]}",
            timestamp=_utc_now_iso(),
            event_type=event_type,
            status=status,
            summary=summary,
            details=details or {},
        )
        with self._lock:
            self._events.append(event)
            self._persist_events()
        return event

    def get_events(
        self,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        """Return audit events ordered newest-first, optionally filtered by event_type."""
        with self._lock:
            # Reload-safe copy in newest-first chronological order
            events = list(reversed(self._events))
            if event_type:
                allowed_types = {
                    part.strip().upper()
                    for part in event_type.split(",")
                    if part.strip()
                }
                if allowed_types:
                    events = [e for e in events if e.event_type in allowed_types]
            return events[: max(1, limit)]

    def export_json(self) -> str:
        """Serialize all audit events (newest-first) as formatted JSON."""
        with self._lock:
            payload = [event.model_dump() for event in reversed(self._events)]
            return json.dumps(payload, indent=2, ensure_ascii=False)

    def export_csv(self) -> str:
        """Serialize all audit events (newest-first) as RFC-4180 CSV."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["event_id", "timestamp", "event_type", "status", "summary", "details_json"])

        with self._lock:
            for event in reversed(self._events):
                writer.writerow([
                    event.event_id,
                    event.timestamp,
                    event.event_type,
                    event.status,
                    event.summary,
                    json.dumps(event.details, ensure_ascii=False),
                ])

        return output.getvalue()

    def get_stats(self) -> dict[str, Any]:
        """Compute high-level audit KPIs for the dashboard and health endpoint."""
        with self._lock:
            uploads = sum(
                1 for e in self._events
                if e.event_type in ("UPLOAD", "SAMPLE_LOAD") and e.status == "SUCCESS"
            )
            query_events = [
                e for e in self._events
                if e.event_type == "QUERY" and e.status == "SUCCESS"
            ]
            total_queries = len(query_events)
            grounded_queries = sum(
                1 for e in query_events if bool(e.details.get("grounded", False))
            )
            latencies = [
                int(e.details["latency_ms"])
                for e in query_events
                if isinstance(e.details.get("latency_ms"), (int, float))
            ]

            total_summaries = sum(
                1 for e in self._events
                if e.event_type == "SUMMARY" and e.status == "SUCCESS"
            )
            grounded_rate = round((grounded_queries / total_queries) * 100.0, 1) if total_queries else 0.0
            avg_latency_ms = round(sum(latencies) / len(latencies)) if latencies else 0

            return {
                "total_events": len(self._events),
                "total_uploads": uploads,
                "total_queries": total_queries,
                "total_summaries": total_summaries,
                "grounded_queries": grounded_queries,
                "grounded_rate_pct": grounded_rate,
                "avg_latency_ms": avg_latency_ms,
            }
