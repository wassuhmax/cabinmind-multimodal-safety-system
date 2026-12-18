"""Small, privacy-conscious session memory for the CabinMind demo.

Only derived state/risk summaries are stored. Uploaded images and raw prompts are
never written to this database. The bundled alert records are explicitly demo data.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
from contextlib import closing

from .config import settings


class SessionMemory:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (settings.project_root / "outputs" / "session_memory.sqlite3")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS session_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    driver_state TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    summary TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_session_events_session ON session_events(session_id, id DESC)"
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def recent(self, session_id: str, limit: int = 8) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT created_at, driver_state, risk_level, risk_score, summary "
                "FROM session_events WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, max(1, min(limit, 20))),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def append(
        self,
        session_id: str,
        *,
        driver_state: str,
        risk_level: str,
        risk_score: float,
        summary: str,
    ) -> None:
        safe_session_id = session_id[:80]
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    "INSERT INTO session_events(session_id, created_at, driver_state, risk_level, risk_score, summary) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        safe_session_id,
                        datetime.now(timezone.utc).isoformat(),
                        driver_state,
                        risk_level,
                        max(0.0, min(1.0, float(risk_score))),
                        summary[:400],
                    ),
                )
                connection.execute(
                    "DELETE FROM session_events WHERE session_id=? AND id NOT IN "
                    "(SELECT id FROM session_events WHERE session_id=? ORDER BY id DESC LIMIT 30)",
                    (safe_session_id, safe_session_id),
                )

    def trend(self, session_id: str, limit: int = 8) -> dict[str, Any]:
        events = self.recent(session_id, limit)
        if not events:
            return {"session_id": session_id, "events": [], "trend": "no_prior_observations"}
        scores = [float(event["risk_score"]) for event in events]
        delta = scores[-1] - scores[0]
        if len(scores) == 1 or abs(delta) < 0.08:
            direction = "stable"
        else:
            direction = "increasing" if delta > 0 else "decreasing"
        return {
            "session_id": session_id,
            "events": events,
            "trend": direction,
            "risk_score_delta": round(delta, 3),
        }


class DemoAlertHistory:
    """Read-only synthetic alert history used for reproducible demonstrations."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (settings.project_root / "data" / "driver_alert_history.json")
        self.records = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def query(self, session_id: str, limit: int = 10) -> dict[str, Any]:
        records = [row for row in self.records if row.get("session_id") == session_id]
        records = records[-max(1, min(limit, 20)):]
        return {
            "session_id": session_id,
            "records": records,
            "count": len(records),
            "data_note": "synthetic demonstration records; not real vehicle telemetry",
        }
