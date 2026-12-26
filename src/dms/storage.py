"""SQLite telemetry persistence, session analytics, and CSV export."""

from __future__ import annotations

import csv
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from dms.models import AlertEvent, EventType, SessionSummary


class TelemetryRepository:
    """Thread-safe SQLite repository for driving sessions and safety incidents."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    duration_sec REAL DEFAULT 0.0,
                    avg_alertness REAL DEFAULT 100.0,
                    min_alertness REAL DEFAULT 100.0,
                    total_blinks INTEGER DEFAULT 0,
                    total_yawns INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    occurred_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    duration_sec REAL DEFAULT 0.0,
                    alertness_score REAL DEFAULT 100.0,
                    ear REAL,
                    mar REAL,
                    head_pitch REAL DEFAULT 0.0,
                    head_yaw REAL DEFAULT 0.0,
                    message TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE INDEX IF NOT EXISTS idx_events_session_id ON events(session_id);
                CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
                """
            )
            self._conn.commit()

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    def start_session(self) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sessions (started_at) VALUES (?)",
                (self._utc_now_iso(),),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def log_event(self, session_id: int, event: AlertEvent) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO events (
                    session_id, occurred_at, event_type, severity, duration_sec,
                    alertness_score, ear, mar, head_pitch, head_yaw, message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    self._utc_now_iso(),
                    event.event_type.value,
                    event.severity,
                    event.duration_sec,
                    event.alertness_score,
                    event.ear,
                    event.mar,
                    event.head_pitch,
                    event.head_yaw,
                    event.message,
                ),
            )
            self._conn.commit()

    def finish_session(
        self,
        session_id: int,
        duration_sec: float,
        avg_alertness: float,
        min_alertness: float,
        total_blinks: int,
        total_yawns: int,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, duration_sec = ?, avg_alertness = ?,
                    min_alertness = ?, total_blinks = ?, total_yawns = ?
                WHERE id = ?
                """,
                (
                    self._utc_now_iso(),
                    round(duration_sec, 1),
                    round(avg_alertness, 1),
                    round(min_alertness, 1),
                    int(total_blinks),
                    int(total_yawns),
                    session_id,
                ),
            )
            self._conn.commit()

    def get_session_summary(self, session_id: int) -> SessionSummary | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None

            counts = self._event_counts_for_session(session_id)
            return SessionSummary(
                session_id=row["id"],
                started_at=row["started_at"],
                ended_at=row["ended_at"],
                duration_sec=row["duration_sec"],
                avg_alertness=row["avg_alertness"],
                min_alertness=row["min_alertness"],
                total_blinks=row["total_blinks"],
                total_yawns=row["total_yawns"],
                microsleep_count=counts.get(EventType.MICROSLEEP.value, 0),
                distraction_count=(
                    counts.get(EventType.DISTRACTION.value, 0)
                    + counts.get(EventType.FACE_LOST.value, 0)
                    + counts.get(EventType.HEAD_UP.value, 0)
                ),
                head_nod_count=counts.get(EventType.HEAD_NOD.value, 0),
                fatigue_warning_count=counts.get(EventType.FATIGUE_ADVISORY.value, 0),
            )

    def get_recent_sessions(self, limit: int = 15) -> list[SessionSummary]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM sessions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        summaries: list[SessionSummary] = []
        for r in rows:
            summary = self.get_session_summary(r["id"])
            if summary is not None:
                summaries.append(summary)
        return summaries

    def get_session_events(self, session_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def export_session_csv(self, session_id: int, output_dir: Path) -> Path:
        """Export all events for a session into a timestamped CSV file."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"session_{session_id}_events.csv"
        events = self.get_session_events(session_id)

        headers = [
            "id",
            "session_id",
            "occurred_at",
            "event_type",
            "severity",
            "duration_sec",
            "alertness_score",
            "ear",
            "mar",
            "head_pitch",
            "head_yaw",
            "message",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=headers)
            writer.writeheader()
            writer.writerows(events)
        return out_path

    def _event_counts_for_session(self, session_id: int) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT event_type, COUNT(*) AS cnt FROM events WHERE session_id = ? GROUP BY event_type",
            (session_id,),
        ).fetchall()
        return {row["event_type"]: int(row["cnt"]) for row in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
