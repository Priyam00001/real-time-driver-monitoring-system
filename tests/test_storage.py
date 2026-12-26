"""Unit tests for SQLite session persistence and CSV export."""

from pathlib import Path

from dms.models import AlertEvent, EventType
from dms.storage import TelemetryRepository


def test_session_lifecycle_and_csv_export(tmp_path: Path):
    db_file = tmp_path / "test_dms.db"
    export_dir = tmp_path / "exports"
    repo = TelemetryRepository(db_file)

    try:
        sid = repo.start_session()
        repo.log_event(
            sid,
            AlertEvent(
                timestamp=10.5,
                event_type=EventType.MICROSLEEP,
                severity="CRITICAL",
                duration_sec=1.45,
                alertness_score=38.0,
                ear=0.14,
                mar=0.18,
                head_pitch=4.2,
                head_yaw=-1.1,
                message="Microsleep detected",
            ),
        )
        repo.log_event(
            sid,
            AlertEvent(
                timestamp=25.0,
                event_type=EventType.YAWN,
                severity="WARNING",
                duration_sec=1.3,
                alertness_score=72.0,
                ear=0.27,
                mar=0.74,
                head_pitch=1.0,
                head_yaw=0.5,
                message="Yawn detected (#1)",
            ),
        )
        repo.finish_session(
            session_id=sid,
            duration_sec=120.5,
            avg_alertness=82.4,
            min_alertness=38.0,
            total_blinks=19,
            total_yawns=1,
        )

        summary = repo.get_session_summary(sid)
        assert summary is not None
        assert summary.microsleep_count == 1
        assert summary.total_yawns == 1
        assert summary.avg_alertness == 82.4
        assert summary.min_alertness == 38.0

        csv_path = repo.export_session_csv(sid, export_dir)
        assert csv_path.exists()
        content = csv_path.read_text(encoding="utf-8")
        assert "MICROSLEEP" in content
        assert "YAWN" in content
    finally:
        repo.close()
