"""Command-line entrypoints for GUI launch, offline video evaluation, and SQLite reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from dms.config import DMSConfig
from dms.storage import TelemetryRepository


def print_analytics_report(config: DMSConfig, limit: int = 10) -> None:
    """Print an executive SQLite summary of recent driving sessions."""
    repo = TelemetryRepository(config.db_path)
    try:
        sessions = repo.get_recent_sessions(limit=limit)
        if not sessions:
            print(f"No sessions recorded yet in {config.db_path}.")
            return

        print("\n=== Real-Time Driver Monitoring System — Session Safety Analytics ===")
        print(
            f"{'ID':<4} {'Started (UTC)':<22} {'Dur(s)':<8} {'Avg%':<6} {'Min%':<6} "
            f"{'Microsleep':<11} {'Distract':<9} {'Nods':<6} {'Yawns':<6}"
        )
        print("-" * 88)
        for s in sessions:
            print(
                f"{s.session_id:<4} {s.started_at:<22} {s.duration_sec:<8.1f} "
                f"{s.avg_alertness:<6.1f} {s.min_alertness:<6.1f} "
                f"{s.microsleep_count:<11} {s.distraction_count:<9} "
                f"{s.head_nod_count:<6} {s.total_yawns:<6}"
            )
        print()
    finally:
        repo.close()


def run_video_evaluation(config: DMSConfig, video_path: Path, export_csv: bool = False) -> None:
    """Run headless evaluation on a recorded driving video for repeatable testing."""
    import cv2

    from dms.fatigue_engine import FatigueEngine
    from dms.vision import FaceVisionPipeline

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    vision = FaceVisionPipeline(config.model_path)
    engine = FatigueEngine(config)
    repo = TelemetryRepository(config.db_path)
    session_id = repo.start_session()

    frame_idx = 0
    alertness_sum = 0.0
    alertness_samples = 0
    min_alertness = 100.0
    last_snap = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = frame_idx / fps
            obs = vision.process_frame(frame, timestamp=ts)
            snap = engine.update(obs)
            last_snap = snap

            if snap.calibration_progress >= 1.0:
                alertness_sum += snap.alertness_score
                alertness_samples += 1
                min_alertness = min(min_alertness, snap.alertness_score)

            for ev in snap.emitted_events:
                repo.log_event(session_id, ev)
                print(f"[{ts:6.2f}s] {ev.severity:<8} | {ev.event_type.value}: {ev.message}")

            frame_idx += 1

        duration = frame_idx / fps
        avg_alert = alertness_sum / alertness_samples if alertness_samples else 100.0
        repo.finish_session(
            session_id=session_id,
            duration_sec=duration,
            avg_alertness=avg_alert,
            min_alertness=min_alertness,
            total_blinks=last_snap.blink_count if last_snap else 0,
            total_yawns=last_snap.yawn_count if last_snap else 0,
        )
        print(
            f"\nEvaluation complete (Session #{session_id}): {frame_idx} frames ({duration:.1f}s) | "
            f"Avg Alertness: {avg_alert:.1f}% | Min Alertness: {min_alertness:.1f}%"
        )
        if export_csv:
            out = repo.export_session_csv(session_id, config.export_dir)
            print(f"Events exported to: {out}")
    finally:
        cap.release()
        vision.close()
        repo.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Real-Time Driver Monitoring System"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to optional JSON configuration override file.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print SQLite session analytics report and exit.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Run headless evaluation on a recorded video file instead of live webcam GUI.",
    )
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="Export events CSV after running --video evaluation.",
    )

    args = parser.parse_args(argv)
    config = DMSConfig.load(args.config)

    if args.report:
        print_analytics_report(config)
        return

    if args.video is not None:
        run_video_evaluation(config, args.video, export_csv=args.export_csv)
        return

    from dms.ui import DMSApp

    app = DMSApp(config)
    app.mainloop()
