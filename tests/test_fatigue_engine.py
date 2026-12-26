"""Unit tests for calibration, FPS-independent timing, yawn filtering, and PERCLOS."""

from dms.config import DMSConfig
from dms.fatigue_engine import FatigueEngine
from dms.models import DriverState, EventType, HeadPose, VisionObservation


def _calibrated_engine() -> FatigueEngine:
    cfg = DMSConfig(
        calibration_duration_sec=1.0,
        microsleep_duration_sec=1.2,
        yawn_min_duration_sec=1.0,
        distraction_duration_sec=1.5,
        nod_duration_sec=1.2,
    )
    engine = FatigueEngine(cfg)
    for i in range(13):
        t = i * 0.1
        snap = engine.update(
            VisionObservation(
                timestamp=t,
                face_detected=True,
                ear=0.30,
                mar=0.15,
                blink_score=0.05,
                jaw_open_score=0.05,
                head_pose=HeadPose(pitch=2.0, yaw=-1.0, roll=0.0),
            )
        )
    assert snap.state == DriverState.ALERT or snap.calibration_progress == 1.0
    return engine


def test_auto_calibration_personalizes_ear_threshold():
    engine = _calibrated_engine()
    assert 0.22 <= engine.effective_ear_threshold <= 0.25


def test_microsleep_is_fps_independent():
    """Microsleep triggers at ~1.2s regardless of whether feed runs at 5 FPS or 25 FPS."""
    for step in (0.2, 0.04):
        engine = _calibrated_engine()
        t = 2.0
        triggered_at = None
        for _ in range(int(2.0 / step)):
            t += step
            snap = engine.update(
                VisionObservation(
                    timestamp=t,
                    face_detected=True,
                    ear=0.12,
                    mar=0.15,
                    blink_score=0.88,
                    jaw_open_score=0.05,
                    head_pose=HeadPose(pitch=2.0, yaw=-1.0),
                )
            )
            if snap.state == DriverState.CRITICAL_ALERT and triggered_at is None:
                triggered_at = t - 2.0
                assert any(e.event_type == EventType.MICROSLEEP for e in snap.emitted_events)
                break

        assert triggered_at is not None
        assert 1.15 <= triggered_at <= 1.45


def test_short_mouth_opening_does_not_count_as_yawn():
    engine = _calibrated_engine()
    t = 2.0
    for _ in range(5):
        t += 0.1
        snap = engine.update(
            VisionObservation(
                timestamp=t, face_detected=True, ear=0.30, mar=0.72, blink_score=0.05, jaw_open_score=0.70
            )
        )
    assert snap.yawn_count == 0


def test_sustained_yawn_registers_and_lowers_alertness():
    engine = _calibrated_engine()
    t = 2.0
    snap = None
    for _ in range(14):
        t += 0.1
        snap = engine.update(
            VisionObservation(
                timestamp=t, face_detected=True, ear=0.29, mar=0.75, blink_score=0.10, jaw_open_score=0.75
            )
        )
    assert snap is not None
    assert snap.yawn_count == 1
    assert snap.alertness_score < 95.0


def test_head_yaw_distraction_alert():
    engine = _calibrated_engine()
    t = 2.0
    triggered = False
    for _ in range(20):
        t += 0.1
        snap = engine.update(
            VisionObservation(
                timestamp=t,
                face_detected=True,
                ear=0.30,
                mar=0.15,
                blink_score=0.05,
                jaw_open_score=0.05,
                head_pose=HeadPose(pitch=2.0, yaw=35.0),
            )
        )
        if any(e.event_type == EventType.DISTRACTION for e in snap.emitted_events):
            triggered = True
            assert snap.state == DriverState.CRITICAL_ALERT
    assert triggered


def test_perclos_warmup_does_not_false_spike_on_normal_blink():
    engine = _calibrated_engine()
    t = 2.0
    # Simulate a normal 0.2s blink right after calibration
    for _ in range(2):
        t += 0.1
        snap = engine.update(
            VisionObservation(timestamp=t, face_detected=True, ear=0.14, mar=0.15, blink_score=0.80)
        )
    assert snap.perclos_pct < 5.0
    assert snap.state == DriverState.ALERT
