"""Domain models and schemas shared across DMS components."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class DriverState(str, Enum):
    """High-level operational state of the driver."""

    IDLE = "IDLE"
    CALIBRATING = "CALIBRATING"
    ALERT = "ALERT"
    FATIGUE_WARNING = "FATIGUE_WARNING"
    CRITICAL_ALERT = "CRITICAL_ALERT"


class EventType(str, Enum):
    """Discrete safety event categories persisted to SQLite."""

    MICROSLEEP = "MICROSLEEP"
    HEAD_NOD = "HEAD_NOD"
    HEAD_UP = "HEAD_UP"
    DISTRACTION = "DISTRACTION"
    FACE_LOST = "FACE_LOST"
    YAWN = "YAWN"
    FATIGUE_ADVISORY = "FATIGUE_ADVISORY"


@dataclass(frozen=True)
class HeadPose:
    """3D Euler angles of the driver's head in degrees."""

    pitch: float = 0.0  # Positive = nodding down, Negative = tilting head up
    yaw: float = 0.0    # Horizontal turn angle
    roll: float = 0.0   # Sideways tilt angle


@dataclass(frozen=True)
class VisionObservation:
    """Raw per-frame observations extracted by the computer vision backend."""

    timestamp: float
    face_detected: bool
    ear: float | None = None
    mar: float | None = None
    blink_score: float | None = None      # Avg MediaPipe eyeBlinkLeft/Right [0..1]
    jaw_open_score: float | None = None   # MediaPipe jawOpen blendshape [0..1]
    head_pose: HeadPose = field(default_factory=HeadPose)
    left_eye_points: tuple[tuple[int, int], ...] = ()
    right_eye_points: tuple[tuple[int, int], ...] = ()
    mouth_points: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class AlertEvent:
    """Safety event emitted by the fatigue engine when an incident occurs."""

    timestamp: float
    event_type: EventType
    severity: str  # "INFO", "WARNING", "CRITICAL"
    duration_sec: float
    alertness_score: float
    ear: float | None
    mar: float | None
    head_pitch: float
    head_yaw: float
    message: str


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Processed per-frame output consumed by the UI, audio controller, and logger."""

    timestamp: float
    state: DriverState
    status_message: str
    alertness_score: float           # 0 (exhausted) to 100 (fully alert)
    ear_smoothed: float | None
    mar_smoothed: float | None
    ear_threshold: float
    perclos_pct: float               # 0..100 (% eye closure in rolling window)
    blink_count: int
    blinks_per_min: float
    yawn_count: int
    head_pose: HeadPose              # Relative to calibrated baseline
    eye_closed_duration: float
    distraction_duration: float
    calibration_progress: float      # 0.0 to 1.0
    is_alarm_active: bool
    is_warning_active: bool
    face_detected: bool
    emitted_events: tuple[AlertEvent, ...] = ()


@dataclass(frozen=True)
class SessionSummary:
    """Aggregate statistics for a completed or active driving session."""

    session_id: int
    started_at: str
    ended_at: str | None
    duration_sec: float
    avg_alertness: float
    min_alertness: float
    total_blinks: int
    total_yawns: int
    microsleep_count: int
    distraction_count: int
    head_nod_count: int
    fatigue_warning_count: int
