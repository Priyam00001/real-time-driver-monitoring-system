"""Configuration management for the Real-Time Driver Monitoring System."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class DMSConfig:
    """Typed configuration for vision, fatigue modeling, audio, and storage."""

    # Camera & Capture
    camera_index: int = 0
    frame_width: int = 720

    # Personalization & Calibration
    calibration_duration_sec: float = 3.0
    calibration_settle_sec: float = 0.5    # Brief grace window after clicking Start before sampling baseline
    ear_ratio_threshold: float = 0.78      # Eye closed if EAR < baseline_ear * ratio + offset
    ear_sensitivity_offset: float = -0.05  # Tuned permanent offset for optimal eye-closure accuracy
    default_ear_threshold: float = 0.23
    blink_blendshape_threshold: float = 0.65

    # Critical & Warning Time Thresholds (FPS-independent)
    microsleep_duration_sec: float = 1.3
    yawn_mar_threshold: float = 0.62
    yawn_blendshape_threshold: float = 0.55
    yawn_min_duration_sec: float = 1.0
    yawn_cooldown_sec: float = 3.5

    # 3D Head Pose Limits (relative to calibrated neutral pose, in degrees)
    head_yaw_limit_deg: float = 24.0
    head_pitch_nod_deg: float = 24.0       # Pitch DOWN threshold (drowsy head drop)
    head_pitch_up_limit_deg: float = 60.0  # Pitch UP threshold (> 60 degrees looking up)
    distraction_duration_sec: float = 2.0
    nod_duration_sec: float = 1.4
    head_up_duration_sec: float = 1.5
    no_face_timeout_sec: float = 2.5

    # Predictive Fatigue Windows & Scoring
    perclos_window_sec: float = 60.0
    yawn_window_sec: float = 300.0
    fatigue_warning_score: float = 65.0
    critical_fatigue_score: float = 40.0
    ema_alpha: float = 0.35

    # Paths (resolved relative to project root)
    model_path: Path = PROJECT_ROOT / "models" / "face_landmarker.task"
    db_path: Path = PROJECT_ROOT / "data" / "dms_telemetry.db"
    export_dir: Path = PROJECT_ROOT / "exports"
    custom_alert_sound: Path = PROJECT_ROOT / "assets" / "alert.wav"

    @classmethod
    def load(cls, config_file: Path | None = None) -> "DMSConfig":
        """Load configuration from JSON file if present, falling back to defaults."""
        target = config_file or (PROJECT_ROOT / "config.json")
        if not target.exists():
            return cls()

        with target.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = json.load(fh)

        valid_fields = {f.name for f in fields(cls)}
        filtered: dict[str, Any] = {}
        for key, value in raw.items():
            if key not in valid_fields:
                continue
            if key in {"model_path", "db_path", "export_dir", "custom_alert_sound"}:
                p = Path(value)
                filtered[key] = p if p.is_absolute() else PROJECT_ROOT / p
            else:
                filtered[key] = value
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to JSON-safe dictionary."""
        data = asdict(self)
        for key in ("model_path", "db_path", "export_dir", "custom_alert_sound"):
            data[key] = str(data[key])
        return data
