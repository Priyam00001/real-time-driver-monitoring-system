"""Pure mathematical utilities for facial geometry, 3D head pose, and signal filtering."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from dms.models import HeadPose

# Canonical MediaPipe 478-point Face Landmarker indices
# Ordered for 6-point EAR formula: [p1(outer), p2(upper1), p3(upper2), p4(inner), p5(lower2), p6(lower1)]
LEFT_EYE_LANDMARKS: tuple[int, ...] = (362, 385, 387, 263, 373, 380)
RIGHT_EYE_LANDMARKS: tuple[int, ...] = (33, 160, 158, 133, 153, 144)

# 8-point inner-lip contour for MAR: [left, right, top_mid, bot_mid, top_l, bot_l, top_r, bot_r]
MOUTH_LANDMARKS: tuple[int, ...] = (78, 308, 13, 14, 82, 87, 312, 317)

Point2D = Sequence[float]


def _euclidean(p1: Point2D, p2: Point2D) -> float:
    return math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1]))


def compute_ear(eye_points: Sequence[Point2D]) -> float:
    """Compute Eye Aspect Ratio (Soukupova & Cech, 2016).

    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    Returns 0.0 safely if horizontal eye width degenerates to zero.
    """
    if len(eye_points) != 6:
        raise ValueError(f"Expected 6 eye landmarks, received {len(eye_points)}")

    vertical_1 = _euclidean(eye_points[1], eye_points[5])
    vertical_2 = _euclidean(eye_points[2], eye_points[4])
    horizontal = _euclidean(eye_points[0], eye_points[3])

    if horizontal <= 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def compute_mar(mouth_points: Sequence[Point2D]) -> float:
    """Compute Mouth Aspect Ratio across three vertical lip pairs over mouth width.

    Input order: [left, right, top_mid, bot_mid, top_l, bot_l, top_r, bot_r].
    """
    if len(mouth_points) != 8:
        raise ValueError(f"Expected 8 mouth landmarks, received {len(mouth_points)}")

    horizontal = _euclidean(mouth_points[0], mouth_points[1])
    if horizontal <= 1e-6:
        return 0.0

    v_mid = _euclidean(mouth_points[2], mouth_points[3])
    v_left = _euclidean(mouth_points[4], mouth_points[5])
    v_right = _euclidean(mouth_points[6], mouth_points[7])
    return (v_mid + v_left + v_right) / (3.0 * horizontal)


def extract_head_pose_from_matrix(transform_matrix: np.ndarray) -> HeadPose:
    """Extract Pitch, Yaw, and Roll (degrees) from MediaPipe's 4x4 facial transform matrix.

    MediaPipe's right-handed facial transformation matrix maps canonical face space
    (+X right, +Y up, +Z toward camera) into camera space.
    Sign convention returned:
      - pitch > 0: head nodding downward (chin down)
      - pitch < 0: head tilted upward (chin up)
      - yaw   != 0: head turned sideways
      - roll  != 0: head tilted sideways
    """
    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transformation matrix, got shape {mat.shape}")

    rot = mat[:3, :3]
    sy = math.hypot(rot[0, 0], rot[1, 0])
    singular = sy < 1e-6

    if not singular:
        x_rad = math.atan2(rot[2, 1], rot[2, 2])
        y_rad = math.atan2(-rot[2, 0], sy)
        z_rad = math.atan2(rot[1, 0], rot[0, 0])
    else:
        x_rad = math.atan2(-rot[1, 2], rot[1, 1])
        y_rad = math.atan2(-rot[2, 0], sy)
        z_rad = 0.0

    # Positive x_rad = nodding down; negative x_rad = tilting head up
    pitch_deg = math.degrees(x_rad)
    yaw_deg = math.degrees(y_rad)
    roll_deg = math.degrees(z_rad)

    return HeadPose(
        pitch=round(pitch_deg, 2),
        yaw=round(yaw_deg, 2),
        roll=round(roll_deg, 2),
    )


class ExponentialMovingAverage:
    """Low-pass EMA filter to suppress high-frequency landmark jitter."""

    def __init__(self, alpha: float = 0.35) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0.0, 1.0]")
        self._alpha = alpha
        self._value: float | None = None

    @property
    def value(self) -> float | None:
        return self._value

    def update(self, measurement: float) -> float:
        if self._value is None:
            self._value = float(measurement)
        else:
            self._value = self._alpha * float(measurement) + (1.0 - self._alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None
