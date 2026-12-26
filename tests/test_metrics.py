"""Unit tests for facial geometry metrics, 3D head pose, and EMA filtering."""

import math
import numpy as np
import pytest

from dms.metrics import (
    ExponentialMovingAverage,
    compute_ear,
    compute_mar,
    extract_head_pose_from_matrix,
)


def test_compute_ear_open_vs_closed_eye():
    open_eye = [(0, 0), (2, 3), (4, 3), (6, 0), (4, -3), (2, -3)]
    closed_eye = [(0, 0), (2, 0.3), (4, 0.3), (6, 0), (4, -0.3), (2, -0.3)]

    assert compute_ear(open_eye) == pytest.approx(1.0, abs=1e-4)
    assert compute_ear(closed_eye) == pytest.approx(0.1, abs=1e-4)
    assert compute_ear(open_eye) > compute_ear(closed_eye)


def test_compute_ear_handles_zero_width_safely():
    degenerate = [(5, 5)] * 6
    assert compute_ear(degenerate) == 0.0


def test_compute_ear_rejects_wrong_landmark_count():
    with pytest.raises(ValueError):
        compute_ear([(0, 0), (1, 1)])


def test_compute_mar_closed_vs_yawn():
    closed_mouth = [(0, 0), (10, 0), (5, 0.2), (5, -0.2), (3, 0.2), (3, -0.2), (7, 0.2), (7, -0.2)]
    yawn_mouth = [(0, 0), (10, 0), (5, 4.5), (5, -4.5), (3, 4.0), (3, -4.0), (7, 4.0), (7, -4.0)]

    assert compute_mar(closed_mouth) < 0.1
    assert compute_mar(yawn_mouth) > 0.8


def test_extract_head_pose_identity_is_zero():
    identity = np.eye(4)
    pose = extract_head_pose_from_matrix(identity)
    assert pose.pitch == pytest.approx(0.0, abs=1e-2)
    assert pose.yaw == pytest.approx(0.0, abs=1e-2)
    assert pose.roll == pytest.approx(0.0, abs=1e-2)


def test_extract_head_pose_yaw_rotation():
    angle_deg = 30.0
    rad = math.radians(angle_deg)
    mat = np.eye(4)
    mat[0, 0] = math.cos(rad)
    mat[0, 2] = math.sin(rad)
    mat[2, 0] = -math.sin(rad)
    mat[2, 2] = math.cos(rad)

    pose = extract_head_pose_from_matrix(mat)
    assert pose.yaw == pytest.approx(30.0, abs=0.5)


def test_ema_smooths_step_change():
    ema = ExponentialMovingAverage(alpha=0.5)
    assert ema.update(1.0) == pytest.approx(1.0)
    assert ema.update(0.0) == pytest.approx(0.5)
    assert ema.update(0.0) == pytest.approx(0.25)
