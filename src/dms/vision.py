"""MediaPipe Tasks Face Landmarker vision pipeline."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from dms.metrics import (
    LEFT_EYE_LANDMARKS,
    MOUTH_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
    compute_ear,
    compute_mar,
    extract_head_pose_from_matrix,
)
from dms.model_loader import ensure_face_landmarker_model
from dms.models import HeadPose, VisionObservation


class FaceVisionPipeline:
    """Extracts 478 3D face landmarks, 52 blendshapes, and 3D head pose per frame."""

    def __init__(self, model_path: Path) -> None:
        resolved_model = ensure_face_landmarker_model(model_path)

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = 0

    def process_frame(self, bgr_frame: np.ndarray, timestamp: float | None = None) -> VisionObservation:
        """Run MediaPipe inference on a BGR OpenCV frame and return structured observations."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        ts_ms = int(now * 1000)
        if ts_ms <= self._last_timestamp_ms:
            ts_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts_ms

        height, width = bgr_frame.shape[:2]
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            return VisionObservation(timestamp=now, face_detected=False)

        landmarks = result.face_landmarks[0]

        def _extract_pts(indices: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
            return tuple(
                (int(landmarks[idx].x * width), int(landmarks[idx].y * height))
                for idx in indices
            )

        left_eye_pts = _extract_pts(LEFT_EYE_LANDMARKS)
        right_eye_pts = _extract_pts(RIGHT_EYE_LANDMARKS)
        mouth_pts = _extract_pts(MOUTH_LANDMARKS)

        left_ear = compute_ear(left_eye_pts)
        right_ear = compute_ear(right_eye_pts)
        ear = (left_ear + right_ear) / 2.0
        mar = compute_mar(mouth_pts)

        blink_score: float | None = None
        jaw_open_score: float | None = None
        if result.face_blendshapes:
            blend_map = {cat.category_name: float(cat.score) for cat in result.face_blendshapes[0]}
            if "eyeBlinkLeft" in blend_map and "eyeBlinkRight" in blend_map:
                blink_score = (blend_map["eyeBlinkLeft"] + blend_map["eyeBlinkRight"]) / 2.0
            if "jawOpen" in blend_map:
                jaw_open_score = blend_map["jawOpen"]

        head_pose = HeadPose()
        if result.facial_transformation_matrixes:
            head_pose = extract_head_pose_from_matrix(result.facial_transformation_matrixes[0])

        return VisionObservation(
            timestamp=now,
            face_detected=True,
            ear=ear,
            mar=mar,
            blink_score=blink_score,
            jaw_open_score=jaw_open_score,
            head_pose=head_pose,
            left_eye_points=left_eye_pts,
            right_eye_points=right_eye_pts,
            mouth_points=mouth_pts,
        )

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
