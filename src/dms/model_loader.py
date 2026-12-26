"""Automatic downloader and SHA-256 verifier for the MediaPipe Face Landmarker model."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Callable

MODEL_URLS = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
)

EXPECTED_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_face_landmarker_model(
    destination: Path,
    progress_callback: Callable[[str], None] | None = None,
) -> Path:
    """Ensure face_landmarker.task exists locally, downloading it (~3.8 MB) if needed."""
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size > 1_000_000:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(".task.download")

    last_error: Exception | None = None
    for url in MODEL_URLS:
        try:
            if progress_callback:
                progress_callback(f"Downloading MediaPipe Face Landmarker model from {url}...")
            urllib.request.urlretrieve(url, tmp_path)

            checksum = _sha256_file(tmp_path)
            if checksum != EXPECTED_SHA256:
                if tmp_path.stat().st_size < 1_000_000:
                    raise RuntimeError(
                        f"Downloaded file too small ({tmp_path.stat().st_size} bytes); expected ~3.8 MB."
                    )

            tmp_path.replace(destination)
            if progress_callback:
                progress_callback(f"Model ready at {destination}")
            return destination
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(
        "Unable to download MediaPipe face_landmarker.task automatically. "
        f"Download it manually from {MODEL_URLS[0]} and place it at: {destination}"
    ) from last_error
