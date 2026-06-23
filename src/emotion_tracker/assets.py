"""Model asset management.

The MediaPipe Tasks API needs a `.task` model bundle on disk. This helper makes
sure it's present, downloading it on first run so the user doesn't have to.
"""

from __future__ import annotations

import os
import urllib.request

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


def _ensure_model(path: str, url: str, name: str) -> str:
    """Return `path`, downloading `url` there if the file is missing."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"Downloading {name} model -> {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as exc:  # noqa: BLE001 - surface a clear, actionable message
        raise RuntimeError(
            f"Failed to download the model from {url}: {exc}\n"
            f"Download it manually and save it to {path}."
        ) from exc
    print("Model ready.")
    return path


def ensure_face_landmarker_model(path: str) -> str:
    """Return `path`, downloading the FaceLandmarker model there if missing."""
    return _ensure_model(path, FACE_LANDMARKER_URL, "FaceLandmarker")


def ensure_pose_landmarker_model(path: str) -> str:
    """Return `path`, downloading the PoseLandmarker (lite) model there if missing."""
    return _ensure_model(path, POSE_LANDMARKER_URL, "PoseLandmarker")
