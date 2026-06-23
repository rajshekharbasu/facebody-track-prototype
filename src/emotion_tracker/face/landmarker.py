"""Face landmark detection via MediaPipe FaceLandmarker (Tasks API).

This is the heart of the Phase 1 MVP: given a frame, return the dense set of
478 facial landmarks plus 52 expression *blendshapes* (e.g. ``mouthSmileLeft``,
``browDownLeft``, ``jawOpen``). The blendshapes are the bridge to Phase 2 —
they map closely to facial action units, which drive emotion estimation
(see PLAN.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from ..assets import ensure_face_landmarker_model
from ..config import FaceConfig

# A few landmark indices that are useful anchors for later feature work.
# (MediaPipe Face Mesh canonical topology, shared by FaceLandmarker.)
LANDMARK_INDICES = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "left_mouth_corner": 61,
    "right_mouth_corner": 291,
    "upper_lip_top": 13,
    "lower_lip_bottom": 14,
    "left_eyebrow_inner": 55,
    "right_eyebrow_inner": 285,
}


@dataclass
class FaceResult:
    """One detected face.

    Attributes:
        landmarks_norm: (N, 3) normalized coords (x, y in [0, 1], z relative to face).
        landmarks_px:   (N, 2) pixel coords (x, y) for the current frame.
        blendshapes:    name -> score in [0, 1] for the 52 expression coefficients.
        transform:      (4, 4) facial transformation matrix (canonical -> detected),
                        or None. Used to recover head pose. See face/features.py.
    """

    landmarks_norm: np.ndarray
    landmarks_px: np.ndarray
    blendshapes: Dict[str, float] = field(default_factory=dict)
    transform: np.ndarray | None = None

    @property
    def num_landmarks(self) -> int:
        return int(self.landmarks_norm.shape[0])

    def point_px(self, name: str) -> np.ndarray:
        """Pixel coordinate of a named anchor landmark (see LANDMARK_INDICES)."""
        return self.landmarks_px[LANDMARK_INDICES[name]]

    def top_blendshapes(self, n: int = 5) -> List[tuple[str, float]]:
        """The n most-activated expression coefficients, highest first."""
        return sorted(self.blendshapes.items(), key=lambda kv: kv[1], reverse=True)[:n]


@dataclass
class DetectionResult:
    """All faces found in one frame."""

    faces: List[FaceResult]

    @property
    def num_faces(self) -> int:
        return len(self.faces)


class FaceLandmarkerDetector:
    """Typed wrapper over the MediaPipe FaceLandmarker (Tasks API), VIDEO mode.

    Use as a context manager so the underlying graph is released cleanly:

        with FaceLandmarkerDetector(cfg) as det:
            result = det.process(frame_bgr)
            for face in result.faces:
                ...
    """

    def __init__(self, config: FaceConfig | None = None) -> None:
        self.config = config or FaceConfig()
        model_path = ensure_face_landmarker_model(self.config.model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.config.num_faces,
            min_face_detection_confidence=self.config.min_face_detection_confidence,
            min_face_presence_confidence=self.config.min_face_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_face_blendshapes=self.config.output_blendshapes,
            output_facial_transformation_matrixes=self.config.output_transformation_matrix,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

        # VIDEO mode requires strictly increasing timestamps (milliseconds).
        self._start = time.perf_counter()
        self._last_ts = -1

    def _next_timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._start) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr: np.ndarray) -> DetectionResult:
        """Detect faces in a BGR frame and return their landmarks + blendshapes."""
        import cv2  # local import keeps this module importable without a camera

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        faces: List[FaceResult] = []
        for i, landmarks in enumerate(result.face_landmarks):
            norm = np.array([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float32)
            px = np.column_stack(
                (norm[:, 0] * width, norm[:, 1] * height)
            ).astype(np.int32)

            blendshapes: Dict[str, float] = {}
            if result.face_blendshapes and i < len(result.face_blendshapes):
                blendshapes = {
                    cat.category_name: float(cat.score)
                    for cat in result.face_blendshapes[i]
                }

            transform: np.ndarray | None = None
            matrices = result.facial_transformation_matrixes
            if matrices and i < len(matrices):
                transform = np.array(matrices[i], dtype=np.float32).reshape(4, 4)

            faces.append(FaceResult(
                landmarks_norm=norm, landmarks_px=px,
                blendshapes=blendshapes, transform=transform,
            ))

        return DetectionResult(faces=faces)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceLandmarkerDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
