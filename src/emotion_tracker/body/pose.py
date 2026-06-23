"""Body landmark detection via MediaPipe PoseLandmarker (Tasks API).

Mirrors face/landmarker.py: given a frame, return the 33 BlazePose body
landmarks (with per-point visibility) plus the metric "world" landmarks. These
feed posture features in body/features.py, the body half of the emotion signal
(see PLAN.md Phase 4).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from ..assets import ensure_pose_landmarker_model
from ..config import BodyConfig

# BlazePose 33-landmark topology (the indices we actually use for posture).
POSE_LANDMARKS = {
    "nose": 0,
    "left_ear": 7, "right_ear": 8,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
}

# Curated skeleton edges for a clean upper-body overlay.
POSE_CONNECTIONS = [
    (11, 12),                      # shoulders
    (11, 13), (13, 15),            # left arm
    (12, 14), (14, 16),            # right arm
    (11, 23), (12, 24), (23, 24),  # torso
    (23, 25), (25, 27),            # left leg
    (24, 26), (26, 28),            # right leg
    (0, 11), (0, 12),              # neck-ish (nose to shoulders)
]


@dataclass
class PoseResult:
    """One detected body.

    Attributes:
        landmarks_norm: (33, 3) normalized coords (x, y in [0, 1], z relative).
        landmarks_px:   (33, 2) pixel coords for the current frame.
        visibility:     (33,) per-landmark visibility in [0, 1].
        world:          (33, 3) metric coords (meters, hip-centered), or None.
    """

    landmarks_norm: np.ndarray
    landmarks_px: np.ndarray
    visibility: np.ndarray
    world: np.ndarray | None = None

    def visible(self, index: int, threshold: float = 0.5) -> bool:
        return bool(self.visibility[index] >= threshold)


@dataclass
class PoseDetectionResult:
    """All bodies found in one frame."""

    poses: List[PoseResult]

    @property
    def num_poses(self) -> int:
        return len(self.poses)


class PoseLandmarkerDetector:
    """Typed wrapper over the MediaPipe PoseLandmarker (Tasks API), VIDEO mode.

        with PoseLandmarkerDetector(cfg) as det:
            result = det.process(frame_bgr)
    """

    def __init__(self, config: BodyConfig | None = None) -> None:
        self.config = config or BodyConfig()
        model_path = ensure_pose_landmarker_model(self.config.model_path)

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=self.config.num_poses,
            min_pose_detection_confidence=self.config.min_pose_detection_confidence,
            min_pose_presence_confidence=self.config.min_pose_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

        # VIDEO mode requires strictly increasing timestamps (milliseconds).
        self._start = time.perf_counter()
        self._last_ts = -1

    def _next_timestamp_ms(self) -> int:
        ts = int((time.perf_counter() - self._start) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts
        return ts

    def process(self, frame_bgr: np.ndarray) -> PoseDetectionResult:
        """Detect bodies in a BGR frame and return their landmarks."""
        import cv2  # local import keeps this module importable without a camera

        height, width = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        poses: List[PoseResult] = []
        for i, landmarks in enumerate(result.pose_landmarks):
            norm = np.array([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float32)
            vis = np.array([lm.visibility for lm in landmarks], dtype=np.float32)
            px = np.column_stack(
                (norm[:, 0] * width, norm[:, 1] * height)
            ).astype(np.int32)

            world = None
            if result.pose_world_landmarks and i < len(result.pose_world_landmarks):
                world = np.array(
                    [(lm.x, lm.y, lm.z) for lm in result.pose_world_landmarks[i]],
                    dtype=np.float32,
                )

            poses.append(PoseResult(
                landmarks_norm=norm, landmarks_px=px, visibility=vis, world=world,
            ))

        return PoseDetectionResult(poses=poses)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseLandmarkerDetector":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
