"""Central configuration for the emotion tracker.

Keeping tunables in one place makes it easy to grow from the face-landmark MVP
into the full face + body emotion pipeline (see PLAN.md).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Repo-root-relative default location for downloaded model assets.
_DEFAULT_MODEL_PATH = os.path.join("models", "face_landmarker.task")
_DEFAULT_POSE_PATH = os.path.join("models", "pose_landmarker_lite.task")
_DEFAULT_BASELINE_PATH = os.path.join("models", "neutral_baseline.json")
_DEFAULT_POSTURE_BASELINE_PATH = os.path.join("models", "posture_baseline.json")


@dataclass
class CaptureConfig:
    """Video capture settings."""

    camera_index: int = 0          # default webcam; overridden by --source for files
    frame_width: int = 1280
    frame_height: int = 720
    flip_horizontal: bool = True   # mirror so it feels like a mirror, not a photo


@dataclass
class FaceConfig:
    """MediaPipe FaceLandmarker (Tasks API) settings."""

    model_path: str = _DEFAULT_MODEL_PATH
    num_faces: int = 1
    output_blendshapes: bool = True             # 52 expression coeffs -> emotion signal
    output_transformation_matrix: bool = True   # head pose (4x4) for later phases
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class BodyConfig:
    """MediaPipe PoseLandmarker (Tasks API) settings."""

    enabled: bool = True
    model_path: str = _DEFAULT_POSE_PATH
    num_poses: int = 1
    min_pose_detection_confidence: float = 0.5
    min_pose_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    visibility_threshold: float = 0.5   # landmarks below this are treated as missing
    baseline_path: str = _DEFAULT_POSTURE_BASELINE_PATH  # upright-posture calibration


@dataclass
class EmotionConfig:
    """Emotion estimator + calibration settings."""

    smoothing: float = 0.35              # EMA weight of the newest frame
    hysteresis: float = 0.08             # margin a new label must beat to switch
    baseline_path: str = _DEFAULT_BASELINE_PATH
    calibration_frames: int = 45         # ~1.5s of neutral capture at 30 fps


@dataclass
class DisplayConfig:
    """Rendering / HUD settings."""

    draw_points: bool = True
    point_radius: int = 1
    show_blendshapes: bool = True   # show top expression coefficients in the HUD
    top_blendshapes: int = 5
    show_hud: bool = True
    window_name: str = "Emotion Tracker - Face Landmark MVP"


@dataclass
class AppConfig:
    capture: CaptureConfig = None
    face: FaceConfig = None
    body: BodyConfig = None
    emotion: EmotionConfig = None
    display: DisplayConfig = None

    def __post_init__(self) -> None:
        self.capture = self.capture or CaptureConfig()
        self.face = self.face or FaceConfig()
        self.body = self.body or BodyConfig()
        self.emotion = self.emotion or EmotionConfig()
        self.display = self.display or DisplayConfig()
