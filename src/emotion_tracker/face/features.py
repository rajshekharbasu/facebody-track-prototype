"""Geometric facial features derived from landmarks + head pose (Phase 2).

Blendshapes already capture most expression, but these scale-normalized
geometric measures are independent signals that (a) feed a quality/reliability
estimate used to gate the emotion classifier, (b) give the dashboard richer
"face signals", and (c) become input features for the ML classifier in Phase 3 v1.

All ratios are normalized by the interocular distance, so they are invariant to
how close the face is to the camera.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .landmarker import FaceResult

# MediaPipe Face Mesh canonical landmark indices.
_L_EYE = {"top": 159, "bottom": 145, "outer": 33, "inner": 133}
_R_EYE = {"top": 386, "bottom": 374, "outer": 263, "inner": 362}
_MOUTH = {"left": 61, "right": 291, "top": 13, "bottom": 14}
_L_BROW, _R_BROW = 105, 334  # mid-eyebrow points


@dataclass
class FaceFeatures:
    """Scale-normalized geometric features + head pose for one face."""

    interocular_px: float
    ear_left: float          # eye aspect ratio (openness); ~0.3 open, ~0.1 closed
    ear_right: float
    mar: float               # mouth aspect ratio (openness)
    mouth_width_ratio: float  # mouth corner-to-corner / interocular (smile width)
    brow_raise: float        # brow-to-eye gap / interocular
    yaw: Optional[float]     # head turn left/right, degrees (None if no pose matrix)
    pitch: Optional[float]   # head nod up/down, degrees
    roll: Optional[float]    # head tilt, degrees
    quality: float           # [0, 1] reliability of expression for this frame

    @property
    def ear(self) -> float:
        return 0.5 * (self.ear_left + self.ear_right)


def _dist(px: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(px[i].astype(np.float64) - px[j].astype(np.float64)))


def _ear(px: np.ndarray, idx: dict) -> float:
    horizontal = _dist(px, idx["outer"], idx["inner"])
    if horizontal < 1e-6:
        return 0.0
    return _dist(px, idx["top"], idx["bottom"]) / horizontal


def head_pose_from_transform(transform: Optional[np.ndarray]
                             ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Decompose the 4x4 facial transformation matrix into (yaw, pitch, roll) degrees.

    The rotation may carry scale, so we normalize the columns of the upper-left
    3x3 before extracting Euler angles.
    """
    if transform is None or transform.shape != (4, 4):
        return None, None, None

    r = transform[:3, :3].astype(np.float64).copy()
    norms = np.linalg.norm(r, axis=0)
    if np.any(norms < 1e-8):
        return None, None, None
    r /= norms  # remove scale, keep rotation

    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy < 1e-6:  # gimbal lock
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    else:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _quality(interocular_px: float, frame_width: int,
             yaw: Optional[float], pitch: Optional[float]) -> float:
    """Reliability of the expression signal for this frame, in [0, 1].

    Falls when the head is turned far (blendshapes degrade) or the face is small
    in frame (fewer pixels -> noisier landmarks).
    """
    # Head pose: full trust within a comfortable cone, decaying outside it.
    if yaw is None or pitch is None:
        pose = 0.7  # unknown pose -> mild penalty
    else:
        def cone(angle, ok, hard):
            a = abs(angle)
            if a <= ok:
                return 1.0
            return max(0.25, 1.0 - (a - ok) / (hard - ok))
        pose = min(cone(yaw, 15, 50), cone(pitch, 20, 45))

    # Face size: interocular distance relative to frame width.
    ratio = interocular_px / max(1, frame_width)
    size = min(1.0, max(0.3, ratio / 0.10))

    return round(max(0.0, min(1.0, pose * size)), 3)


def compute_features(face: FaceResult, frame_size: Tuple[int, int]) -> FaceFeatures:
    """Compute geometric features + head pose + quality for a detected face."""
    px = face.landmarks_px
    frame_width = frame_size[0]

    interocular = _dist(px, _L_EYE["outer"], _R_EYE["outer"])
    iod = interocular if interocular > 1e-6 else 1.0

    ear_l = _ear(px, _L_EYE)
    ear_r = _ear(px, _R_EYE)
    mouth_w = _dist(px, _MOUTH["left"], _MOUTH["right"])
    mar = _dist(px, _MOUTH["top"], _MOUTH["bottom"]) / mouth_w if mouth_w > 1e-6 else 0.0
    brow = 0.5 * (_dist(px, _L_BROW, _L_EYE["top"]) + _dist(px, _R_BROW, _R_EYE["top"]))

    yaw, pitch, roll = head_pose_from_transform(face.transform)
    quality = _quality(interocular, frame_width, yaw, pitch)

    return FaceFeatures(
        interocular_px=round(interocular, 1),
        ear_left=round(ear_l, 3),
        ear_right=round(ear_r, 3),
        mar=round(mar, 3),
        mouth_width_ratio=round(mouth_w / iod, 3),
        brow_raise=round(brow / iod, 3),
        yaw=None if yaw is None else round(yaw, 1),
        pitch=None if pitch is None else round(pitch, 1),
        roll=None if roll is None else round(roll, 1),
        quality=quality,
    )
