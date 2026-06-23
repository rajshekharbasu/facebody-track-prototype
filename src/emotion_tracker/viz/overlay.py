"""Drawing utilities: render face landmarks and a small HUD onto frames.

The legacy MediaPipe ``solutions.drawing_utils`` was removed in recent releases,
so we draw the points ourselves with OpenCV. For the MVP we render every
landmark as a dot (clearly "detecting face points") and highlight a few named
anchors so the facial structure is visible.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from ..config import DisplayConfig
from ..face.landmarker import LANDMARK_INDICES, FaceResult

_POINT_COLOR = (0, 255, 0)       # green dots for all landmarks
_ANCHOR_COLOR = (0, 165, 255)    # orange for named anchor points
_HUD_COLOR = (0, 255, 0)
_POSE_LINE = (230, 200, 90)      # BGR — light cyan-blue skeleton lines
_POSE_JOINT = (255, 255, 0)      # BGR — cyan joints


def draw_face_points(frame_bgr: np.ndarray, faces: List[FaceResult],
                     display: DisplayConfig) -> None:
    """Draw all landmark points (and named anchors) in place on a BGR frame."""
    if not display.draw_points:
        return
    r = max(1, display.point_radius)
    for face in faces:
        for x, y in face.landmarks_px:
            cv2.circle(frame_bgr, (int(x), int(y)), r, _POINT_COLOR, -1, cv2.LINE_AA)
        # Emphasize the named anchors used by downstream feature extraction.
        for idx in LANDMARK_INDICES.values():
            x, y = face.landmarks_px[idx]
            cv2.circle(frame_bgr, (int(x), int(y)), r + 2, _ANCHOR_COLOR, -1, cv2.LINE_AA)


def draw_pose(frame_bgr: np.ndarray, poses, connections, vis_thr: float = 0.5) -> None:
    """Draw body skeletons (visible edges + joints) in place on a BGR frame."""
    for pose in poses:
        px, vis = pose.landmarks_px, pose.visibility
        for a, b in connections:
            if a < len(vis) and b < len(vis) and vis[a] >= vis_thr and vis[b] >= vis_thr:
                pa = (int(px[a][0]), int(px[a][1]))
                pb = (int(px[b][0]), int(px[b][1]))
                cv2.line(frame_bgr, pa, pb, _POSE_LINE, 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(px):
            if vis[i] >= vis_thr:
                cv2.circle(frame_bgr, (int(x), int(y)), 4, _POSE_JOINT, -1, cv2.LINE_AA)


def _put(frame_bgr, text, x, y, color=_HUD_COLOR, scale=0.6):
    cv2.putText(frame_bgr, text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame_bgr, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)


def draw_hud(frame_bgr: np.ndarray, *, fps: float, faces: List[FaceResult],
             display: DisplayConfig, emotion=None, extra_lines: List[str] | None = None) -> None:
    """Draw runtime stats, the emotion estimate, and the top blendshapes.

    `emotion` is an optional object with ``.label`` and ``.confidence`` (an
    EmotionResult); when present it's shown prominently at the top of the HUD.
    `extra_lines` are appended after the standard stats (e.g. head pose, calibration).
    """
    num_landmarks = faces[0].num_landmarks if faces else 0
    x, y = 12, 30
    if emotion is not None and faces:
        _put(frame_bgr, f"{emotion.label.upper()}  {emotion.confidence:0.0%}",
             x, y, color=(0, 255, 255), scale=0.8)
        y += 30
    lines = [
        f"FPS: {fps:5.1f}",
        f"Faces: {len(faces)}",
        f"Landmarks/face: {num_landmarks}",
    ]
    lines += extra_lines or []
    lines.append("Keys: c=face p=posture cal, q=quit")
    for line in lines:
        _put(frame_bgr, line, x, y)
        y += 26

    if display.show_blendshapes and faces:
        y += 8
        _put(frame_bgr, "Top expressions:", x, y, color=(255, 255, 0))
        y += 24
        for name, score in faces[0].top_blendshapes(display.top_blendshapes):
            bar = "#" * int(round(score * 12))
            _put(frame_bgr, f"{name:<18}{score:0.2f} {bar}", x, y,
                 color=(255, 255, 0), scale=0.5)
            y += 20
