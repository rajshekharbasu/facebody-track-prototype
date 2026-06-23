"""Posture features and a stateful posture estimator (Phase 4).

Body language carries affect that the face misses: a slumped, closed posture
reads as low energy; an open, upright one as engaged; lots of movement as
restlessness. These are *posture cues*, not discrete emotions — they become the
body half of the multimodal fusion in PLAN.md Phase 5.

All distances are normalized by shoulder width, so they're invariant to how far
the person sits from the camera. Values are heuristic v0 (no per-user posture
calibration yet); movement, lean, and tilt are the most framing-robust.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np

from .pose import POSE_LANDMARKS as P
from .pose import PoseResult


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _dist(px: np.ndarray, i: int, j: int) -> float:
    return float(np.linalg.norm(px[i].astype(np.float64) - px[j].astype(np.float64)))


@dataclass
class BodyFeatures:
    """Per-frame geometric posture features."""

    visible: bool
    shoulder_width_px: float
    shoulder_tilt_deg: float       # +ve = left shoulder lower than right (image space)
    head_lateral: float            # nose offset from shoulder midpoint / shoulder width
    head_height_ratio: float       # (shoulders_y - nose_y) / shoulder width; smaller = slumped
    openness: Optional[float]      # mean wrist offset from torso / shoulder width


@dataclass
class PostureState:
    """Smoothed, interpretable posture cues for one frame."""

    label: str
    uprightness: float    # [0, 1]
    openness: float       # [0, 1]
    energy: float         # [0, 1] movement / fidget
    lean: float           # [-1, 1] signed (image left .. right)
    tilt_deg: float
    reliability: float    # [0, 1]; 0 when the upper body isn't clearly visible

    def as_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for k in ("uprightness", "openness", "energy", "lean", "tilt_deg", "reliability"):
            d[k] = round(float(d[k]), 3)
        return d


def compute_body_features(pose: PoseResult, vis_thr: float = 0.5) -> BodyFeatures:
    """Geometric posture features from one detected body."""
    px = pose.landmarks_px
    ls, rs, nose = P["left_shoulder"], P["right_shoulder"], P["nose"]

    visible = (pose.visible(ls, vis_thr) and pose.visible(rs, vis_thr)
               and pose.visible(nose, vis_thr))

    sw = _dist(px, ls, rs)
    if sw < 1e-6:
        sw = 1.0
    mid = (px[ls].astype(np.float64) + px[rs].astype(np.float64)) / 2.0

    dx = float(px[ls][0] - px[rs][0])
    dy = float(px[ls][1] - px[rs][1])
    tilt = math.degrees(math.atan2(dy, abs(dx) + 1e-6))  # 0 = level shoulders

    head_lateral = (float(px[nose][0]) - mid[0]) / sw
    head_height = (mid[1] - float(px[nose][1])) / sw  # y grows downward

    open_vals = []
    for wrist in (P["left_wrist"], P["right_wrist"]):
        if pose.visible(wrist, vis_thr):
            open_vals.append(abs(float(px[wrist][0]) - mid[0]) / sw)
    openness = sum(open_vals) / len(open_vals) if open_vals else None

    return BodyFeatures(
        visible=visible,
        shoulder_width_px=round(sw, 1),
        shoulder_tilt_deg=round(tilt, 1),
        head_lateral=round(head_lateral, 3),
        head_height_ratio=round(head_height, 3),
        openness=None if openness is None else round(openness, 3),
    )


def _label(uprightness: float, openness: float, energy: float, lean: float) -> str:
    if energy > 0.6:
        return "Restless / fidgety"
    if uprightness < 0.35:
        return "Slumped / low energy"
    if openness > 0.6 and uprightness > 0.55:
        return "Upright & open"
    if abs(lean) > 0.4:
        return "Leaning " + ("right" if lean > 0 else "left")
    if uprightness > 0.55:
        return "Upright"
    return "Neutral posture"


class PostureEstimator:
    """Stateful posture estimator: feed a PoseResult per frame, get a PostureState.

    Tracks movement energy (frame-to-frame motion of head + shoulders) and
    smooths the scalar features with an EMA so cues don't jitter.
    """

    def __init__(self, smoothing: float = 0.3, vis_thr: float = 0.5) -> None:
        self.smoothing = smoothing
        self.vis_thr = vis_thr
        self.baseline: Optional[Dict[str, float]] = None
        self.last_features: Optional[BodyFeatures] = None
        self._ema: Optional[Dict[str, float]] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._energy = 0.0

    def reset(self) -> None:
        self._ema = None
        self._prev_pts = None
        self._energy = 0.0

    def set_baseline(self, baseline: Optional[Dict[str, float]]) -> None:
        """Install an upright-posture baseline (from calibration). None clears it."""
        self.baseline = baseline or None

    def update(self, pose: Optional[PoseResult]) -> PostureState:
        if pose is None:
            self.last_features = None
            return PostureState("—", 0.0, 0.0, 0.0, 0.0, 0.0, reliability=0.0)

        f = compute_body_features(pose, self.vis_thr)
        self.last_features = f
        if not f.visible:
            return PostureState("Body not visible", 0.0, 0.0, 0.0, 0.0,
                                f.shoulder_tilt_deg, reliability=0.0)

        # Movement energy: mean displacement of nose + shoulders / shoulder width.
        key = [P["nose"], P["left_shoulder"], P["right_shoulder"]]
        pts = pose.landmarks_px[key].astype(np.float64)
        if self._prev_pts is not None and f.shoulder_width_px > 1:
            disp = float(np.mean(np.linalg.norm(pts - self._prev_pts, axis=1)))
            self._energy = 0.8 * self._energy + 0.2 * (disp / f.shoulder_width_px)
        self._prev_pts = pts

        prev_open = (self._ema or {}).get("open", 0.4)
        cur = {
            "tilt": f.shoulder_tilt_deg,
            "lateral": f.head_lateral,
            "height": f.head_height_ratio,
            "open": f.openness if f.openness is not None else prev_open,
        }
        if self._ema is None:
            self._ema = cur
        else:
            a = self.smoothing
            self._ema = {k: a * cur[k] + (1 - a) * self._ema[k] for k in cur}
        e = self._ema

        # With a calibrated upright baseline, measure relative to *this* person's
        # rest pose (framing-robust); otherwise fall back to absolute heuristics.
        base = self.baseline
        if base and base.get("head_height_ratio", 0) > 1e-6:
            ratio = e["height"] / base["head_height_ratio"]
            uprightness = _clamp((ratio - 0.65) / (1.0 - 0.65), 0.0, 1.0)
            base_open = base.get("openness", 0.3)
            openness = _clamp(0.4 + (e["open"] - base_open) / 0.5, 0.0, 1.0)
        else:
            uprightness = _clamp((e["height"] - 0.3) / (1.0 - 0.3), 0.0, 1.0)
            openness = _clamp((e["open"] - 0.2) / (0.9 - 0.2), 0.0, 1.0)
        if abs(e["tilt"]) > 8:  # strong shoulder tilt also signals non-upright
            uprightness *= _clamp(1 - (abs(e["tilt"]) - 8) / 40.0, 0.0, 1.0)
        energy = _clamp(self._energy / 0.06, 0.0, 1.0)
        lean = _clamp(e["lateral"] / 0.4, -1.0, 1.0)

        return PostureState(
            label=_label(uprightness, openness, energy, lean),
            uprightness=uprightness,
            openness=openness,
            energy=energy,
            lean=lean,
            tilt_deg=e["tilt"],
            reliability=1.0,
        )
