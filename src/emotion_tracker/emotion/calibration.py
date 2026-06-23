"""Per-user neutral calibration.

Everyone's face rests differently — some people have a faint resting smile,
slightly lowered brows, or asymmetric lips. Those resting activations bias the
emotion estimate. Calibration records a short "neutral face" baseline and
subtracts it, so a relaxed face reads as neutral and expressions are measured
relative to *that person's* rest state. This is the single biggest accuracy win
for cross-person use.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional


def apply_baseline(blendshapes: Dict[str, float],
                   baseline: Optional[Dict[str, float]]) -> Dict[str, float]:
    """Subtract the neutral baseline and rescale to keep full [0, 1] range.

    calibrated = clamp((value - baseline) / (1 - baseline), 0, 1)

    so going from the resting value up to 1.0 maps to 0..1.
    """
    if not baseline:
        return blendshapes
    out: Dict[str, float] = {}
    for name, value in blendshapes.items():
        b = baseline.get(name, 0.0)
        denom = max(1e-3, 1.0 - b)
        out[name] = min(1.0, max(0.0, (value - b) / denom))
    return out


def save_baseline(path: str, baseline: Dict[str, float]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(baseline, fh, indent=2, sort_keys=True)


def load_baseline(path: str) -> Optional[Dict[str, float]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return {k: float(v) for k, v in data.items()} or None
    except (json.JSONDecodeError, ValueError, OSError):
        return None


class Calibrator:
    """Collects neutral-face blendshape samples and averages them into a baseline.

    Drive it from the capture loop:
        cal.start()
        # each frame with a face:
        if cal.add(face.blendshapes):   # returns True on the frame it completes
            estimator.set_baseline(cal.baseline)
    """

    def __init__(self, target_frames: int = 45) -> None:
        self.target_frames = target_frames
        self._samples: List[Dict[str, float]] = []
        self.active: bool = False
        self.baseline: Optional[Dict[str, float]] = None

    def start(self) -> None:
        self._samples = []
        self.active = True

    def cancel(self) -> None:
        self._samples = []
        self.active = False

    def add(self, blendshapes: Dict[str, float]) -> bool:
        """Record one sample. Returns True on the frame that completes the capture."""
        if not self.active:
            return False
        self._samples.append(dict(blendshapes))
        if len(self._samples) >= self.target_frames:
            self.baseline = self._average()
            self.active = False
            return True
        return False

    def _average(self) -> Dict[str, float]:
        keys = set().union(*self._samples) if self._samples else set()
        n = len(self._samples)
        return {k: sum(s.get(k, 0.0) for s in self._samples) / n for k in keys}

    @property
    def progress(self) -> float:
        if not self.active:
            return 1.0 if self.baseline else 0.0
        return min(1.0, len(self._samples) / self.target_frames)

    def state(self) -> Dict[str, object]:
        return {
            "active": self.active,
            "progress": round(self.progress, 2),
            "calibrated": self.baseline is not None,
        }
