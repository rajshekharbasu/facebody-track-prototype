"""Rule-based emotion estimation from MediaPipe blendshapes (Phase 3, v0).

MediaPipe's 52 blendshapes map closely to facial action units (the muscle
movements used in FACS). This module scores each of the six basic emotions plus
neutral from those activations, turns the scores into a probability
distribution, and smooths it over time so the label doesn't flicker.

This is intentionally transparent (no training data needed) and serves as the
baseline the ML classifier in PLAN.md Phase 3 v1 will be measured against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

from .calibration import apply_baseline

EMOTIONS = [
    "neutral", "happy", "sad", "angry", "surprised", "fearful", "disgusted",
]

EMOTION_EMOJI = {
    "neutral": "😐", "happy": "😊", "sad": "😢", "angry": "😠",
    "surprised": "😮", "fearful": "😨", "disgusted": "🤢",
}

# Accent colors used by the web dashboard (kept here so face + body UIs agree).
EMOTION_COLOR = {
    "neutral": "#9ca3af", "happy": "#34d399", "sad": "#60a5fa",
    "angry": "#f87171", "surprised": "#fbbf24", "fearful": "#a78bfa",
    "disgusted": "#84cc16",
}

# Each emotion is a weighted combination of blendshapes. Weights are relative;
# the score is normalized by the sum of weights so emotions with more
# contributing shapes don't dominate. Names are MediaPipe/ARKit blendshapes.
_RULES: Dict[str, Dict[str, float]] = {
    "happy": {
        "mouthSmileLeft": 1.0, "mouthSmileRight": 1.0,
        "cheekSquintLeft": 0.4, "cheekSquintRight": 0.4,  # Duchenne marker
        "mouthDimpleLeft": 0.2, "mouthDimpleRight": 0.2,
    },
    "sad": {
        "mouthFrownLeft": 1.0, "mouthFrownRight": 1.0,
        "browInnerUp": 0.7,
        "mouthLowerDownLeft": 0.2, "mouthLowerDownRight": 0.2,
    },
    "angry": {
        "browDownLeft": 1.0, "browDownRight": 1.0,
        "mouthPressLeft": 0.4, "mouthPressRight": 0.4,
        "eyeSquintLeft": 0.3, "eyeSquintRight": 0.3,
        "noseSneerLeft": 0.2, "noseSneerRight": 0.2,
    },
    "surprised": {
        "jawOpen": 1.0,
        "browInnerUp": 0.6,
        "browOuterUpLeft": 0.5, "browOuterUpRight": 0.5,
        "eyeWideLeft": 0.6, "eyeWideRight": 0.6,
    },
    "fearful": {
        "eyeWideLeft": 0.8, "eyeWideRight": 0.8,
        "browInnerUp": 0.8,
        "jawOpen": 0.4,
        "mouthStretchLeft": 0.5, "mouthStretchRight": 0.5,
    },
    "disgusted": {
        "noseSneerLeft": 1.0, "noseSneerRight": 1.0,
        "mouthUpperUpLeft": 0.6, "mouthUpperUpRight": 0.6,
        "browDownLeft": 0.3, "browDownRight": 0.3,
    },
}

# Constant score for "neutral": when no emotion clears this, neutral wins.
_NEUTRAL_BASELINE = 0.40
# Softmax temperature: lower = more decisive distribution.
_TEMPERATURE = 0.15


@dataclass
class EmotionResult:
    """Smoothed emotion estimate for one frame."""

    label: str
    confidence: float                 # probability of the winning label, [0, 1]
    scores: Dict[str, float]          # full distribution over EMOTIONS, sums to 1
    reliability: float = 1.0          # frame quality used for gating, [0, 1]

    @property
    def emoji(self) -> str:
        return EMOTION_EMOJI[self.label]

    @property
    def color(self) -> str:
        return EMOTION_COLOR[self.label]

    def ranked(self) -> List[tuple[str, float]]:
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)


def _softmax(values: Dict[str, float], temperature: float) -> Dict[str, float]:
    m = max(values.values())
    exps = {k: math.exp((v - m) / temperature) for k, v in values.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}


class EmotionEstimator:
    """Stateful estimator: feed blendshapes per frame, get a smoothed emotion.

    Smoothing is an exponential moving average over the probability
    distribution, which removes per-frame jitter without much lag.
    """

    def __init__(self, smoothing: float = 0.35, hysteresis: float = 0.08) -> None:
        # smoothing = weight of the *new* frame (higher = more responsive).
        self.smoothing = smoothing
        # A new label must beat the current one by this margin before we switch,
        # which stops the label flickering between near-ties.
        self.hysteresis = hysteresis
        self.baseline: Optional[Dict[str, float]] = None
        self._smoothed: Dict[str, float] | None = None
        self._label: str = "neutral"

    def reset(self) -> None:
        self._smoothed = None
        self._label = "neutral"

    def set_baseline(self, baseline: Optional[Dict[str, float]]) -> None:
        """Install a per-user neutral baseline (from calibration). None clears it."""
        self.baseline = baseline or None

    def update(self, blendshapes: Dict[str, float], quality: float = 1.0) -> EmotionResult:
        """Score blendshapes -> probabilities -> gated, EMA-smoothed EmotionResult.

        `quality` in [0, 1] (typically face quality from head pose + size) gates
        how much this frame moves the estimate: unreliable frames barely update
        it, so a turned-away head can't produce a confident wrong reading.
        """
        calibrated = apply_baseline(blendshapes, self.baseline)

        raw: Dict[str, float] = {"neutral": _NEUTRAL_BASELINE}
        for emotion, weights in _RULES.items():
            total_w = sum(weights.values())
            score = sum(w * calibrated.get(name, 0.0) for name, w in weights.items())
            raw[emotion] = score / total_w if total_w else 0.0

        probs = _softmax(raw, _TEMPERATURE)

        if self._smoothed is None:
            self._smoothed = probs
        else:
            a = self.smoothing * max(0.15, quality)  # gate update by frame quality
            self._smoothed = {
                k: a * probs[k] + (1 - a) * self._smoothed[k] for k in probs
            }

        # Label hysteresis: only switch when the leader clears the current by a margin.
        leader = max(self._smoothed, key=self._smoothed.get)
        if (leader != self._label
                and self._smoothed[leader] - self._smoothed[self._label] >= self.hysteresis):
            self._label = leader

        return EmotionResult(
            label=self._label,
            confidence=self._smoothed[self._label],
            scores=dict(self._smoothed),
            reliability=round(max(0.0, min(1.0, quality)), 3),
        )
