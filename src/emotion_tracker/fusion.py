"""Multimodal fusion: combine face emotion + body posture into one read (Phase 5).

Face and body each carry partial information. Faces are great for *valence*
(is the expression positive or negative); bodies add *arousal/energy* and
*engagement* (movement, openness, upright vs. slumped). We project both onto the
classic affect circumplex:

    valence    negative  <--->  positive
    arousal    calm      <--->  excited/activated
    engagement disengaged <---> engaged

Fusion is reliability-weighted (a turned-away face or an out-of-frame body
contributes less) and smoothed over time. Outputs are *signals*, not clinical
readings — see the ethics note in PLAN.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

from .emotion.rules import EmotionResult

# Circumplex coordinates (valence, arousal) per emotion, each in [-1, 1].
EMOTION_VA: Dict[str, tuple[float, float]] = {
    "neutral": (0.0, 0.0),
    "happy": (0.8, 0.5),
    "sad": (-0.6, -0.4),
    "angry": (-0.5, 0.6),
    "surprised": (0.2, 0.8),
    "fearful": (-0.6, 0.7),
    "disgusted": (-0.6, 0.2),
}


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


@dataclass
class FusedState:
    """Smoothed, fused affect read."""

    label: str
    valence: float       # [-1, 1] negative .. positive
    arousal: float       # [-1, 1] calm .. excited
    engagement: float    # [0, 1]  disengaged .. engaged
    reliability: float   # [0, 1]  how much signal backed this read

    def as_dict(self) -> Dict[str, object]:
        d = asdict(self)
        for k in ("valence", "arousal", "engagement", "reliability"):
            d[k] = round(float(d[k]), 3)
        return d


def _emotion_va(emotion: EmotionResult) -> tuple[float, float]:
    """Valence/arousal as the distribution-weighted average over emotions."""
    v = sum(score * EMOTION_VA[name][0] for name, score in emotion.scores.items())
    a = sum(score * EMOTION_VA[name][1] for name, score in emotion.scores.items())
    return v, a


def _label(valence: float, arousal: float, engagement: float) -> str:
    if engagement < 0.3:
        return "Disengaged"
    if valence >= 0.15 and arousal >= 0.15:
        return "Excited / positive"
    if valence >= 0.15:
        return "Calm / positive"
    if valence <= -0.15 and arousal >= 0.15:
        return "Tense / negative"
    if valence <= -0.15:
        return "Low / withdrawn"
    return "Neutral / engaged"


class FusionEstimator:
    """Stateful fusion of face emotion + body posture into a FusedState."""

    def __init__(self, smoothing: float = 0.3) -> None:
        self.smoothing = smoothing
        self._ema: Optional[Dict[str, float]] = None

    def reset(self) -> None:
        self._ema = None

    def update(self, emotion: Optional[EmotionResult], posture) -> FusedState:
        face_w = emotion.reliability if emotion is not None else 0.0
        body_w = posture.reliability if (posture is not None) else 0.0

        # Face → valence/arousal (down-weighted by its reliability).
        fv, fa = _emotion_va(emotion) if emotion is not None else (0.0, 0.0)

        # Body nudges: open+upright posture is mildly positive; movement is arousing.
        if body_w > 0:
            body_val = (posture.openness - 0.5) * 0.3 + (posture.uprightness - 0.5) * 0.3
            body_aro = (posture.energy - 0.3) * 0.9
        else:
            body_val = body_aro = 0.0

        valence = _clamp(face_w * fv + body_w * body_val)
        arousal = _clamp(face_w * fa + body_w * body_aro)

        # Engagement: average of available cues (upright + open body, facing face).
        num = den = 0.0
        if body_w > 0:
            num += 0.4 * posture.uprightness + 0.3 * posture.openness
            den += 0.7
        if face_w > 0:
            num += 0.3 * face_w   # face reliability ~ facing the camera
            den += 0.3
        engagement = _clamp(num / den, 0.0, 1.0) if den > 0 else 0.0

        cur = {"valence": valence, "arousal": arousal, "engagement": engagement}
        if self._ema is None:
            self._ema = cur
        else:
            a = self.smoothing
            self._ema = {k: a * cur[k] + (1 - a) * self._ema[k] for k in cur}
        e = self._ema

        return FusedState(
            label=_label(e["valence"], e["arousal"], e["engagement"]),
            valence=e["valence"],
            arousal=e["arousal"],
            engagement=e["engagement"],
            reliability=round(max(face_w, body_w), 3),
        )
