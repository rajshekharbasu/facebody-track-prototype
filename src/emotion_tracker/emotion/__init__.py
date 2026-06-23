"""Emotion estimation subpackage (Phase 3 — rule-based v0)."""

from .calibration import Calibrator, apply_baseline, load_baseline, save_baseline
from .rules import (
    EMOTION_COLOR,
    EMOTION_EMOJI,
    EMOTIONS,
    EmotionEstimator,
    EmotionResult,
)

__all__ = [
    "EMOTION_COLOR",
    "EMOTION_EMOJI",
    "EMOTIONS",
    "EmotionEstimator",
    "EmotionResult",
    "Calibrator",
    "apply_baseline",
    "load_baseline",
    "save_baseline",
]
