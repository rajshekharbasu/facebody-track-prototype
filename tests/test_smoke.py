"""Smoke tests: verify the package imports and the detector runs on a frame.

These do not need a webcam. They confirm the FaceLandmarker graph initializes
and that processing a synthetic frame returns the expected structure. Run with:

    .venv/bin/python -m pytest -q        # if pytest is installed
    .venv/bin/python tests/test_smoke.py # plain run, no pytest needed
"""

from __future__ import annotations

import sys

sys.path.insert(0, "src")

import math

import numpy as np

from emotion_tracker.body import PoseLandmarkerDetector, PostureEstimator
from emotion_tracker.body.features import PostureState
from emotion_tracker.body.pose import PoseResult
from emotion_tracker.config import BodyConfig, FaceConfig
from emotion_tracker.emotion import Calibrator, EmotionEstimator, apply_baseline
from emotion_tracker.emotion.rules import EMOTIONS, EmotionResult
from emotion_tracker.face import DetectionResult, FaceLandmarkerDetector
from emotion_tracker.face.features import head_pose_from_transform
from emotion_tracker.fusion import FusionEstimator


def test_imports_and_detector_init():
    with FaceLandmarkerDetector(FaceConfig(num_faces=1)) as det:
        assert det is not None


def test_process_blank_frame_returns_no_faces():
    """A blank frame has no face; we should get a well-formed empty result."""
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with FaceLandmarkerDetector(FaceConfig()) as det:
        result = det.process(blank)
    assert isinstance(result, DetectionResult)
    assert result.num_faces == 0
    assert result.faces == []


def test_landmark_and_blendshape_shape_contract():
    """When a face is detected, shapes are (478, 3)/(478, 2) and blendshapes exist.

    On a blank frame no face is found, so we only assert the contract holds
    *when* faces exist (and that timestamps stay monotonic across calls).
    """
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with FaceLandmarkerDetector(FaceConfig(output_blendshapes=True)) as det:
        det.process(blank)
        result = det.process(blank)  # second call exercises timestamp monotonicity
    for face in result.faces:
        assert face.landmarks_norm.shape == (478, 3)
        assert face.landmarks_px.shape == (478, 2)
        assert len(face.blendshapes) == 52


def test_head_pose_recovers_known_yaw():
    deg = 25.0
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    t = np.eye(4, dtype=np.float32)
    t[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    yaw, pitch, roll = head_pose_from_transform(t)
    assert abs(yaw - deg) < 1.0
    assert abs(pitch) < 1.0 and abs(roll) < 1.0


def test_calibration_zeroes_resting_expression():
    resting = {"mouthSmileLeft": 0.4, "mouthSmileRight": 0.4}
    cal = Calibrator(target_frames=3)
    cal.start()
    done = False
    for _ in range(3):
        done = cal.add(resting)
    assert done and cal.baseline is not None
    calibrated = apply_baseline(resting, cal.baseline)
    assert all(v < 1e-6 for v in calibrated.values())


def test_quality_gating_dampens_unreliable_frames():
    """A low-quality frame should move the estimate far less than a high-quality one."""
    smile = {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.9}
    low, high = EmotionEstimator(), EmotionEstimator()
    for _ in range(8):
        low.update({}, quality=1.0)
        high.update({}, quality=1.0)
    happy_low = low.update(smile, quality=0.2).scores["happy"]
    happy_high = high.update(smile, quality=1.0).scores["happy"]
    assert happy_high > happy_low


def test_pose_detector_init_and_blank_frame():
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with PoseLandmarkerDetector(BodyConfig()) as det:
        result = det.process(blank)
    assert result.num_poses == 0


def test_posture_estimator_reads_upright_body():
    px = np.zeros((33, 2), dtype=np.int32)
    vis = np.ones((33,), dtype=np.float32)
    px[12] = (220, 300)   # right shoulder
    px[11] = (420, 300)   # left shoulder  (shoulder width 200, level)
    px[0] = (320, 150)    # nose, centered and well above the shoulders
    pose = PoseResult(landmarks_norm=np.zeros((33, 3), np.float32),
                      landmarks_px=px, visibility=vis)
    st = PostureEstimator().update(pose)
    assert st.reliability == 1.0
    assert st.uprightness > 0.5
    assert abs(st.lean) < 0.2  # centered head


def test_posture_estimator_no_pose_is_low_reliability():
    assert PostureEstimator().update(None).reliability == 0.0


def _emotion(label, conf=0.8, rel=1.0):
    scores = {e: (conf if e == label else (1 - conf) / 6) for e in EMOTIONS}
    return EmotionResult(label=label, confidence=conf, scores=scores, reliability=rel)


def test_fusion_happy_open_is_positive_and_engaged():
    posture = PostureState("x", 0.8, 0.7, 0.4, 0.0, 0.0, reliability=1.0)
    f = FusionEstimator(smoothing=1.0).update(_emotion("happy"), posture)
    assert f.valence > 0.3
    assert f.engagement > 0.5


def test_fusion_sad_slumped_is_negative():
    posture = PostureState("x", 0.2, 0.2, 0.05, 0.0, 0.0, reliability=1.0)
    f = FusionEstimator(smoothing=1.0).update(_emotion("sad"), posture)
    assert f.valence < -0.2


def test_fusion_tolerates_missing_modalities():
    f = FusionEstimator(smoothing=1.0).update(None, None)
    assert -1.0 <= f.valence <= 1.0 and 0.0 <= f.engagement <= 1.0


if __name__ == "__main__":
    test_imports_and_detector_init()
    test_process_blank_frame_returns_no_faces()
    test_landmark_and_blendshape_shape_contract()
    test_head_pose_recovers_known_yaw()
    test_calibration_zeroes_resting_expression()
    test_quality_gating_dampens_unreliable_frames()
    test_pose_detector_init_and_blank_frame()
    test_posture_estimator_reads_upright_body()
    test_posture_estimator_no_pose_is_low_reliability()
    test_fusion_happy_open_is_positive_and_engaged()
    test_fusion_sad_slumped_is_negative()
    test_fusion_tolerates_missing_modalities()
    print("All smoke tests passed.")
