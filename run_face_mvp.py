#!/usr/bin/env python3
"""Face Landmark MVP — Phase 1 of the emotion tracker.

Opens a webcam (or a video file), detects 478 facial landmarks + 52 expression
blendshapes with MediaPipe FaceLandmarker, and overlays them live. This is the
foundation the emotion pipeline builds on (see PLAN.md).

Run:
    python run_face_mvp.py                 # default webcam
    python run_face_mvp.py --source 1      # a different camera index
    python run_face_mvp.py --source clip.mp4
    python run_face_mvp.py --max-faces 2 --no-blendshapes

Controls:
    q / ESC  quit
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import ExitStack

import cv2

# Allow running directly from the repo root without installing the package.
sys.path.insert(0, "src")

from emotion_tracker.body import (
    POSE_CONNECTIONS, PoseLandmarkerDetector, PostureEstimator,
)
from emotion_tracker.capture import VideoSource
from emotion_tracker.config import AppConfig
from emotion_tracker.emotion import (
    Calibrator, EmotionEstimator, load_baseline, save_baseline,
)
from emotion_tracker.face import FaceLandmarkerDetector, compute_features
from emotion_tracker.fusion import FusionEstimator
from emotion_tracker.viz import draw_face_points, draw_hud, draw_pose


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Face Landmark MVP for the emotion tracker.")
    p.add_argument("--source", default="0",
                   help="Camera index (e.g. 0) or path to a video file. Default: 0")
    p.add_argument("--max-faces", type=int, default=1, help="Max faces to track.")
    p.add_argument("--width", type=int, default=1280, help="Capture width (webcam).")
    p.add_argument("--height", type=int, default=720, help="Capture height (webcam).")
    p.add_argument("--point-radius", type=int, default=1, help="Landmark dot radius.")
    p.add_argument("--no-blendshapes", action="store_true",
                   help="Hide the expression coefficients in the HUD.")
    p.add_argument("--no-body", action="store_true",
                   help="Disable body/pose tracking (face only).")
    p.add_argument("--no-flip", action="store_true", help="Do not mirror the webcam.")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    cfg.capture.frame_width = args.width
    cfg.capture.frame_height = args.height
    cfg.capture.flip_horizontal = not args.no_flip
    cfg.face.num_faces = args.max_faces
    cfg.body.enabled = not args.no_body
    cfg.display.point_radius = args.point_radius
    cfg.display.show_blendshapes = not args.no_blendshapes
    return cfg


def resolve_source(raw: str):
    """A bare integer string means a camera index; anything else is a file path."""
    return int(raw) if raw.isdigit() else raw


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    source = resolve_source(args.source)

    # Exponential-moving-average FPS for a smooth readout.
    fps = 0.0
    last = time.perf_counter()

    estimator = EmotionEstimator(
        smoothing=cfg.emotion.smoothing, hysteresis=cfg.emotion.hysteresis)
    estimator.set_baseline(load_baseline(cfg.emotion.baseline_path))
    calibrator = Calibrator(target_frames=cfg.emotion.calibration_frames)
    posture_est = PostureEstimator(vis_thr=cfg.body.visibility_threshold)
    posture_est.set_baseline(load_baseline(cfg.body.baseline_path))
    posture_calibrator = Calibrator(target_frames=cfg.emotion.calibration_frames)
    fusion = FusionEstimator()
    try:
        with ExitStack() as stack:
            src = stack.enter_context(VideoSource(source, cfg.capture))
            detector = stack.enter_context(FaceLandmarkerDetector(cfg.face))
            pose_det = (stack.enter_context(PoseLandmarkerDetector(cfg.body))
                        if cfg.body.enabled else None)
            for frame in src.frames():
                h, w = frame.shape[:2]
                result = detector.process(frame)
                pose_result = pose_det.process(frame) if pose_det else None

                draw_face_points(frame, result.faces, cfg.display)
                if pose_result is not None:
                    draw_pose(frame, pose_result.poses, POSE_CONNECTIONS,
                              cfg.body.visibility_threshold)

                emotion, extra = None, []
                if result.faces:
                    face = result.faces[0]
                    feats = compute_features(face, (w, h))
                    if calibrator.add(face.blendshapes):
                        estimator.set_baseline(calibrator.baseline)
                        save_baseline(cfg.emotion.baseline_path, calibrator.baseline)
                    emotion = estimator.update(face.blendshapes, quality=feats.quality)
                    extra = [
                        f"yaw {feats.yaw:+.0f}  rel {feats.quality:0.0%}"
                        if feats.yaw is not None else f"rel {feats.quality:0.0%}",
                        (f"calibrating... {calibrator.progress:0.0%}" if calibrator.active
                         else ("calibrated" if calibrator.baseline or estimator.baseline
                               else "press 'c' to calibrate")),
                    ]

                posture = None
                if cfg.body.enabled:
                    first_pose = (pose_result.poses[0]
                                  if pose_result and pose_result.poses else None)
                    posture = posture_est.update(first_pose)
                    if (posture_calibrator.active and posture.reliability > 0
                            and posture_est.last_features is not None):
                        lf = posture_est.last_features
                        if posture_calibrator.add({
                            "head_height_ratio": lf.head_height_ratio,
                            "openness": lf.openness if lf.openness is not None else 0.3,
                        }):
                            posture_est.set_baseline(posture_calibrator.baseline)
                            save_baseline(cfg.body.baseline_path, posture_calibrator.baseline)
                    extra.append(f"posture: {posture.label}" + (
                        f" (cal {posture_calibrator.progress:0.0%})"
                        if posture_calibrator.active else ""))

                fused = None
                if emotion is not None or (posture is not None and posture.reliability > 0):
                    fused = fusion.update(emotion, posture)
                    extra.append(f"{fused.label}  V{fused.valence:+.1f} "
                                 f"A{fused.arousal:+.1f} E{fused.engagement:0.0%}")

                now = time.perf_counter()
                dt = now - last
                last = now
                if dt > 0:
                    inst = 1.0 / dt
                    fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst

                if cfg.display.show_hud:
                    draw_hud(frame, fps=fps, faces=result.faces,
                             display=cfg.display, emotion=emotion, extra_lines=extra)

                cv2.imshow(cfg.display.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or ESC
                    break
                if key == ord("c"):
                    calibrator.start()
                if key == ord("p"):
                    posture_calibrator.start()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
