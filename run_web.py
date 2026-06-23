#!/usr/bin/env python3
"""Web viewer for the emotion tracker — see the output in your browser.

Captures the webcam (or a video file), runs the face-landmark + emotion
pipeline, and serves:
  * /            a polished dashboard (web/index.html)
  * /video_feed  the annotated video as an MJPEG stream (landmarks only)
  * /state       the current emotion + stats as JSON (the dashboard polls this)

Run:
    python run_web.py                      # webcam 0, http://127.0.0.1:8000
    python run_web.py --source 1
    python run_web.py --source clip.mp4
    python run_web.py --port 5000 --host 0.0.0.0

Notes:
    * Capture happens on the *server* (this machine), so macOS will prompt the
      terminal/IDE for camera permission on first run. The browser only displays.
    * A single background thread owns the camera + detector; HTTP clients read
      the latest annotated frame and state, so refreshing or opening multiple
      tabs is safe.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from contextlib import ExitStack

import cv2
import numpy as np
from flask import Flask, Response, jsonify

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
from emotion_tracker.session import SessionLogger
from emotion_tracker.viz import draw_face_points, draw_pose

_INDEX_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "index.html")


class FrameProducer:
    """Owns the camera + detector + emotion estimator on one background thread
    and publishes the latest annotated JPEG and state for HTTP clients."""

    def __init__(self, source, cfg: AppConfig) -> None:
        self.source = source
        self.cfg = cfg
        self._estimator = EmotionEstimator(
            smoothing=cfg.emotion.smoothing, hysteresis=cfg.emotion.hysteresis,
        )
        # Load a previously saved neutral baseline so calibration persists.
        self._estimator.set_baseline(load_baseline(cfg.emotion.baseline_path))
        self._calibrator = Calibrator(target_frames=cfg.emotion.calibration_frames)
        self._posture = PostureEstimator(vis_thr=cfg.body.visibility_threshold)
        self._posture.set_baseline(load_baseline(cfg.body.baseline_path))
        self._posture_calibrator = Calibrator(target_frames=cfg.emotion.calibration_frames)
        self._fusion = FusionEstimator()
        self._logger = SessionLogger()
        self._lock = threading.Lock()
        self._latest_jpeg: bytes | None = None
        self._latest_state: dict = {"ok": False, "face": False, "fps": 0.0}
        self._thread: threading.Thread | None = None
        self._running = False
        self.error: str | None = None

    def start_calibration(self) -> None:
        """Begin capturing a neutral-face baseline over the next ~1.5s of frames."""
        self._calibrator.start()

    def start_posture_calibration(self) -> None:
        """Begin capturing an upright-posture baseline (sit upright, hold still)."""
        self._posture_calibrator.start()

    def toggle_recording(self) -> bool:
        """Start/stop session logging; returns the new recording state."""
        return self._logger.toggle()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _publish_jpeg(self, frame) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._lock:
                self._latest_jpeg = buf.tobytes()

    def _publish_state(self, state: dict) -> None:
        with self._lock:
            self._latest_state = state

    def _publish_error(self, message: str) -> None:
        self.error = message
        self._publish_state({"ok": False, "error": message, "face": False, "fps": 0.0})
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(img, "Camera / source error:", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        words, line, y = message.split(), "", 90
        for w in words:
            if len(line) + len(w) > 52:
                cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)
                y, line = y + 24, ""
            line += w + " "
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)
        self._publish_jpeg(img)

    def _run(self) -> None:
        fps, last = 0.0, time.perf_counter()
        try:
            with ExitStack() as stack:
                src = stack.enter_context(VideoSource(self.source, self.cfg.capture))
                detector = stack.enter_context(FaceLandmarkerDetector(self.cfg.face))
                pose_det = (stack.enter_context(PoseLandmarkerDetector(self.cfg.body))
                            if self.cfg.body.enabled else None)
                for frame in src.frames():
                    if not self._running:
                        break
                    h, w = frame.shape[:2]
                    result = detector.process(frame)
                    pose_result = pose_det.process(frame) if pose_det else None

                    draw_face_points(frame, result.faces, self.cfg.display)
                    if pose_result is not None:
                        draw_pose(frame, pose_result.poses, POSE_CONNECTIONS,
                                  self.cfg.body.visibility_threshold)

                    now = time.perf_counter()
                    dt, last = now - last, now
                    if dt > 0:
                        inst = 1.0 / dt
                        fps = inst if fps == 0.0 else 0.9 * fps + 0.1 * inst

                    self._publish_jpeg(frame)
                    self._publish_state(self._build_state(result, pose_result, fps, (w, h)))
        except Exception as exc:  # noqa: BLE001 - surface it in the browser
            self._publish_error(str(exc))
        finally:
            self._running = False

    def _build_state(self, result, pose_result, fps: float, frame_size) -> dict:
        state: dict = {
            "ok": True, "fps": round(fps, 1), "num_faces": result.num_faces,
            "calibration": self._calibrator.state(),
            "recording": self._logger.state(),
        }

        # --- Body posture (independent of the face; update before the face block).
        posture = None
        if self.cfg.body.enabled:
            first_pose = pose_result.poses[0] if pose_result and pose_result.poses else None
            posture = self._posture.update(first_pose)

            if (self._posture_calibrator.active and posture.reliability > 0
                    and self._posture.last_features is not None):
                lf = self._posture.last_features
                sample = {
                    "head_height_ratio": lf.head_height_ratio,
                    "openness": lf.openness if lf.openness is not None else 0.3,
                }
                if self._posture_calibrator.add(sample):
                    self._posture.set_baseline(self._posture_calibrator.baseline)
                    save_baseline(self.cfg.body.baseline_path,
                                  self._posture_calibrator.baseline)

            state["body"] = {"detected": first_pose is not None, **posture.as_dict()}
            state["posture_calibration"] = self._posture_calibrator.state()

        # --- Face + emotion.
        emotion = None
        if result.faces:
            face = result.faces[0]
            features = compute_features(face, frame_size)

            if self._calibrator.add(face.blendshapes):  # True on completing frame
                self._estimator.set_baseline(self._calibrator.baseline)
                save_baseline(self.cfg.emotion.baseline_path, self._calibrator.baseline)
                state["calibration"] = self._calibrator.state()

            emotion = self._estimator.update(face.blendshapes, quality=features.quality)
            state["face"] = True
            state["emotion"] = {
                "label": emotion.label,
                "confidence": round(emotion.confidence, 3),
                "reliability": emotion.reliability,
                "emoji": emotion.emoji,
                "color": emotion.color,
                "scores": {k: round(v, 3) for k, v in emotion.scores.items()},
            }
            state["signals"] = {
                "yaw": features.yaw, "pitch": features.pitch, "roll": features.roll,
                "eye_openness": features.ear, "mouth_open": features.mar,
                "quality": features.quality,
            }
            state["expressions"] = [
                [name, round(score, 3)] for name, score in face.top_blendshapes(6)
            ]
        else:
            state["face"] = False

        # --- Fusion (face emotion + body posture -> valence/arousal/engagement).
        if emotion is not None or (posture is not None and posture.reliability > 0):
            fused = self._fusion.update(emotion, posture)
            state["fused"] = fused.as_dict()
            if self._logger.recording:
                self._log_row(state, emotion, fused, posture)

        return state

    def _log_row(self, state, emotion, fused, posture) -> None:
        self._logger.log({
            "emotion": emotion.label if emotion else None,
            "confidence": round(emotion.confidence, 3) if emotion else None,
            "valence": fused.valence, "arousal": fused.arousal,
            "engagement": fused.engagement, "fused_label": fused.label,
            "posture": posture.label if posture else None,
            "uprightness": round(posture.uprightness, 3) if posture else None,
            "energy": round(posture.energy, 3) if posture else None,
        })

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._latest_jpeg

    def latest_state(self) -> dict:
        with self._lock:
            return dict(self._latest_state)


def create_app(producer: FrameProducer) -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index():
        with open(_INDEX_HTML, "r", encoding="utf-8") as fh:
            return fh.read()

    @app.route("/state")
    def state():
        producer.start()  # idempotent
        return jsonify(producer.latest_state())

    @app.route("/calibrate", methods=["POST"])
    def calibrate():
        producer.start()  # ensure capture is running
        producer.start_calibration()
        return jsonify({"ok": True})

    @app.route("/calibrate_posture", methods=["POST"])
    def calibrate_posture():
        producer.start()
        producer.start_posture_calibration()
        return jsonify({"ok": True})

    @app.route("/record", methods=["POST"])
    def record():
        producer.start()
        return jsonify({"ok": True, "recording": producer.toggle_recording()})

    @app.route("/video_feed")
    def video_feed():
        producer.start()  # idempotent; starts capture on first view

        def gen():
            boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
            while True:
                jpeg = producer.latest_jpeg()
                if jpeg is None:
                    time.sleep(0.03)
                    continue
                yield boundary + jpeg + b"\r\n"
                time.sleep(1 / 30)  # cap the stream at ~30 fps

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Browser viewer for the emotion tracker.")
    p.add_argument("--source", default="0",
                   help="Camera index (e.g. 0) or path to a video file. Default: 0")
    p.add_argument("--host", default="127.0.0.1", help="Bind host. Default: 127.0.0.1")
    p.add_argument("--port", type=int, default=8000, help="Bind port. Default: 8000")
    p.add_argument("--max-faces", type=int, default=1, help="Max faces to track.")
    p.add_argument("--no-body", action="store_true",
                   help="Disable body/pose tracking (face only).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = AppConfig()
    cfg.face.num_faces = args.max_faces
    cfg.body.enabled = not args.no_body
    source = int(args.source) if args.source.isdigit() else args.source

    producer = FrameProducer(source, cfg)
    app = create_app(producer)

    url = f"http://{args.host}:{args.port}"
    print(f"\n  Emotion Tracker web viewer running at  {url}")
    print("  Open it in your browser. Press Ctrl+C to stop.\n")
    try:
        app.run(host=args.host, port=args.port, threaded=True, debug=False)
    finally:
        producer.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
