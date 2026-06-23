# Emotion Tracker

Real-time emotion estimation from **facial** and **body** tracking, built on
MediaPipe. Starts simple (this MVP detects facial points) and grows into a fused
face + body emotion pipeline.

See **[PLAN.md](PLAN.md)** for the full roadmap and architecture.

> **Status:** Phases 1–5. **Face** (478 landmarks → 52 blendshapes → calibrated,
> pose-gated emotion) **+ body** (33-point pose → posture cues) **fused** into a
> single **valence / arousal / engagement** read, with a 2D affect plane, per-user
> calibration, and JSONL session logging — all in a polished browser dashboard.

---

## What it does

- Opens your webcam (or a video file).
- Detects **478 facial landmarks** per face with MediaPipe `FaceLandmarker`.
- Reads **52 expression blendshapes** (e.g. `mouthSmileLeft`, `browDownLeft`,
  `jawOpen`) — these map closely to facial action units.
- Derives **geometric features + head pose** (eye/mouth openness, yaw/pitch/roll).
- Estimates an **emotion** (transparent weighted rules + softmax + temporal
  smoothing) with confidence and a full distribution.
- **Accuracy aids:** one-click **neutral calibration** removes each person's
  resting bias; **head-pose quality gating** down-weights unreliable frames so a
  turned-away face can't produce a confident wrong read; **label hysteresis**
  stops flicker.
- **Body/pose tracking** (MediaPipe Pose, 33 landmarks): derives posture cues —
  uprightness (slump), openness, movement/fidget energy, and lean — shown as a
  Posture card and drawn as a skeleton on the video. Disable with `--no-body`.
- **Multimodal fusion:** face emotion + posture (each weighted by reliability)
  are projected onto the affect circumplex → **valence / arousal / engagement**
  with a fused label, shown on a 2D affect plane. Per-user posture calibration
  removes framing bias (uprightness measured relative to *your* upright pose).
- **Session logging:** click **Record** to append each frame's reading to
  `logs/session-*.jsonl` (timestamp, emotion, V/A/E, posture) — pandas-friendly.
- Shows it two ways: a native OpenCV window, or a **browser dashboard** with a
  clean landmark video plus an HTML/CSS fused-state + emotion + posture panel.

## Two ways to run

```bash
python run_web.py        # browser dashboard at http://127.0.0.1:8000  (recommended)
python run_face_mvp.py   # native OpenCV window with landmarks + HUD
```

---

## Setup

Requires Python 3.10–3.12 (tested on Python 3.12, macOS Apple Silicon).

```bash
# from the project root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MediaPipe models (`models/face_landmarker.task` ~3.7 MB and
`models/pose_landmarker_lite.task` ~5.5 MB) are downloaded automatically on first
run.

## Run — browser dashboard (recommended)

```bash
python run_web.py                 # http://127.0.0.1:8000
python run_web.py --source 1      # a different camera
python run_web.py --source clip.mp4
python run_web.py --port 5000 --host 0.0.0.0
```

Open the printed URL. Capture runs on this machine; the browser only displays.
The dashboard exposes three routes: `/` (UI), `/video_feed` (MJPEG), `/state`
(emotion + stats JSON, polled by the UI).

## Run — native window

```bash
python run_face_mvp.py                 # default webcam (index 0)
python run_face_mvp.py --source clip.mp4
python run_face_mvp.py --max-faces 2
```

Press **`q`** or **ESC** to quit.

> **macOS camera permission:** the first run prompts for camera access for your
> terminal / IDE. If frames never open, grant it under
> *System Settings → Privacy & Security → Camera* and rerun.

## Test (no webcam needed)

```bash
.venv/bin/python tests/test_smoke.py
# or, if you have pytest:
.venv/bin/python -m pytest -q
```

---

## Project structure

```
run_web.py                 browser dashboard server (video + emotion panel)
run_face_mvp.py            native OpenCV window
requirements.txt
models/face_landmarker.task   MediaPipe model bundle (auto-downloaded)
web/index.html             dashboard UI (vanilla HTML/CSS/JS)
src/emotion_tracker/
  config.py                tunables (capture / face / emotion / display)
  assets.py                ensures the model file is present
  capture.py               VideoSource: webcam or video-file frames
  face/landmarker.py       FaceLandmarkerDetector → landmarks + blendshapes + pose
  face/features.py         geometric features (EAR/MAR/brow) + head pose + quality
  body/pose.py             PoseLandmarkerDetector → 33 body landmarks + visibility
  body/features.py         PostureEstimator: slump / openness / movement / lean
  emotion/rules.py         EmotionEstimator: blendshapes → emotion (softmax + EMA + gating)
  emotion/calibration.py   per-user neutral baseline (capture, persist, apply)
  fusion.py                FusionEstimator: emotion + posture → valence/arousal/engagement
  session.py               SessionLogger: append timestamped reads to JSONL
  viz/overlay.py           draw face points + pose skeleton + HUD
tests/test_smoke.py        12 tests: detectors / pose / posture / calibration / fusion
PLAN.md                    overall framework & phased roadmap
```

## Calibrate & record

- **Calibrate neutral** (face) and **Calibrate posture** (sit upright) — buttons
  in the dashboard, or keys `c` / `p` in the native window. Baselines persist to
  `models/*.json`. Posture calibration is what turns a framing-dependent "slump"
  read into an accurate one relative to *your* upright pose.
- **Record** toggles a JSONL session log under `logs/`. Load it later with
  `pandas.read_json("logs/session-….jsonl", lines=True)`.

## Calibrating for accuracy

Everyone's face rests differently, which biases the read. To fix it per person:

- **Browser:** click **Calibrate neutral**, hold a relaxed face for ~1.5s. Status
  shows **Calibrated ✓**; the baseline is saved to `models/neutral_baseline.json`
  and reused on next launch.
- **Native window:** press **`c`** and hold still.

When your head is turned far or the face is small, **Reliability** drops and those
frames are trusted less — so the emotion stays stable instead of guessing.

## Roadmap (short form)

1. **Face landmark MVP** ✅
2. **Facial features** — blendshapes + geometric (EAR/MAR/brow) + head pose ✅
3. **Emotion estimation** — rule-based v0 ✅ (ML v1 next), calibration + gating ✅
4. **Body tracking** (MediaPipe Pose) — posture cues (slump/open/movement/lean) ✅
5. **Multimodal fusion** — valence/arousal/engagement, posture calibration, logging ✅
6. Hardening — recover FPS, multi-face, packaging, local API/websocket (next).

See [PLAN.md](PLAN.md) for details, tech choices, and an **ethics & limitations**
note (expression ≠ emotion — treat outputs as signals, not ground truth).
