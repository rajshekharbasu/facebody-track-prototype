# Emotion Tracker — Overall Plan & Framework

Goal: estimate a person's emotional state in real time from **facial** and
**body** signals using MediaPipe, building up from a simple, verifiable MVP to a
fused multi-signal system.

This document is the north star. Each phase is independently runnable and adds
one capability. We have shipped **Phases 1–5**: face landmarks → blendshapes →
calibrated, pose-gated emotion; body/pose → posture cues; and **fusion** into a
single valence/arousal/engagement read with session logging — all in a polished
web dashboard. Remaining: the ML classifier (Phase 3 v1) and hardening (Phase 6).

---

## Architecture at a glance

```
            ┌──────────────┐
 webcam ───▶│   capture    │  VideoSource (webcam / file)
            └──────┬───────┘
                   │ BGR frames
        ┌──────────┴───────────┐
        ▼                      ▼
 ┌────────────┐         ┌────────────┐
 │ face track │         │ body track │   (Phase 4)
 │ FaceLandmkr│         │   Pose     │
 └─────┬──────┘         └─────┬──────┘
       │ 478 landmarks        │ 33 pose landmarks
       │ + 52 blendshapes     │
       ▼                      ▼
 ┌──────────────────────────────────┐
 │      feature extraction          │   geometric + blendshape + posture
 └──────────────┬───────────────────┘
                ▼
 ┌──────────────────────────────────┐
 │     emotion estimation           │   rules → ML classifier
 │  (per-frame) + temporal smoothing│
 └──────────────┬───────────────────┘
                ▼
 ┌──────────────────────────────────┐
 │   output: overlay / log / API    │
 └──────────────────────────────────┘
```

Design principles:
- **Modular layers** (`capture` → `face`/`body` → `features` → `emotion` → `output`).
  Each layer has a typed boundary so we can swap implementations.
- **Config-driven** (`config.py`) — no magic numbers scattered in code.
- **Every phase ships something runnable and testable**, not just scaffolding.

Current package layout (`src/emotion_tracker/`):
```
config.py        tunables (capture, face, emotion, display)
assets.py        downloads the .task model on first run
capture.py       VideoSource: webcam / video-file frames
face/landmarker.py  FaceLandmarkerDetector → 478 landmarks + 52 blendshapes + pose matrix
face/features.py    geometric features (EAR/MAR/brow) + head pose + quality
body/pose.py        PoseLandmarkerDetector → 33 body landmarks + visibility
body/features.py    PostureEstimator: slump / openness / movement / lean (+ calibration)
emotion/rules.py        EmotionEstimator: blendshapes → emotion (softmax + EMA + gating)
emotion/calibration.py  per-user neutral baseline (capture, persist, apply)
fusion.py           FusionEstimator: emotion + posture → valence/arousal/engagement
session.py          SessionLogger: append timestamped reads to JSONL
viz/overlay.py   draw face points + pose skeleton + HUD
web/index.html   polished browser dashboard (run_web.py serves it)
```

Two ways to run it:
- `python run_face_mvp.py` — native OpenCV window (landmarks + HUD).
- `python run_web.py` — browser dashboard at http://127.0.0.1:8000 with a clean
  video stream + an HTML/CSS emotion panel fed by a `/state` JSON endpoint.

---

## Phase 1 — Face landmark MVP ✅ (done)

**Deliverable:** live webcam window that detects and overlays facial points.

- [x] MediaPipe `FaceLandmarker` (Tasks API) → **478 landmarks** per face.
- [x] Also emits **52 blendshapes** (expression coefficients) — the bridge to emotion.
- [x] Webcam + video-file input, mirrored display, FPS HUD.
- [x] Live "top expressions" readout in the HUD (e.g. `mouthSmileLeft 0.96`).
- [x] Smoke tests + verified end-to-end on a real portrait.

Run: `python run_face_mvp.py`

> Why blendshapes matter: MediaPipe's 52 coefficients (e.g. `browDownLeft`,
> `cheekSquint`, `jawOpen`, `mouthSmileLeft`) map closely to **FACS Action
> Units** — the same muscle activations psychologists use to describe
> expressions. They are a far cleaner emotion signal than raw landmark pixels.

---

## Phase 2 — Facial feature extraction ✅ (done)

**Deliverable:** a per-frame feature vector summarizing the face.

- [x] **Blendshape features:** the 52 coefficients drive the emotion rules and
      are surfaced live in the dashboard.
- [x] **Geometric features** (`face/features.py`), normalized by interocular
      distance: eye-aspect-ratio (openness), mouth-aspect-ratio (open),
      mouth-width ratio (smile), brow-raise.
- [x] **Head pose** (yaw/pitch/roll) decomposed from the facial transformation
      matrix; validated against known rotations.
- [x] **Quality/reliability** score from head pose + face size, shown as a signal.
- [ ] (Future) Group blendshapes into named AU sets; add per-feature unit suite.

---

## Phase 3 — Emotion estimation (face only) 🟡 (v0 done, hardened)

**Deliverable:** a labeled emotion + confidence per frame, smoothed over time.

Target classes: `neutral, happy, sad, angry, surprised, fearful, disgusted`
(Ekman's six + neutral). Optionally add **valence/arousal** (continuous 2D).

- [x] **v0 — rule-based** mapping from blendshapes to emotions
      (`emotion/rules.py`): weighted AU-style rules → softmax distribution.
      Transparent, no training data. Validated on synthetic + live input.
- [x] **Temporal smoothing:** EMA over the probability distribution kills jitter.
- [x] **Per-user calibration** (`emotion/calibration.py`): capture a neutral
      baseline, subtract it, persist it — removes inter-person resting bias.
- [x] **Head-pose quality gating:** unreliable frames (turned/small face) move
      the estimate less, preventing confident wrong reads.
- [x] **Label hysteresis:** a new label must beat the current by a margin to
      switch, stopping flicker between near-ties.
- [x] Surfaced in both the desktop HUD and the web dashboard (label, confidence,
      distribution, reliability, head pose, calibrate button).
- [ ] **v1 — ML classifier** (small MLP / gradient boosting) trained on
      blendshape+geometry features. Datasets: FER2013, AffectNet, RAF-DB,
      or a self-collected webcam set.
- [ ] `emotion/classifier.py` with a common interface so v0 and v1 are swappable.
- [ ] Evaluation: confusion matrix, per-class F1; compare v0 vs v1.

---

## Phase 4 — Body tracking ✅ (done)

**Deliverable:** posture/gesture signals that complement the face.

- [x] MediaPipe **Pose** (33 landmarks) via the Tasks API, mirroring the face
      module (`body/pose.py`, reuses `capture` + `viz`); skeleton drawn on video.
- [x] Posture features (`body/features.py`): uprightness (slump), openness,
      lean, shoulder tilt, and movement energy over time — shoulder-width
      normalized, with a visibility/reliability gate.
- [x] Body-only affect cues: a short posture label (Upright & open / Slumped /
      Restless / Leaning) shown in the dashboard's Posture card.
- [x] Per-user posture calibration (Phase 5): uprightness/openness measured
      relative to the user's own upright baseline, fixing the framing dependence.
- [ ] (Future) Optional **Hands** for self-touch / gesture cues.

---

## Phase 5 — Multimodal fusion & product ✅ (done)

**Deliverable:** a single, stable affect read usable by an app.

- [x] **Late fusion** (`fusion.py`): face emotion + body posture, each weighted
      by its reliability, projected onto the affect circumplex →
      **valence / arousal / engagement** + a fused label, EMA-smoothed.
- [x] **Outputs:**
      - dashboard overlay: a fused-state card with a 2D valence–arousal plane
        and V/A/E meters;
      - **JSONL session log** (`session.py`) with a Record toggle (`/record`).
- [x] **Per-user calibration**: neutral-face *and* upright-posture baselines.
- [ ] (Future) Robust temporal/sequence model; optional local API / websocket
      so other apps can subscribe to the stream.

---

## Phase 6 — Hardening (cross-cutting)

- [ ] Performance: target ≥20 FPS; profile, optionally GPU/Metal delegate,
      frame-skipping, async pipeline.
- [ ] Multi-face handling and identity tracking across frames.
- [ ] Privacy: on-device only by default; explicit consent to record/log.
- [ ] Packaging: `pip install -e .`, console entry points, config file support.
- [ ] CI: run smoke tests on push.

---

## Ethics & limitations (read before trusting outputs)

Facial-expression → emotion inference is **a hypothesis, not ground truth**.
Expressions are culturally variable, context-dependent, and easily masked. Treat
outputs as *signals*, never as definitive readings of how someone feels, and be
especially careful about any use that affects people (hiring, surveillance,
assessment). Keep processing on-device and require consent for recording.

---

## Tech choices

| Concern            | Choice                          | Why |
|--------------------|---------------------------------|-----|
| Face landmarks     | MediaPipe FaceLandmarker (Tasks)| 478 pts + blendshapes, on-device, fast |
| Body landmarks     | MediaPipe Pose (Tasks)          | Same ecosystem, 33 pts |
| Video / drawing    | OpenCV                          | Capture + rendering |
| Numerics           | NumPy                           | Vectorized feature math |
| Emotion v0 → v1    | Rules → scikit-learn / small NN | Start interpretable, upgrade with data |

## Immediate next step

Phases 1–5 are done: face + body fuse into a calibrated valence/arousal/
engagement read, logged to JSONL. Natural next moves:
- **Phase 3 v1 — learn it:** the JSONL logs are now training data. Collect
  labeled sessions, train a small classifier on blendshape+geometry+posture
  features, and compare to the rule-based v0 (confusion matrix, per-class F1).
- **Phase 6 — harden:** recover FPS (run pose every other frame / Metal delegate),
  multi-face handling, packaging, and a local API/websocket for the fused stream.
