# Architecture & Engineering Design Decisions

This document explains the architectural upgrades made when evolving the **Real-Time Driver Monitoring System** from an initial single-file `dlib` prototype into a modular, production-inspired desktop application.

## 1. Pipeline Overview

```text
[Webcam / Video File]
        │
        ▼ (BGR Frame)
[FaceVisionPipeline]  ── MediaPipe Tasks Face Landmarker (478 3D points + 52 blendshapes + 4x4 pose matrix)
        │
        ▼ (VisionObservation dataclass)
[FatigueEngine]       ── EMA smoothing → 3s Auto-Calibration → Multi-signal fusion → Rolling 60s PERCLOS → Alertness Score (0–100)
        │
        ├──▶ [DMSApp UI]               (30 FPS cockpit HUD + live EAR/Alertness chart)
        ├──▶ [AlertAudioController]    (Zero-dependency OS audio chimes + instant stop on recovery)
        └──▶ [TelemetryRepository]     (SQLite sessions/events tables + CSV export)
```

## 2. Key Technical Decisions

### Why MediaPipe Face Landmarker (`mediapipe.tasks`) over `dlib`?
1. **Deployment Friction:** `dlib` requires CMake and a native C++ compiler, causing frequent installation failures across machines. MediaPipe distributes precompiled wheels and a 3.8 MB `.task` bundle (vs. `dlib`'s 99.7 MB `.dat` file).
2. **Richer Signals:** MediaPipe returns 478 3D landmarks, 52 neural facial blendshapes (`eyeBlinkLeft`, `eyeBlinkRight`, `jawOpen`), and a 4x4 facial transformation matrix for 3D head-pose estimation—all in a single inference pass.
3. **Robustness:** Combining geometric EAR with neural blink blendshapes substantially reduces false positives caused by eyeglasses, partial head turns, and lighting shifts.

### Why Time-Based Timers Instead of Frame Counting?
A hardcoded `CONSEC_FRAMES = 20` threshold couples safety timing to hardware speed (0.66s at 30 FPS vs. 2.5s at 8 FPS). `FatigueEngine` uses monotonic timestamps (`dt` and elapsed durations in seconds), guaranteeing consistent safety thresholds across any camera or CPU frame rate.

### Why 3-Second Auto-Calibration & Tuned Threshold Offset?
Natural eye aperture varies significantly across individuals, and webcam angles vary by laptop/dashboard mount. Capturing a 3-second baseline computes a personalized EAR threshold (`0.78 × baseline_ear - 0.05`) and relative neutral head pitch/yaw, drastically cutting false alarms while preserving microsleep recall.

### Directional 3D Head-Pose Filtering
* **Head Nodding (Downward Pitch $\ge 16^\circ$):** Indicates loss of neck muscle tone during drowsiness.
* **Head Tilted Upward (Upward Pitch $> 60^\circ$):** Tolerates normal upward glances (mirrors/overhead signs) and only triggers when tilted beyond $60^\circ$.
* **Horizontal Distraction ($|\text{Yaw}| \ge 24^\circ$):** Flags sustained eyes-off-road attention lapses.

### Thread Safety & Zero-Dependency Audio
* **Single Camera Owner:** Only the background worker thread reads from `cv2.VideoCapture`, eliminating OpenCV race conditions.
* **Lock-Protected Snapshot Handoff:** The worker writes immutable `TelemetrySnapshot` objects under `threading.Lock`, and the UI thread polls at 30 Hz without touching OpenCV capture handles.
* **Native OS Audio:** Synthesizes dual-tone `.wav` chimes programmatically and plays them via Python's built-in `winsound` (Windows) or `afplay`/`aplay` (macOS/Linux), eliminating external C-extension audio dependencies.

## 3. Known Limitations & Future Extensions
* **Low-Light / Night Driving:** Standard RGB webcams degrade in dark cabins; real automotive DMS pairs this logic with an 850 nm near-infrared (NIR) camera and illuminator.
* **Heavy Polarized Sunglasses:** Opaque lenses block pupil/eyelid landmarks; head-nodding (`pitch`) still functions as a fallback signal.
* **Fleet Telemetry Sync:** The SQLite `events` schema maps directly to a REST ingestion endpoint (e.g., FastAPI + PostgreSQL) for multi-vehicle fleet safety dashboards.
