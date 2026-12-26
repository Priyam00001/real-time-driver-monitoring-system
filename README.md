# Real-Time Driver Monitoring System

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-green.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Landmarker-orange.svg)](https://developers.google.com/mediapipe)

A real-time, modular **Driver Monitoring System (DMS)** that detects **microsleeps, predictive fatigue trends (PERCLOS), yawning, head nodding, excessive upward head tilt (>60°), and gaze distraction** using **MediaPipe Face Landmarker**, **3D head-pose estimation**, and **SQLite session telemetry**.

---

## Application Preview

### 1. Cockpit Dashboard — Ready State
Clean automotive-style HUD displaying live alertness scoring, Eye Aspect Ratio (EAR), rolling 60-second PERCLOS, 3D head pitch/yaw angles, blink/yawn counters, live signal telemetry graph, and 1-click CSV export.

<img width="1591" height="1005" alt="Screenshot 2026-12-26 234113" src="https://github.com/user-attachments/assets/8752bb8c-bbaf-4441-9d59-7bc7b574e34c" />

### 2. Post-Session Fatigue Telemetry & Safety Incident Log
After ending a driving session, the camera feed resets cleanly while preserving final session metrics (alertness drop, PERCLOS percentage, yawns, and timestamped critical/warning events logged to SQLite).

<img width="1678" height="1002" alt="Screenshot 2026-12-26 235005" src="https://github.com/user-attachments/assets/1b36d55c-8e54-44bf-88e2-fb962cf05ce9" />

---

## Engineering Evolution (v1 Prototype → v2 Rebuild)

Originally built as a single-file `dlib` + Tkinter prototype, this project was re-architected from the ground up to reflect modern ADAS design principles and clean software engineering:

| Dimension | v1 College Prototype | v2 Rebuild |
| :--- | :--- | :--- |
| **Vision Backend** | `dlib` HOG + 68 2D points (99.7 MB `.dat`, requires CMake/C++) | **MediaPipe Tasks Face Landmarker** (478 3D points + 52 neural blendshapes, 3.8 MB auto-fetched bundle) |
| **Detection Logic** | Fixed `EAR < 0.25` for `20 frames` (FPS-dependent) | **FPS-independent timers** + **EMA smoothing** + **3s auto-calibration** + **EAR/blendshape fusion** |
| **Signals Monitored** | Eye closure + face-missing timeout | **Microsleep + Predictive PERCLOS (60s) + Yawn (MAR/jawOpen) + 3D Head Pitch/Yaw** |
| **Alerting** | External `music.wav` (buggy stop state) | **Programmatically synthesized dual-tone automotive chimes** via zero-dependency native OS audio |
| **Analytics & Persistence** | None (in-memory only) | **SQLite session/incident telemetry**, CLI analytics report, and **1-click CSV export** |
| **Architecture** | Single 180-line script | **Modular `src/dms/` package** with typed dataclasses and JSON config overrides |

---

## Core Capabilities

* **Personalized 3-Second Auto-Calibration:** Waits `0.5s` for posture to settle after clicking Start, then learns each driver's baseline open-eye EAR (with a tuned `-0.05` sensitivity offset) and neutral head posture—with 1-click recalibration anytime.
* **Predictive Fatigue Scoring (0–100 Alertness Score):** Tracks **PERCLOS** (percentage of eyelid closure over a rolling 60-second window), slow blinks ($\ge 0.45\text{ s}$), and rolling 5-minute yawn frequency to trigger early warnings *before* a microsleep occurs.
* **Directional 3D Head-Pose Tracking:** Decomposes MediaPipe's 4×4 facial transformation matrix into Pitch (downward drowsy nodding $\ge 24^\circ$, excessive head-up tilt $> 60^\circ$) and Yaw (horizontal distraction $\ge 24^\circ$) relative to calibrated posture.
* **Zero-Dependency Audio Alerts:** Synthesizes dual-tone critical and warning `.wav` chimes programmatically and plays them asynchronously via built-in OS audio (`winsound` on Windows, `afplay`/`aplay` on macOS/Linux) with instant stop on recovery.
* **SQLite Telemetry & Offline Video Mode:** Persists all sessions and safety incidents to SQLite with 1-click CSV export from the UI, terminal reporting (`--report`), and headless evaluation on recorded videos (`--video`).

---

## Mathematical & Signal Pipeline

1. **Eye Aspect Ratio (EAR):**
   $$\text{EAR} = \frac{\Vert{}p_2 - p_6\Vert{} + \Vert{}p_3 - p_5\Vert{}}{2\Vert{}p_1 - p_4\Vert{}}$$
   Fused with MediaPipe's neural `eyeBlinkLeft` / `eyeBlinkRight` blendshape scores and smoothed via an Exponential Moving Average ($\alpha = 0.35$).
2. **Mouth Aspect Ratio (MAR):**
   Computed across 3 vertical inner-lip pairs over mouth width and cross-verified with `jawOpen`. Mouth opening must persist $\ge 1.0\text{ s}$ to separate genuine yawns from normal speech.
3. **PERCLOS (60s Rolling Window):**
   $$\text{PERCLOS} = \frac{\sum \Delta t_{\text{eyes closed}}}{\sum \Delta t_{\text{window}}} \times 100\%$$

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full system design notes and engineering trade-offs.

---

## Project Structure

```text
real-time-driver-monitoring-system/
├── docs/
│   └── ARCHITECTURE.md        # System design & trade-off documentation
├── src/dms/
│   ├── config.py              # Typed dataclass config + JSON override loader
│   ├── models.py              # Domain schemas (VisionObservation, TelemetrySnapshot, AlertEvent)
│   ├── metrics.py             # Pure EAR, MAR, 3D head-pose math & EMA filter
│   ├── fatigue_engine.py      # Auto-calibration, PERCLOS, predictive scoring & state machine
│   ├── model_loader.py        # Auto-downloads & verifies face_landmarker.task (~3.8 MB)
│   ├── vision.py              # MediaPipe Tasks Face Landmarker wrapper
│   ├── audio.py               # Zero-dependency synthesized chime generator + thread-safe audio
│   ├── storage.py             # SQLite session/event repository + CSV exporter
│   ├── ui.py                  # CustomTkinter cockpit dashboard
│   └── cli.py                 # CLI entrypoint (GUI, --video evaluation, --report analytics)
├── config.json                # User-tunable thresholds
├── main.py                    # Single entry point
├── pyproject.toml
└── requirements.txt
```

---

## Quick Start

### 1. Clone & Set Up Virtual Environment
```bash
git clone [https://github.com/Priyam00001/real-time-driver-monitoring-system.git](https://github.com/Priyam00001/real-time-driver-monitoring-system.git)
cd real-time-driver-monitoring-system
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python main.py
```
On first launch, `face_landmarker.task` (~3.8 MB) is automatically downloaded into `models/`.

### Optional CLI Modes
```bash
# View SQLite session analytics report in terminal
python main.py --report

# Run headless evaluation on a recorded video and export incident CSV
python main.py --video samples/test_drive.mp4 --export-csv
```

---

## Known Limitations & Future Roadmap

* **Nighttime / Low-Light Conditions:** Standard RGB webcams lose contrast in dark cabins; automotive deployments pair this logic with near-infrared (IR) cameras.
* **Opaque Sunglasses:** Dark polarized lenses obstruct eye landmarks; head-pose nodding remains active as a secondary cue.
* **Next Planned Milestone:** Optional FastAPI sync worker to stream anonymized SQLite session summaries to a multi-driver fleet dashboard.
