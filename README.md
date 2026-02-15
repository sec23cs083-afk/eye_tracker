# 👁️ Eye Tracker — Mouse Replacement

A Python desktop application that replaces your physical mouse with **real-time eye tracking** using your webcam.

## Features

| Gesture | Action |
|---|---|
| **Move eyes** | Cursor follows your gaze |
| **Double-blink** | Left click |
| **Flick eyes up** | `Win+Tab` (Task View) |
| **Close eyes 2s** | Pause / Resume tracking |
| **Press `q`** | Quit |
| **Mouse to corner** | Emergency stop (PyAutoGUI failsafe) |

## Quick Start

### Option A — One-Click (Windows)
Double-click **`setup_and_run.bat`**. It creates the virtual environment, installs dependencies, and launches the app.

### Option B — Manual Setup

```bash
# 1) Create & activate virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run
python eye_tracker.py
```

## How It Works

1. **Calibration** — On launch, stare at the center of your screen for 3 seconds to set the baseline iris position.
2. **Tracking** — MediaPipe Face Mesh detects iris landmarks (468–477). A moving average filter (window=7) smooths cursor movement.
3. **Blink Detection** — Eye Aspect Ratio (EAR) is computed per-frame. Two blinks within 500ms trigger a click.
4. **Pause** — Closing eyes for 2+ seconds toggles pause mode so you can read the screen without interference.

## Tuning

All parameters are defined as constants at the top of `eye_tracker.py`:

| Constant | Default | Purpose |
|---|---|---|
| `EAR_THRESHOLD` | 0.21 | EAR below this = eyes closed |
| `SENSITIVITY_X` | 0.15 | Iris range mapped to full screen width |
| `SENSITIVITY_Y` | 0.10 | Iris range mapped to full screen height |
| `SMOOTHING_WINDOW` | 7 | Number of frames averaged for smoothing |
| `DOUBLE_BLINK_WINDOW` | 0.5 | Max gap (seconds) between blinks for a click |
| `FLICK_THRESHOLD` | 0.03 | Min iris velocity for flick-up gesture |

## Troubleshooting

- **Jittery cursor** → Increase `SMOOTHING_WINDOW` (e.g., 10–12) or reduce `SENSITIVITY_X/Y`.
- **Clicks too easily** → Raise `EAR_THRESHOLD` slightly (e.g., 0.23) or lower `DOUBLE_BLINK_WINDOW`.
- **Cursor doesn't move enough** → Decrease `SENSITIVITY_X/Y` (e.g., 0.10 / 0.07).
- **No face detected** → Ensure good lighting and face the camera directly.

## Requirements

- Python 3.8+
- Webcam
- Windows 10/11 (for `Win+Tab` gesture; other OS: cursor & clicks still work)
