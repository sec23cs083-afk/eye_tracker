# Eye Tracker Project Requirements

## 1. Objective
Build a desktop eye-tracking mouse controller that lets a user move the cursor and trigger common pointer actions using webcam-based face/iris landmarks.

## 2. Scope
In scope:
- Real-time cursor control from eye movement.
- Calibration at startup to map gaze coordinates to screen coordinates.
- Blink and wink gesture actions.
- Pause/resume control and safe shutdown.

Out of scope:
- Multi-user tracking.
- Background service mode.
- Advanced accessibility profiles or cloud sync.

## 3. Runtime Environment
- OS: Windows 10 or Windows 11 (Win+Tab gesture target behavior).
- Python: 3.8+
- Hardware: Webcam, display, CPU capable of real-time video processing.
- Required files: `face_landmarker.task` in project directory (auto-downloaded if missing).

## 4. Dependencies
- `opencv-python>=4.8.0`
- `mediapipe>=0.10.0`
- `pyautogui>=0.9.54`
- `numpy>=1.24.0`

## 5. Functional Requirements
- FR-01: The app shall open a webcam stream and process frames continuously.
- FR-02: The app shall detect a single face and extract landmarks using MediaPipe Face Landmarker.
- FR-03: The app shall run a startup calibration flow with randomized points and collect iris samples.
- FR-04: The app shall compute a linear mapping from calibrated iris coordinates to screen coordinates.
- FR-05: The app shall move the mouse cursor from mapped gaze coordinates while tracking is active.
- FR-06: The app shall smooth cursor movement using temporal filtering and moving-average smoothing.
- FR-07: The app shall trigger single click on right-eye wink.
- FR-08: The app shall trigger double click on two right-eye winks within the configured time window.
- FR-09: The app shall trigger click on double blink (both eyes) within the configured time window.
- FR-10: The app shall trigger `Win+Tab` on upward flick gesture with cooldown protection.
- FR-11: The app shall toggle pause/resume when both eyes remain closed for 2 seconds.
- FR-12: The app shall display status overlays (state, FPS, and action notifications).
- FR-13: The app shall exit safely when `q` is pressed.
- FR-14: The app shall stop on PyAutoGUI failsafe events and release resources.

## 6. Non-Functional Requirements
- NFR-01: Real-time interaction should feel responsive under normal webcam conditions.
- NFR-02: Cursor jitter shall be reduced through filter and dead-zone controls.
- NFR-03: System shall handle temporary face-loss without crashing.
- NFR-04: Startup shall recover missing model file by downloading from configured URL.
- NFR-05: Threads and external resources (camera/window/landmarker) shall be released on shutdown.

## 7. Configurability
The following parameters shall be centrally configurable in `eye_tracker.py`:
- Blink/wink thresholds and timing windows.
- Flick detection thresholds and cooldown.
- Smoothing, dead zone, and cursor speed scale.
- Calibration geometry, sample count, and timing.
- Camera index and resolution.

## 8. Safety and Usability
- Emergency corner failsafe from PyAutoGUI must remain enabled.
- User must always have an explicit quit path (`q`).
- Calibration instructions and runtime state must be visible on screen.

## 9. Acceptance Criteria
- AC-01: App starts, calibrates, and enters tracking mode on a supported machine.
- AC-02: Cursor follows eye movement after calibration with stable behavior.
- AC-03: Wink, double-wink, and double-blink actions trigger expected click behavior.
- AC-04: Upward flick triggers Task View (`Win+Tab`) no more often than cooldown allows.
- AC-05: Eye-closure pause/resume toggle works reliably at approximately 2 seconds.
- AC-06: Pressing `q` cleanly closes camera, windows, and processing components.
