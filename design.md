# Eye Tracker Design

## 1. Overview
This project implements a single-process, multi-threaded desktop eye tracker in Python. It combines webcam capture, MediaPipe face landmark inference, gaze-to-screen calibration, gesture detection, and PyAutoGUI actions.

## 2. High-Level Architecture
Major runtime components:
- `CameraThread`: continuously captures webcam frames.
- `ProcessingThread`: runs landmark detection asynchronously on latest submitted frame.
- Main loop (`main`): orchestrates calibration, gesture state machine, cursor mapping, UI overlays, and shutdown.

Design goals reflected in code:
- Keep UI/control loop responsive.
- Reduce motion noise with layered smoothing.
- Guard user control with pause mode, quit key, and failsafe behavior.

## 3. Key Modules and Responsibilities
- Setup and model management:
- `ensure_model()` checks for `face_landmarker.task` and downloads it if missing.
- `create_face_landmarker()` configures MediaPipe with IMAGE running mode and confidence thresholds.

- Landmark utilities and geometry:
- `detect_landmarks()` converts BGR to RGB and runs detection.
- `compute_ear()` calculates Eye Aspect Ratio from selected eye landmarks.
- `compute_right_wink_ratio()` measures right eyelid closure ratio normalized by eye width.

- Mapping and filtering:
- `build_linear_mapping()` solves least-squares affine mapping from iris to screen points.
- `apply_linear_mapping()` projects current iris coordinate to screen coordinate.
- `should_flip_x_axis()` detects and fixes horizontal inversion based on calibration correlation.
- `OneEuroFilter` + moving average deque smooth eye signal and cursor motion.

- Calibration:
- `generate_grid_points()` produces anchor-heavy point list (corners, edges, center coverage).
- `run_calibration()` shows fullscreen point prompts, collects per-point samples, and computes mapping coefficients.

## 4. Runtime Flow
1. `main()` ensures model availability.
2. Screen size is read via `pyautogui.size()`.
3. Landmarker, camera thread, and processing thread are started.
4. Calibration executes and returns mapping coefficients plus top-row iris baseline.
5. Tracking loop begins:
- Read latest frame.
- Submit frame to processing thread; consume latest landmarks.
- Detect gestures and update action state.
- Map filtered iris point to screen coordinates.
- Apply dead zone and speed scaling.
- Move cursor and render overlays.
6. On `q`, keyboard interrupt, or failsafe, stop threads and close resources.

## 5. Gesture State Machine
Supported gestures and actions:
- Double blink (both eyes) within `DOUBLE_BLINK_WINDOW` -> `pyautogui.click()`.
- Right-eye wink -> pending single click.
- Second wink within `WINK_DOUBLE_WINDOW` -> `pyautogui.doubleClick()`.
- Upward flick past baseline threshold or velocity threshold -> `pyautogui.hotkey("win", "tab")` with cooldown.
- Both eyes closed for `PAUSE_DURATION` seconds -> toggle paused/tracking mode.

State variables include:
- Blink/wink history (`blink_counter`, `last_blink_time`, `pending_wink_time`).
- Pause/flick timing (`closed_start_time`, `last_flick_time`).
- Cursor memory (`last_cursor_x`, `last_cursor_y`) for speed scaling and dead zone.

## 6. Concurrency Model
- Producer thread (`CameraThread`) keeps freshest frame available.
- Processor thread (`ProcessingThread`) consumes newest submitted frame and updates latest landmarks.
- Main thread renders UI, runs gesture logic, and dispatches OS actions.
- Shared data uses `threading.Lock` to avoid race conditions on frame and landmark access.

## 7. Performance and Stability Choices
- `PROCESSING_SLEEP` prevents busy spinning when no frame is pending.
- One Euro filtering reduces high-frequency landmark jitter while retaining responsiveness.
- Moving average plus dead zone avoids micro cursor movements.
- Cursor speed interpolation (`CURSOR_SPEED_SCALE`) prevents abrupt jumps.
- Failsafe handling around all PyAutoGUI actions prevents lock-in scenarios.

## 8. Configuration Surface
Behavior is primarily controlled by constants at top of `eye_tracker.py`, including:
- Eye thresholds (`EAR_THRESHOLD`, `RIGHT_WINK_THRESHOLD`).
- Timing windows (`DOUBLE_BLINK_WINDOW`, `WINK_DOUBLE_WINDOW`, `PAUSE_DURATION`).
- Flick controls (`FLICK_UP_RATIO`, `FLICK_UP_VELOCITY_THRESHOLD`, `FLICK_COOLDOWN`).
- Smoothing and movement controls (`SMOOTHING_WINDOW`, `DEAD_ZONE_PIXELS`, `CURSOR_SPEED_SCALE`).
- Calibration tuning (`CALIBRATION_*`).

## 9. Limitations and Risks
- Single-face assumption may fail in crowded scenes.
- Lighting and camera angle strongly influence landmark stability.
- Windows-specific shortcut action (`Win+Tab`) is platform dependent.
- No persistent user profiles for per-user threshold tuning.

## 10. Extension Points
Potential next improvements:
- Add profile save/load for calibration and thresholds.
- Add gesture remapping and OS abstraction layer.
- Replace affine mapping with non-linear model if edge accuracy is insufficient.
- Add optional runtime settings panel and diagnostics logging.
