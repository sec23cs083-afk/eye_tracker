"""
Eye Tracker Mouse Controller
---------------------------
Production-oriented eye-tracking cursor control using MediaPipe Face Landmarker,
OpenCV, and PyAutoGUI.

Features:
- Randomized multi-point full-screen calibration at startup
- Left-eye-only cursor movement from landmark 468 with 1-Euro filtering
- Click controls: right-eye wink and double-blink
- Flick-up (20% above top-row calibrated iris baseline) -> Win+Tab
- Eyes closed > 2s -> pause/resume tracking
- Threaded capture + threaded landmark processing
- Failsafe + q-to-quit + state overlay
"""

import collections
import os
import random
import sys
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

EAR_THRESHOLD = 0.21
BLINK_CONSEC_FRAMES = 2
DOUBLE_BLINK_WINDOW = 0.4
WINK_DOUBLE_WINDOW = 0.4
RIGHT_WINK_THRESHOLD = 0.035

PAUSE_DURATION = 2.0
FLICK_COOLDOWN = 1.5
FLICK_UP_RATIO = 0.12
FLICK_UP_VELOCITY_THRESHOLD = 0.006

SMOOTHING_WINDOW = 7
DEAD_ZONE_PIXELS = 10

ONE_EURO_MIN_CUTOFF = 1.1
ONE_EURO_BETA = 0.018
ONE_EURO_D_CUTOFF = 1.0
CURSOR_SPEED_SCALE = 0.35

CALIBRATION_GRID_SIZE = 5
CALIBRATION_POINTS = 16
CALIBRATION_SAMPLES_PER_POINT = 50
CALIBRATION_DOT_RADIUS = 16
CALIBRATION_MARGIN = 90
CALIBRATION_PRE_SAMPLE_SECONDS = 2.0
CALIBRATION_POINT_HOLD_SECONDS = 1.0

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

PROCESSING_SLEEP = 0.001

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

L_EYE = [33, 160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
L_IRIS = [468, 469, 470, 471, 472]
R_IRIS = [473, 474, 475, 476, 477]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def ensure_model():
    if os.path.isfile(MODEL_PATH):
        return
    print("[Setup] Downloading face_landmarker.task...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[Setup] Model saved to {MODEL_PATH}")
    except Exception as exc:
        print(f"ERROR: Failed to download model: {exc}")
        print(f"Please download manually: {MODEL_URL}")
        sys.exit(1)


def create_face_landmarker():
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return FaceLandmarker.create_from_options(options)


def detect_landmarks(landmarker, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    if result.face_landmarks:
        return result.face_landmarks[0]
    return None


def get_landmark_coords(landmarks, indices, img_w, img_h):
    return np.array([(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in indices], dtype=np.float64)


def get_landmark_xy(landmarks, index):
    return float(landmarks[index].x), float(landmarks[index].y)


def get_iris_center(landmarks, iris_indices):
    xs = [landmarks[i].x for i in iris_indices]
    ys = [landmarks[i].y for i in iris_indices]
    return float(np.mean(xs)), float(np.mean(ys))


def compute_ear(landmarks, eye_indices, img_w, img_h):
    pts = get_landmark_coords(landmarks, eye_indices, img_w, img_h)
    vertical_1 = np.linalg.norm(pts[1] - pts[5])
    vertical_2 = np.linalg.norm(pts[2] - pts[4])
    horizontal = np.linalg.norm(pts[0] - pts[3])
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def draw_iris(frame, landmarks, iris_indices, img_w, img_h, color=(0, 255, 0)):
    pts = get_landmark_coords(landmarks, iris_indices, img_w, img_h)
    center = np.mean(pts, axis=0).astype(int)
    radius = int(np.max(np.linalg.norm(pts - center, axis=1)) * 1.2)
    radius = max(radius, 2)
    cv2.circle(frame, tuple(center), radius, color, 1)
    for pt in pts.astype(int):
        cv2.circle(frame, tuple(pt), 1, color, -1)


def draw_fps(frame, fps):
    text = f"FPS: {fps:.0f}"
    h = frame.shape[0]
    cv2.putText(frame, text, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)


def draw_state_overlay(frame, state_text, event_text=None):
    color = (0, 170, 255)
    if state_text == "TRACKING":
        color = (0, 200, 0)
    elif state_text == "PAUSED":
        color = (0, 0, 220)

    overlay = frame.copy()
    x, y, w, h = 10, 10, 330, 52
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (30, 30, 30), -1)
    frame[:] = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
    cv2.putText(frame, f"STATE: {state_text}", (x + 12, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    if event_text:
        cv2.putText(frame, event_text, (x + 12, y + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)


def build_linear_mapping(iris_points, screen_points):
    iris_arr = np.asarray(iris_points, dtype=np.float64)
    screen_arr = np.asarray(screen_points, dtype=np.float64)
    if iris_arr.shape[0] < 3:
        return None
    design = np.column_stack((iris_arr, np.ones(iris_arr.shape[0], dtype=np.float64)))
    coeffs, _, _, _ = np.linalg.lstsq(design, screen_arr, rcond=None)
    return coeffs


def apply_linear_mapping(iris_x, iris_y, coeffs):
    mapped = np.array([iris_x, iris_y, 1.0], dtype=np.float64) @ coeffs
    return float(mapped[0]), float(mapped[1])


def should_flip_x_axis(iris_points, screen_points):
    """
    Detect inverted horizontal mapping from calibration samples.
    Returns True when iris-x and screen-x are negatively correlated.
    """
    iris_arr = np.asarray(iris_points, dtype=np.float64)
    screen_arr = np.asarray(screen_points, dtype=np.float64)
    if iris_arr.shape[0] < 3:
        return False

    iris_x = iris_arr[:, 0]
    screen_x = screen_arr[:, 0]
    if np.std(iris_x) < 1e-6 or np.std(screen_x) < 1e-6:
        return False

    corr = np.corrcoef(iris_x, screen_x)[0, 1]
    return bool(np.isfinite(corr) and corr < 0.0)


def compute_right_wink_ratio(landmarks):
    """
    Right-eye closure ratio using requested eyelid points:
    vertical distance between 386 and 374, normalized by eye width 263-362.
    Lower value means more closed.
    """
    upper_y = float(landmarks[386].y)
    lower_y = float(landmarks[374].y)
    left_x = float(landmarks[362].x)
    right_x = float(landmarks[263].x)
    width = abs(right_x - left_x)
    if width <= 1e-6:
        return 1.0
    return abs(lower_y - upper_y) / width


class LowPassFilter:
    def __init__(self):
        self.initialized = False
        self.y = 0.0

    def apply(self, x, alpha):
        if not self.initialized:
            self.y = x
            self.initialized = True
            return x
        self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


class OneEuroFilter:
    def __init__(self, min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA, d_cutoff=ONE_EURO_D_CUTOFF):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.last_time = None
        self.last_x = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def apply(self, x, timestamp):
        if self.last_time is None:
            self.last_time = timestamp
            self.last_x = x
            return self.x_filter.apply(x, 1.0)

        dt = max(1e-6, timestamp - self.last_time)
        dx = (x - self.last_x) / dt
        edx = self.dx_filter.apply(dx, self._alpha(dt, self.d_cutoff))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        filtered = self.x_filter.apply(x, self._alpha(dt, cutoff))

        self.last_time = timestamp
        self.last_x = x
        return filtered


# -----------------------------------------------------------------------------
# Threaded capture and processing
# -----------------------------------------------------------------------------

class CameraThread:
    def __init__(self, src=0, width=640, height=480):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.grabbed, self.frame = self.cap.read()
        self.lock = threading.Lock()
        self.stopped = False

    def start(self):
        threading.Thread(target=self._update, daemon=True).start()
        return self

    def _update(self):
        while not self.stopped:
            grabbed, frame = self.cap.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        with self.lock:
            frame_copy = self.frame.copy() if self.frame is not None else None
            return self.grabbed, frame_copy

    def stop(self):
        self.stopped = True
        self.cap.release()


class ProcessingThread:
    def __init__(self, landmarker):
        self.landmarker = landmarker
        self.lock = threading.Lock()
        self.new_frame = None
        self.latest_landmarks = None
        self.latest_ts = 0.0
        self.stopped = False

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def submit(self, frame_bgr):
        with self.lock:
            self.new_frame = frame_bgr.copy()

    def get_latest(self):
        with self.lock:
            return self.latest_landmarks, self.latest_ts

    def _run(self):
        while not self.stopped:
            frame = None
            with self.lock:
                if self.new_frame is not None:
                    frame = self.new_frame
                    self.new_frame = None

            if frame is None:
                time.sleep(PROCESSING_SLEEP)
                continue

            landmarks = detect_landmarks(self.landmarker, frame)
            with self.lock:
                self.latest_landmarks = landmarks
                self.latest_ts = time.time()

    def stop(self):
        self.stopped = True


# -----------------------------------------------------------------------------
# Calibration
# -----------------------------------------------------------------------------

def generate_grid_points(screen_w, screen_h):
    left = int(CALIBRATION_MARGIN)
    right = int(screen_w - CALIBRATION_MARGIN)
    top = int(CALIBRATION_MARGIN)
    bottom = int(screen_h - CALIBRATION_MARGIN)
    center_x = int(screen_w // 2)
    center_y = int(screen_h // 2)

    # Always include corners + middle of each edge for better boundary precision.
    anchor_points = [
        (left, top),           # top-left
        (right, top),          # top-right
        (left, bottom),        # bottom-left
        (right, bottom),       # bottom-right
        (center_x, top),       # top-middle
        (center_x, bottom),    # bottom-middle
        (left, center_y),      # left-middle
        (right, center_y),     # right-middle
    ]

    xs = np.linspace(CALIBRATION_MARGIN, screen_w - CALIBRATION_MARGIN, CALIBRATION_GRID_SIZE, dtype=int)
    ys = np.linspace(CALIBRATION_MARGIN, screen_h - CALIBRATION_MARGIN, CALIBRATION_GRID_SIZE, dtype=int)
    grid_points = [(int(x), int(y)) for y in ys for x in xs]
    extras = [pt for pt in grid_points if pt not in anchor_points]
    random.shuffle(extras)

    if CALIBRATION_POINTS <= len(anchor_points):
        return anchor_points[:CALIBRATION_POINTS]
    return anchor_points + extras[: CALIBRATION_POINTS - len(anchor_points)]


def run_calibration(cam, processor, screen_w, screen_h):
    points = generate_grid_points(screen_w, screen_h)
    iris_samples = []
    screen_samples = []
    top_row_iris_y = []

    cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("Calibration", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print("[Calibration] Follow the red dots with your gaze.")

    for idx, (target_x, target_y) in enumerate(points, start=1):
        dot_iris = []

        # Show the red target before sampling starts.
        pre_sample_until = time.time() + CALIBRATION_PRE_SAMPLE_SECONDS
        while time.time() < pre_sample_until:
            canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
            cv2.circle(canvas, (target_x, target_y), CALIBRATION_DOT_RADIUS, (0, 0, 255), -1)
            cv2.putText(canvas, f"Point {idx}/{CALIBRATION_POINTS}", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"Starting in {max(0.0, pre_sample_until - time.time()):.1f}s",
                (40, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Calibration", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyWindow("Calibration")
                return None, None, False

        while len(dot_iris) < CALIBRATION_SAMPLES_PER_POINT:
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            processor.submit(frame)
            lm, _ = processor.get_latest()

            if lm is not None and len(lm) > 468:
                dot_iris.append(get_landmark_xy(lm, 468))

            canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
            cv2.circle(canvas, (target_x, target_y), CALIBRATION_DOT_RADIUS, (0, 0, 255), -1)
            cv2.putText(canvas, f"Point {idx}/{CALIBRATION_POINTS}", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"Samples {len(dot_iris)}/{CALIBRATION_SAMPLES_PER_POINT}",
                (40, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Calibration", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyWindow("Calibration")
                return None, None, False

        avg_iris = np.mean(np.asarray(dot_iris, dtype=np.float64), axis=0)
        iris_samples.append((float(avg_iris[0]), float(avg_iris[1])))
        screen_samples.append((float(target_x), float(target_y)))

        # Track top-row eye baseline for flick-up gesture.
        if target_y <= (screen_h / CALIBRATION_GRID_SIZE):
            top_row_iris_y.append(float(avg_iris[1]))

        # Keep the current point visible a bit longer for easier fixation transitions.
        hold_until = time.time() + CALIBRATION_POINT_HOLD_SECONDS
        while time.time() < hold_until:
            canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
            cv2.circle(canvas, (target_x, target_y), CALIBRATION_DOT_RADIUS, (0, 0, 255), -1)
            cv2.putText(canvas, f"Point {idx}/{CALIBRATION_POINTS}", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "Hold...",
                (40, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (220, 220, 220),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Calibration", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cv2.destroyWindow("Calibration")
                return None, None, False

    cv2.destroyWindow("Calibration")

    flip_x = should_flip_x_axis(iris_samples, screen_samples)
    if flip_x:
        iris_samples = [(1.0 - x, y) for x, y in iris_samples]
        print("[Calibration] Applied horizontal correction (left/right inversion fix).")

    coeffs = build_linear_mapping(iris_samples, screen_samples)
    if coeffs is None:
        return None, None, flip_x

    if not top_row_iris_y:
        top_row_iris_y = [p[1] for p in iris_samples]
    top_baseline_y = float(np.mean(top_row_iris_y))

    print("[Calibration] Done.")
    return coeffs, top_baseline_y, flip_x


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------

def main():
    ensure_model()

    screen_w, screen_h = pyautogui.size()
    print(f"Screen: {screen_w}x{screen_h}")

    landmarker = create_face_landmarker()
    cam = CameraThread(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT).start()
    processor = ProcessingThread(landmarker).start()
    time.sleep(0.5)

    grabbed, frame = cam.read()
    if not grabbed or frame is None:
        print("ERROR: Cannot access webcam.")
        cam.stop()
        processor.stop()
        landmarker.close()
        return

    state = "CALIBRATING"
    coeffs, top_baseline_y, flip_x = run_calibration(cam, processor, screen_w, screen_h)
    if coeffs is None:
        cam.stop()
        processor.stop()
        landmarker.close()
        cv2.destroyAllWindows()
        return

    state = "TRACKING"

    smooth_x = collections.deque(maxlen=SMOOTHING_WINDOW)
    smooth_y = collections.deque(maxlen=SMOOTHING_WINDOW)
    iris_filter_x = OneEuroFilter()
    iris_filter_y = OneEuroFilter()

    right_wink_was_closed = False
    pending_wink_time = None
    blink_counter = 0
    was_both_closed = False
    last_blink_time = 0.0
    action_notice_until = 0.0
    action_notice_text = None

    closed_start_time = None
    is_paused = False

    last_flick_time = 0.0
    prev_filt_lm468_y = None

    last_cursor_x = None
    last_cursor_y = None

    fps_time = time.time()
    fps = 0.0
    frame_count = 0

    print("[Eye Tracker] Running. Press 'q' to quit.")

    try:
        while True:
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                continue

            frame = cv2.flip(frame, 1)
            img_h, img_w = frame.shape[:2]

            processor.submit(frame)
            lm, _ = processor.get_latest()

            frame_count += 1
            elapsed = time.time() - fps_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_time = time.time()

            now = time.time()

            if lm is not None and len(lm) > 477:
                ear_left = compute_ear(lm, L_EYE, img_w, img_h)
                ear_right = compute_ear(lm, R_EYE, img_w, img_h)
                right_wink_ratio = compute_right_wink_ratio(lm)
                right_eye_closed = right_wink_ratio < RIGHT_WINK_THRESHOLD
                both_eyes_closed = ear_left < EAR_THRESHOLD and ear_right < EAR_THRESHOLD

                # Pause only when both eyes are closed.
                if both_eyes_closed:
                    if closed_start_time is None:
                        closed_start_time = now
                    elif now - closed_start_time >= PAUSE_DURATION:
                        is_paused = not is_paused
                        closed_start_time = None
                        state = "PAUSED" if is_paused else "TRACKING"
                        print("[Eye Tracker] Paused." if is_paused else "[Eye Tracker] Resumed.")
                        time.sleep(0.25)
                else:
                    closed_start_time = None

                # Double-blink click (both eyes).
                if both_eyes_closed:
                    blink_counter += 1
                    was_both_closed = True
                else:
                    if was_both_closed and blink_counter >= BLINK_CONSEC_FRAMES and not is_paused:
                        if (now - last_blink_time) <= DOUBLE_BLINK_WINDOW:
                            try:
                                pyautogui.click()
                                print("[Eye Tracker] Double blink -> Click")
                                action_notice_text = "Double Blink Click"
                                action_notice_until = now + 0.8
                            except pyautogui.FailSafeException:
                                print("[Safety] Failsafe triggered. Exiting.")
                                break
                            last_blink_time = 0.0
                        else:
                            last_blink_time = now
                    blink_counter = 0
                    was_both_closed = False

                # Right-eye wink actions (left eye must remain open).
                wink_event = right_eye_closed and not right_wink_was_closed and ear_left >= EAR_THRESHOLD
                if wink_event and not is_paused:
                    if pending_wink_time is not None and (now - pending_wink_time) <= WINK_DOUBLE_WINDOW:
                        try:
                            pyautogui.doubleClick()
                            print("[Eye Tracker] Double wink -> Double click")
                            action_notice_text = "Wink Detected"
                            action_notice_until = now + 0.8
                        except pyautogui.FailSafeException:
                            print("[Safety] Failsafe triggered. Exiting.")
                            break
                        pending_wink_time = None
                    else:
                        pending_wink_time = now
                right_wink_was_closed = right_eye_closed

                # Commit single click if second wink didn't arrive in time.
                if pending_wink_time is not None and (now - pending_wink_time) > WINK_DOUBLE_WINDOW and not is_paused:
                    try:
                        pyautogui.click()
                        print("[Eye Tracker] Wink -> Click")
                        action_notice_text = "Wink Detected"
                        action_notice_until = now + 0.8
                    except pyautogui.FailSafeException:
                        print("[Safety] Failsafe triggered. Exiting.")
                        break
                    pending_wink_time = None

                lm468_x, lm468_y = get_landmark_xy(lm, 468)
                if flip_x:
                    lm468_x = 1.0 - lm468_x
                filt_lm468_x = iris_filter_x.apply(lm468_x, now)
                filt_lm468_y = iris_filter_y.apply(lm468_y, now)

                upward_velocity = 0.0 if prev_filt_lm468_y is None else (prev_filt_lm468_y - filt_lm468_y)
                crossed_top_threshold = (top_baseline_y - filt_lm468_y) >= (FLICK_UP_RATIO * top_baseline_y)
                fast_upward_flick = upward_velocity >= FLICK_UP_VELOCITY_THRESHOLD and filt_lm468_y < top_baseline_y
                if (crossed_top_threshold or fast_upward_flick) and (now - last_flick_time) > FLICK_COOLDOWN and not is_paused:
                    try:
                        pyautogui.hotkey("win", "tab")
                        last_flick_time = now
                        print("[Eye Tracker] Flick up -> Win+Tab")
                        action_notice_text = "Task View"
                        action_notice_until = now + 0.8
                    except pyautogui.FailSafeException:
                        print("[Safety] Failsafe triggered. Exiting.")
                        break
                prev_filt_lm468_y = filt_lm468_y

                if not is_paused:
                    mapped_x, mapped_y = apply_linear_mapping(filt_lm468_x, filt_lm468_y, coeffs)
                    mapped_x = float(np.clip(mapped_x, 0, screen_w - 1))
                    mapped_y = float(np.clip(mapped_y, 0, screen_h - 1))

                    smooth_x.append(mapped_x)
                    smooth_y.append(mapped_y)
                    cursor_x = int(np.mean(smooth_x))
                    cursor_y = int(np.mean(smooth_y))

                    # Move partway toward the target each frame to reduce overall cursor speed.
                    if last_cursor_x is not None and last_cursor_y is not None:
                        cursor_x = int(last_cursor_x + (cursor_x - last_cursor_x) * CURSOR_SPEED_SCALE)
                        cursor_y = int(last_cursor_y + (cursor_y - last_cursor_y) * CURSOR_SPEED_SCALE)

                    if last_cursor_x is None or last_cursor_y is None:
                        should_move = True
                    else:
                        dist = float(np.hypot(cursor_x - last_cursor_x, cursor_y - last_cursor_y))
                        should_move = dist >= DEAD_ZONE_PIXELS

                    if should_move:
                        try:
                            pyautogui.moveTo(cursor_x, cursor_y, _pause=False)
                            last_cursor_x, last_cursor_y = cursor_x, cursor_y
                        except pyautogui.FailSafeException:
                            print("[Safety] Failsafe triggered. Exiting.")
                            break

                draw_iris(frame, lm, L_IRIS, img_w, img_h, (0, 255, 0))
                draw_iris(frame, lm, R_IRIS, img_w, img_h, (0, 255, 0))

                cv2.putText(frame, f"L-EAR: {ear_left:.2f}", (img_w - 150, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
                cv2.putText(frame, f"R-WINK: {right_wink_ratio:.3f}", (img_w - 170, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
            else:
                cv2.putText(frame, "No face detected", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

            event_text = action_notice_text if now < action_notice_until else None
            draw_state_overlay(frame, state, event_text=event_text)
            draw_fps(frame, fps)

            cv2.imshow("Eye Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[Eye Tracker] q pressed. Exiting.")
                break

    except KeyboardInterrupt:
        print("\n[Eye Tracker] Interrupted.")
    finally:
        cam.stop()
        processor.stop()
        landmarker.close()
        cv2.destroyAllWindows()
        print("[Eye Tracker] Shutdown complete.")


if __name__ == "__main__":
    main()
