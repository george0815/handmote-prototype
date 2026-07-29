"""Webcam capture + MediaPipe HandLandmarker (tasks API, VIDEO mode).

VIDEO mode keeps inference synchronous with the capture loop — simpler than
LIVE_STREAM callbacks and the latency is the same when inference is faster
than the frame interval (it is, on this hardware).
"""

import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "hand_landmarker.task",
)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Landmark indices (MediaPipe hand model)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    import urllib.request

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    print(f"downloading hand landmarker model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


@dataclass
class HandResult:
    landmarks: np.ndarray | None  # (21, 3) normalized image coords, or None
    handedness: str | None
    inference_ms: float

    @property
    def ok(self):
        return self.landmarks is not None

    def palm_centroid(self):
        """Mean of wrist + four finger MCPs — much stabler than any fingertip."""
        pts = self.landmarks[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]]
        return pts[:, :2].mean(axis=0)

    def index_tip(self):
        return self.landmarks[INDEX_TIP, :2].copy()

    def hand_scale(self):
        """Wrist→middle-MCP distance: normalizer for gesture metrics so they
        are invariant to hand distance from the camera."""
        d = self.landmarks[MIDDLE_MCP, :2] - self.landmarks[WRIST, :2]
        return float(np.hypot(*d)) + 1e-6


class Camera:
    def __init__(self, index=0, width=640, height=360, fps=60):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # never queue stale frames
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()


class HandTracker:
    def __init__(self, num_hands=1):
        ensure_model()
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()

    def process(self, frame_bgr) -> HandResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.monotonic() - self._t0) * 1000)
        t = time.perf_counter()
        res = self._lm.detect_for_video(img, ts_ms)
        dt_ms = (time.perf_counter() - t) * 1000.0
        if not res.hand_landmarks:
            return HandResult(None, None, dt_ms)
        lms = res.hand_landmarks[0]
        arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        handed = res.handedness[0][0].category_name if res.handedness else None
        return HandResult(arr, handed, dt_ms)

    def close(self):
        self._lm.close()


def draw_landmarks(frame, landmarks, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    pts = [(int(p[0] * w), int(p[1] * h)) for p in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 160, 255), 1, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, color, -1, cv2.LINE_AA)
