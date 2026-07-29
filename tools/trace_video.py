"""Per-frame trace of the prototype pipeline over a VIDEO FILE.

Replicates pointer.py's processing exactly — mirror flip, MediaPipe
HandLandmarker (VIDEO mode), palm centroid, One-Euro filter, 1-frame
prediction, region map, invert, gain — but reads frames from a file and uses
the frame index as the clock, so a run is deterministic and can be compared
1-to-1 against the C++ port's trace of the SAME video (dolphin-handmote
fork, HandTracking backend).

Usage: uv run tools/trace_video.py <video> <out.csv>

CSV columns: frame,tracked,out_x,out_y,pinch,fist,mpinch,lm0x,lm0y,lm0z,...
(21*(x,y,z) MediaPipe landmarks, normalized to the mirrored frame).
"""

import csv
import json
import os
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import handmote.tracker as tk
from handmote.filters import OneEuro2D
from handmote.gestures import GestureDetector
from pointer import map_region

MODEL = os.path.join(os.path.dirname(__file__), "..", "models",
                     "hand_landmarker.task")
PALM = [0, 5, 9, 13, 17]  # wrist + finger MCPs


def main():
    video_path, out_path = sys.argv[1], sys.argv[2]

    with open(os.path.join(os.path.dirname(__file__), "..",
                           "calibration.json")) as f:
        cfg = json.load(f)

    cap = cv2.VideoCapture(video_path)
    assert cap.isOpened(), f"cannot open {video_path}"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    lm_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(lm_opts)

    filt = OneEuro2D(cfg["min_cutoff"], cfg["beta"])
    gestures = GestureDetector()
    region = cfg["region"]

    last_pos = last_t = None
    vel = (0.0, 0.0)

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "tracked", "out_x", "out_y",
                    "pinch", "fist", "mpinch"]
                   + [f"lm{i}{c}" for i in range(21) for c in "xyz"])
        frame_no = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = frame_no / fps  # deterministic clock, same as C++ tracer
            frame = cv2.flip(frame, 1)  # mirror: hand right = pointer right
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(img, int(now * 1000))

            if not res.hand_landmarks:
                w.writerow([frame_no, 0] + [""] * (5 + 63))
                frame_no += 1
                continue

            lm = res.hand_landmarks[0]
            raw = (sum(lm[i].x for i in PALM) / 5.0,
                   sum(lm[i].y for i in PALM) / 5.0)

            if cfg["filter_on"]:
                fx, fy = filt.apply(raw[0], raw[1], now)
            else:
                fx, fy = raw
            if last_pos is not None and last_t is not None:
                dt = now - last_t
                if 0 < dt < 0.2:
                    vel = ((fx - last_pos[0]) / dt, (fy - last_pos[1]) / dt)
            last_pos, last_t = (fx, fy), now
            px, py = fx, fy
            if cfg["predict_on"] and fps > 1:
                lead = 1.0 / fps
                px, py = fx + vel[0] * lead, fy + vel[1] * lead

            out_x, out_y = map_region(px, py, region)
            if cfg["invert_x"]:
                out_x = 1.0 - out_x
            if cfg["invert_y"]:
                out_y = 1.0 - out_y
            gn = cfg["gain"]
            out_x = min(1.0, max(0.0, 0.5 + (out_x - 0.5) * gn))
            out_y = min(1.0, max(0.0, 0.5 + (out_y - 0.5) * gn))

            # speed for the gesture freeze, same formula as pointer.py
            speed = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
            arr = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
            hand = tk.HandResult(arr, None, 0.0)
            g = gestures.update(hand, speed)

            w.writerow([frame_no, 1, f"{out_x:.6f}", f"{out_y:.6f}",
                        int(g.pinch), int(g.fist), int(g.mpinch)]
                       + [f"{v:.6f}" for p in lm for v in (p.x, p.y, p.z)])
            frame_no += 1

    print(f"wrote {out_path} ({frame_no} frames)")


if __name__ == "__main__":
    main()
