#!/usr/bin/env python3
"""Phase 0 spike: webcam → MediaPipe Hands → landmarks + FPS overlay.

Acceptance: 21 landmarks rendered live at ≥ 30 fps, < 50% of one core.

    uv run spike.py                 # live window, q/ESC quits
    uv run spike.py --headless 10   # run 10 s, print fps / inference / CPU
"""

import argparse
import os
import time

import cv2

from handmote import tracker as tk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--headless", type=float, default=0.0, metavar="SECONDS",
                    help="no window; run N seconds and print stats")
    args = ap.parse_args()

    cam = tk.Camera(args.camera, args.width, args.height, args.fps)
    print(f"camera: {cam.width}x{cam.height} @ {cam.fps:g} fps (requested "
          f"{args.width}x{args.height} @ {args.fps})")
    tracker = tk.HandTracker()

    frames = 0
    detected = 0
    infer_ms_sum = 0.0
    fps = 0.0
    t_start = time.perf_counter()
    t_fps = t_start
    n_fps = 0
    cpu0 = os.times()

    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("camera read failed")
                break
            frame = cv2.flip(frame, 1)  # selfie view
            hand = tracker.process(frame)

            frames += 1
            n_fps += 1
            infer_ms_sum += hand.inference_ms
            if hand.ok:
                detected += 1
            now = time.perf_counter()
            if now - t_fps >= 0.5:
                fps = n_fps / (now - t_fps)
                t_fps, n_fps = now, 0

            if args.headless:
                if now - t_start >= args.headless:
                    break
                continue

            if hand.ok:
                tk.draw_landmarks(frame, hand.landmarks)
            hud = f"{fps:5.1f} fps  infer {hand.inference_ms:4.1f} ms  " \
                  f"hand: {hand.handedness or '--'}"
            cv2.putText(frame, hud, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow("handmote spike", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        wall = time.perf_counter() - t_start
        cpu1 = os.times()
        cpu = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()
        if frames:
            print(f"frames: {frames}  avg fps: {frames / wall:.1f}  "
                  f"avg inference: {infer_ms_sum / frames:.1f} ms")
            print(f"hand detected in {100 * detected / frames:.0f}% of frames")
            print(f"CPU: {100 * cpu / wall:.0f}% of one core")


if __name__ == "__main__":
    main()
