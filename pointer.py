#!/usr/bin/env python3
"""Hand tracker → virtual pad. Pointer: hand position → absolute axes.
Buttons: index pinch → A, fist or middle-finger pinch → B (pinch
index+middle together for A+B). Motion: swing/shake detections → extra
pad buttons and palm tilt → RX/RY axes, for Dolphin's Motion Simulation
groups (bind swing/shake/tilt there; leave Motion Input/IMU unbound —
games reject raw synthetic accel, see README findings).

    uv run pointer.py                    # uinput backend (needs /dev/uinput)
    uv run pointer.py --backend pipe     # Dolphin pipe backend (no perms)

Keys (in the preview window):
    c      calibrate: sweep your hand over the area you want to use (4 s)
    r      reset active region to default
    o      pointer source: index fingertip <-> palm centroid
    f      toggle One-Euro filter        p  toggle 1-frame prediction
    1/2    min_cutoff down/up            3/4  beta down/up
    5/6    swing threshold down/up       7/8  swing strength down/up
    9/0    pointer gain down/up (in-game sensitivity)
    i      invert pointer Y              u  invert pointer X
           (fix in-GAME feel; the config preview may then look wrong)
    w      swing style: pulse <-> waggle (damped sine burst)
    z      flip tilt roll sign           x  flip tilt pitch sign
    t      toggle tilt lock (lock for pointer games, unlock for tilt
           games — live tilt rotates the simulated wiimote and its cursor)
    m      toggle motion events (swing/shake buttons). OFF by default:
           fast pointer moves read as swings, and a simulated swing
           physically throws the cursor. Arm it for sports games.
    q/ESC  quit

Settings persist in calibration.json next to this script.
"""

import argparse
import json
import os
import time

import cv2

from handmote import tracker as tk
from handmote.bridge import Bridge
from handmote.dsu import DSUServer
from handmote.filters import OneEuro2D
from handmote.gestures import GestureDetector
from handmote.motion import MotionConfig, MotionSynth
from handmote.pads import make_pad, PipePad

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "calibration.json")
DEFAULT_REGION = (0.20, 0.25, 0.80, 0.75)  # x0, y0, x1, y1 (normalized)
SWING_BUTTONS = ("SW_UP", "SW_DOWN", "SW_LEFT", "SW_RIGHT",
                 "SW_FWD", "SW_BACK")
TILT_FULL_RAD = 1.0  # palm angle (rad) that maps to full tilt deflection
LOSS_RELEASE_S = 0.3  # release buttons this long after tracking loss
CALIB_SECONDS = 4.0


def load_config():
    cfg = {
        "region": DEFAULT_REGION,
        "pointer_source": "index",
        "min_cutoff": 1.0,
        "beta": 0.5,
        "filter_on": True,
        "predict_on": True,
        "flip_roll": False,
        "flip_pitch": False,
        "tilt_lock": True,
        "swing_on": 2.2,
        "swing_min_g": 2.6,
        "swing_style": "pulse",
        "motion_events": False,
        "invert_x": False,
        "invert_y": False,
        "gain": 1.0,
    }
    try:
        with open(CONFIG_PATH) as f:
            cfg.update(json.load(f))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg):
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def map_region(px, py, region):
    x0, y0, x1, y1 = region
    x = (px - x0) / max(1e-6, x1 - x0)
    y = (py - y0) / max(1e-6, y1 - y0)
    return min(1.0, max(0.0, x)), min(1.0, max(0.0, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["uinput", "pipe", "none"],
                    default="uinput")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-dsu", action="store_true",
                    help="disable the DSU motion server")
    ap.add_argument("--dsu-port", type=int, default=26760)
    ap.add_argument("--no-bridge", action="store_true",
                    help="disable the fork HandTracking UDP bridge")
    args = ap.parse_args()

    cfg = load_config()
    cam = tk.Camera(args.camera, args.width, args.height, args.fps)
    print(f"camera: {cam.width}x{cam.height} @ {cam.fps:g} fps")
    tracker = tk.HandTracker()
    pad = make_pad(args.backend)
    if isinstance(pad, PipePad):
        print(f"pipe: {pad.path} (Dolphin must be started AFTER this, or "
              f"refresh devices in its controller settings)")
    gestures = GestureDetector()
    filt = OneEuro2D(cfg["min_cutoff"], cfg["beta"])
    motion = MotionSynth(MotionConfig(flip_roll=cfg["flip_roll"],
                                      flip_pitch=cfg["flip_pitch"],
                                      swing_on=cfg["swing_on"],
                                      swing_min_g=cfg["swing_min_g"],
                                      swing_style=cfg["swing_style"]))
    motion.tilt_lock = cfg["tilt_lock"]
    bridge = None if args.no_bridge else Bridge()
    if bridge:
        print("HandTracking bridge -> 127.0.0.1:26762 "
              "(dolphin-handmote fork backend)")
    dsu = None
    if not args.no_dsu:
        dsu = DSUServer(motion.sample, port=args.dsu_port)
        print(f"DSU motion server on 127.0.0.1:{args.dsu_port} "
              f"(Dolphin: Alternate Input Sources)")

    region = list(cfg["region"])
    last_out = (0.5, 0.5)  # last shaped pad output (for loss packets)
    last_pos = None       # last filtered pointer (normalized frame coords)
    last_t = None
    vel = (0.0, 0.0)
    last_seen = 0.0
    buttons = {n: False for n in ("A", "B", "SHAKE") + SWING_BUTTONS}
    calib_until = 0.0
    calib_pts = []
    fps, n_fps, t_fps = 0.0, 0, time.perf_counter()
    swing_fwd_latch = False  # B held during a swing = throw → Swing Forward

    def set_button(name, val):
        if buttons[name] != val:
            buttons[name] = val
            pad.set_button(name, val)

    try:
        while True:
            frame = cam.read()
            if frame is None:
                print("camera read failed")
                break
            t_frame = time.perf_counter()
            frame = cv2.flip(frame, 1)  # mirror: hand right = pointer right
            hand = tracker.process(frame)
            now = time.perf_counter()

            if hand.ok:
                last_seen = now
                raw = (hand.index_tip() if cfg["pointer_source"] == "index"
                       else hand.palm_centroid())
                raw = (float(raw[0]), float(raw[1]))

                if calib_until:
                    calib_pts.append(raw)
                    if now >= calib_until:
                        xs = [p[0] for p in calib_pts]
                        ys = [p[1] for p in calib_pts]
                        m = 0.02  # small margin so edges stay reachable
                        region = [min(xs) + m, min(ys) + m,
                                  max(xs) - m, max(ys) - m]
                        cfg["region"] = region
                        save_config(cfg)
                        calib_until, calib_pts = 0.0, []
                        print(f"calibrated region: "
                              f"{[f'{v:.2f}' for v in region]}")

                if cfg["filter_on"]:
                    fx, fy = filt.apply(raw[0], raw[1], now)
                else:
                    fx, fy = raw

                if last_pos is not None and last_t is not None:
                    dt = now - last_t
                    if 0 < dt < 0.2:
                        vel = ((fx - last_pos[0]) / dt,
                               (fy - last_pos[1]) / dt)
                last_pos, last_t = (fx, fy), now

                px, py = fx, fy
                if cfg["predict_on"] and fps > 1:
                    lead = 1.0 / fps  # one frame ahead
                    px, py = fx + vel[0] * lead, fy + vel[1] * lead

                out_x, out_y = map_region(px, py, region)
                # output shaping: trust the GAME, not the config preview —
                # Dolphin's camera sim sits between the axes and the cursor
                if cfg["invert_x"]:
                    out_x = 1.0 - out_x
                if cfg["invert_y"]:
                    out_y = 1.0 - out_y
                gn = cfg["gain"]
                out_x = min(1.0, max(0.0, 0.5 + (out_x - 0.5) * gn))
                out_y = min(1.0, max(0.0, 0.5 + (out_y - 0.5) * gn))
                pad.set_pointer(out_x, out_y)
                last_out = (out_x, out_y)

                speed = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
                g = gestures.update(hand, speed)
                set_button("A", g.pinch)
                set_button("B", g.fist or g.mpinch)
                motion.update(hand, now)

                # motion events → Motion Simulation bindings: Dolphin
                # synthesizes the arc-shaped accel games actually check for
                ms = motion.state
                armed = cfg["motion_events"]
                # Bowling-style throws (B held) read as DOWN in the image
                # plane; the toward-camera component lives on the depth
                # axis, too noisy to trust. B during the swing = throw.
                if not ms.swinging:
                    swing_fwd_latch = False
                elif buttons["B"]:
                    swing_fwd_latch = True
                active = None
                if armed and ms.swinging:
                    active = ("SW_FWD" if swing_fwd_latch
                              else f"SW_{ms.last_swing_dir}")
                for n in SWING_BUTTONS:
                    set_button(n, n == active)
                set_button("SHAKE", armed and ms.shaking)
                if motion.tilt_lock:
                    pad.set_tilt(0.0, 0.0)
                else:
                    clamp = lambda v: max(-1.0, min(1.0, v / TILT_FULL_RAD))
                    pad.set_tilt(clamp(ms.roll), clamp(ms.pitch))
                if bridge:
                    swing_dir = None
                    if armed and ms.swinging:
                        swing_dir = ("FWD" if swing_fwd_latch
                                     else ms.last_swing_dir)
                    roll_out = 0.0 if motion.tilt_lock else ms.roll
                    pitch_out = 0.0 if motion.tilt_lock else ms.pitch
                    bridge.send(out_x, out_y, roll_out, pitch_out,
                                tracking=True, pinch=g.pinch,
                                mpinch=g.mpinch, fist=g.fist,
                                shake=armed and ms.shaking,
                                swing_dir=swing_dir)
            else:
                # hold last pointer position; release buttons after a beat
                filt.reset()
                vel = (0.0, 0.0)
                motion.lost()
                if any(buttons.values()):
                    if now - last_seen > LOSS_RELEASE_S:
                        gestures.release_all()
                        for n in buttons:
                            set_button(n, False)
                        pad.set_tilt(0.0, 0.0)
                if bridge:
                    hx, hy = last_out if last_pos is not None else (0.5, 0.5)
                    bridge.send(hx, hy, 0.0, 0.0, tracking=False)
                g = None

            pipeline_ms = (time.perf_counter() - t_frame) * 1000.0
            n_fps += 1
            if now - t_fps >= 0.5:
                fps, n_fps, t_fps = n_fps / (now - t_fps), 0, now

            if args.no_preview:
                continue

            h, w = frame.shape[:2]
            if hand.ok:
                tk.draw_landmarks(frame, hand.landmarks)
                cv2.circle(frame, (int(last_pos[0] * w), int(last_pos[1] * h)),
                           6, (255, 0, 255), 2, cv2.LINE_AA)
            x0, y0, x1, y1 = region
            cv2.rectangle(frame, (int(x0 * w), int(y0 * h)),
                          (int(x1 * w), int(y1 * h)), (255, 200, 0), 1)
            if calib_until:
                cv2.putText(frame, f"CALIBRATING - sweep hand "
                            f"({calib_until - now:.1f}s)", (8, h - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            status = "TRACKING" if hand.ok else "LOST"
            color = (0, 255, 0) if hand.ok else (0, 0, 255)
            hud1 = (f"{fps:5.1f} fps  infer {hand.inference_ms:4.1f} ms  "
                    f"pipe {pipeline_ms:4.1f} ms  {status}")
            hud2 = (f"src:{cfg['pointer_source']}  "
                    f"filter:{'on' if cfg['filter_on'] else 'OFF'}"
                    f"(mc={filt.min_cutoff:.2f} b={filt.beta:.2f})  "
                    f"pred:{'on' if cfg['predict_on'] else 'OFF'}  "
                    f"gain:{cfg['gain']:.2f}"
                    f"{' invY' if cfg['invert_y'] else ''}"
                    f"{' invX' if cfg['invert_x'] else ''}")
            if g:
                hud2 += (f"  A:{'#' if g.pinch else '.'}"
                         f" B:{'#' if g.fist or g.mpinch else '.'}"
                         f"{'  [frozen]' if g.frozen else ''}")
            if isinstance(pad, PipePad) and not pad.connected:
                hud2 += "  pipe:WAITING"
            cv2.putText(frame, hud1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, color, 1, cv2.LINE_AA)
            cv2.putText(frame, hud2, (8, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
            ms = motion.state
            hud3 = ("motion ON " if cfg["motion_events"]
                    else "motion OFF (m)")
            hud3 += "  tilt " + ("LOCKED (t)" if motion.tilt_lock else
                                 f"roll {ms.roll * 57.3:+4.0f} "
                                 f"pitch {ms.pitch * 57.3:+4.0f}")
            hud3 += f"  sw>{motion.cfg.swing_on:.1f}"
            if dsu:
                hud3 += f"  DSU:{dsu.client_count}"
            if ms.swinging:
                hud3 += f"  SWING {ms.last_swing_dir}"
            if ms.shaking:
                hud3 += "  SHAKE"
            cv2.putText(frame, hud3, (8, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("handmote pointer", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("c"):
                calib_until, calib_pts = time.perf_counter() + CALIB_SECONDS, []
            elif key == ord("r"):
                region = list(DEFAULT_REGION)
                cfg["region"] = region
            elif key == ord("o"):
                cfg["pointer_source"] = ("palm" if cfg["pointer_source"] ==
                                         "index" else "index")
                filt.reset()
            elif key == ord("f"):
                cfg["filter_on"] = not cfg["filter_on"]
                filt.reset()
            elif key == ord("p"):
                cfg["predict_on"] = not cfg["predict_on"]
            elif key == ord("z"):
                cfg["flip_roll"] = motion.cfg.flip_roll = \
                    not motion.cfg.flip_roll
            elif key == ord("x"):
                cfg["flip_pitch"] = motion.cfg.flip_pitch = \
                    not motion.cfg.flip_pitch
            elif key == ord("t"):
                cfg["tilt_lock"] = motion.tilt_lock = not motion.tilt_lock
            elif key == ord("5"):
                cfg["swing_on"] = motion.cfg.swing_on = \
                    max(0.8, motion.cfg.swing_on / 1.15)
            elif key == ord("6"):
                cfg["swing_on"] = motion.cfg.swing_on = \
                    motion.cfg.swing_on * 1.15
            elif key == ord("7"):
                cfg["swing_min_g"] = motion.cfg.swing_min_g = \
                    max(1.0, motion.cfg.swing_min_g / 1.15)
            elif key == ord("8"):
                cfg["swing_min_g"] = motion.cfg.swing_min_g = \
                    min(5.0, motion.cfg.swing_min_g * 1.15)
            elif key == ord("m"):
                cfg["motion_events"] = not cfg["motion_events"]
            elif key == ord("i"):
                cfg["invert_y"] = not cfg["invert_y"]
            elif key == ord("u"):
                cfg["invert_x"] = not cfg["invert_x"]
            elif key == ord("9"):
                cfg["gain"] = max(0.3, cfg["gain"] / 1.15)
            elif key == ord("0"):
                cfg["gain"] = min(3.0, cfg["gain"] * 1.15)
            elif key == ord("w"):
                cfg["swing_style"] = motion.cfg.swing_style = \
                    ("waggle" if motion.cfg.swing_style == "pulse"
                     else "pulse")
            elif key == ord("1"):
                filt.min_cutoff /= 1.3
            elif key == ord("2"):
                filt.min_cutoff *= 1.3
            elif key == ord("3"):
                filt.beta /= 1.3
            elif key == ord("4"):
                filt.beta *= 1.3
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                cfg["min_cutoff"] = filt.min_cutoff
                cfg["beta"] = filt.beta
    finally:
        save_config(cfg)
        for n in buttons:
            pad.set_button(n, False)
        if bridge:
            bridge.send(0.5, 0.5, 0.0, 0.0, tracking=False)
            bridge.close()
        pad.close()
        if dsu:
            dsu.close()
        cam.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
