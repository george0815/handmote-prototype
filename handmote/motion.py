"""Motion synthesis: palm pose → tilt (gravity vector), hand velocity →
swing/shake events → canned accel waveforms. Feeds the DSU server.

Frames: the vision loop hands us landmarks from the MIRRORED camera frame
(image x right, y down, mediapipe z toward-camera-negative). The DSU/DS4
device frame wants accel in g with up = -Y, left = +X, forward = +Z
(toward the screen, i.e. toward the camera).

Tilt is physically derived (games read the gravity direction). Swings are
NOT physically derived: games pattern-match accel waveforms, so we detect
the gesture from velocity and play back a canned attack/peak/ringdown curve
scaled by tracked speed (roadmap decision #4).

update() is called from the vision loop; sample() from the DSU sender
thread at ~100 Hz — a lock guards the tiny shared state.
"""

import math
import threading
import time
from dataclasses import dataclass

import numpy as np

from . import tracker as tk

DEG = 180.0 / math.pi


@dataclass
class MotionConfig:
    flip_roll: bool = False
    flip_pitch: bool = False
    swing_on: float = 2.5       # normalized frame units / s
    swing_off: float = 1.2
    swing_min_g: float = 2.6    # waveform peak at threshold speed
    swing_gain: float = 0.5     # extra g per unit/s above threshold
    swing_max_g: float = 5.0
    shake_freq: float = 5.5     # Hz of emitted shake oscillation
    shake_g: float = 2.5
    swing_style: str = "pulse"  # "pulse" | "waggle" (damped sine burst)
    tilt_smooth: float = 0.25   # EMA factor per vision frame
    log_events: bool = True     # print emitted swings to the console


@dataclass
class Swing:
    t0: float
    direction: np.ndarray       # unit vector, device frame
    peak_g: float
    style: str = "pulse"        # "pulse" | "waggle"
    # attack / zero-cross / ringdown-end offsets (s); ~real Wiimote swing.
    # Real swing accel is jerky: near-instant attack, oscillating ringdown.
    t_attack: float = 0.025
    t_cross: float = 0.12
    t_end: float = 0.30

    def sample(self, t):
        tau = t - self.t0
        if self.style == "waggle":
            # damped sine burst (~2.5 cycles): closer to what a human
            # waggle/swing actually produces than a single clean lobe
            if tau < 0 or tau >= 0.33:
                return None
            a = (self.peak_g * math.exp(-tau / 0.15)
                 * math.sin(2 * math.pi * 7.5 * tau))
            return self.direction * a
        if tau < 0 or tau >= self.t_end:
            return None
        if tau < self.t_attack:
            a = self.peak_g * (tau / self.t_attack)
        elif tau < self.t_cross:
            # fall from peak through zero to the negative overshoot
            f = (tau - self.t_attack) / (self.t_cross - self.t_attack)
            a = self.peak_g * (1.0 - 1.6 * f)
        else:
            f = (tau - self.t_cross) / (self.t_end - self.t_cross)
            a = (-0.7 * self.peak_g * (1.0 - f)
                 * math.cos(2 * math.pi * 9.0 * (tau - self.t_cross)))
        return self.direction * a


@dataclass
class MotionState:
    roll: float = 0.0           # rad, for HUD
    pitch: float = 0.0
    swinging: bool = False
    shaking: bool = False
    last_swing_dir: str = ""


class MotionSynth:
    def __init__(self, cfg: MotionConfig | None = None):
        self.cfg = cfg or MotionConfig()
        self.state = MotionState()
        # When locked, report level gravity + zero gyro (a wiimote at rest)
        # but keep overlaying swing/shake waveforms. Dolphin/games derive
        # cursor orientation from accel, so live palm tilt fights the IR
        # pointer — lock for pointer games, unlock for tilt games.
        self.tilt_lock = False
        self._lock = threading.Lock()
        self._grav = np.array([0.0, -1.0, 0.0])  # device frame, at rest
        self._roll = 0.0
        self._pitch = 0.0
        self._gyro = np.zeros(3)                 # pitch, yaw, roll deg/s
        self._prev_pose_t = None
        self._prev_centroid = None
        self._prev_t = None
        self._vel = np.zeros(3)                  # smoothed, units/s
        self._swing: Swing | None = None
        self._swing_armed = True
        self._flips = []                         # (t, axis) velocity sign flips
        self._prev_vel_sign = np.zeros(3)
        self._shake_until = 0.0

    # ---------------- vision-loop side ----------------

    def update(self, hand: tk.HandResult, t: float):
        lm = hand.landmarks
        self._update_pose(lm, t, hand.handedness)
        self._update_velocity(lm, t)
        with self._lock:
            self.state.roll = self._roll
            self.state.pitch = self._pitch
            self.state.swinging = (self._swing is not None
                                   and self._swing.sample(t) is not None)
            self.state.shaking = t < self._shake_until

    def lost(self):
        """Tracking lost: freeze velocity so we don't fabricate motion."""
        self._prev_centroid = None
        self._vel = np.zeros(3)
        with self._lock:
            self._gyro = np.zeros(3)

    def _update_pose(self, lm, t, handedness):
        cfg = self.cfg
        wrist = lm[tk.WRIST]
        along = lm[tk.MIDDLE_MCP] - wrist            # wrist → fingers
        across = lm[tk.INDEX_MCP] - lm[tk.PINKY_MCP]  # pinky → index

        # pitch: fingers above wrist (image y is down) = pitch up
        pitch = math.atan2(-along[1], math.hypot(along[0], along[2]))
        # roll: how far the across-palm vector tilts out of the image plane
        # (index MCP nearer/farther than pinky MCP); z is mediapipe's
        # relative depth, roughly x-scaled
        roll = math.atan2(across[2], math.hypot(across[0], across[1]))
        if handedness == "Left":
            roll = -roll
        if cfg.flip_roll:
            roll = -roll
        if cfg.flip_pitch:
            pitch = -pitch

        # EMA smoothing — palm orientation from landmarks is noisy
        a = cfg.tilt_smooth
        self._roll += a * (roll - self._roll)
        self._pitch += a * (pitch - self._pitch)

        # Device basis in world coords (world: x=left, y=up, z=forward):
        # pitch p about the left axis, then roll r about the forward axis.
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        cr, sr = math.cos(self._roll), math.sin(self._roll)
        left = np.array([cr, cp * sr, -sp * sr])
        up = np.array([-sr, cp * cr, -sp * cr])
        forward = np.array([0.0, sp, cp])
        # accel = world up expressed in device frame (reaction to gravity),
        # in DSU conventions (up = -Y): ax=g.left, ay=-(g.up), az=g.forward
        g_up = np.array([0.0, 1.0, 0.0])
        grav = np.array([g_up @ left, -(g_up @ up), g_up @ forward])

        # gyro: angular rate from pose deltas
        if self._prev_pose_t is not None:
            dt = t - self._prev_pose_t
            if 0 < dt < 0.2:
                gyro = np.array([
                    (self._pitch - self._last_pitch) / dt * DEG,  # pitch up +
                    0.0,                                          # yaw: none
                    (self._roll - self._last_roll) / dt * DEG,    # roll right +
                ])
                with self._lock:
                    self._gyro = 0.5 * self._gyro + 0.5 * gyro
        self._prev_pose_t = t
        self._last_pitch, self._last_roll = self._pitch, self._roll

        with self._lock:
            self._grav = grav

    def _update_velocity(self, lm, t):
        cfg = self.cfg
        pts = lm[[tk.WRIST, tk.INDEX_MCP, tk.MIDDLE_MCP, tk.RING_MCP,
                  tk.PINKY_MCP]]
        centroid = pts.mean(axis=0)
        if self._prev_centroid is None or self._prev_t is None:
            self._prev_centroid, self._prev_t = centroid, t
            return
        dt = t - self._prev_t
        if dt <= 0 or dt > 0.2:
            self._prev_centroid, self._prev_t = centroid, t
            return
        v = (centroid - self._prev_centroid) / dt
        self._prev_centroid, self._prev_t = centroid, t
        self._vel = 0.5 * self._vel + 0.5 * v
        speed = float(np.linalg.norm(self._vel[:2]))  # z too noisy for speed

        # shake: count velocity sign flips PER AXIS in the last 0.6 s.
        # Same-axis only — pooling axes let a tennis stroke (one X flip +
        # incidental Y flips) read as shake, which then suppressed the swing.
        for axis in (0, 1):
            s = math.copysign(1, self._vel[axis]) if abs(self._vel[axis]) > 0.6 else 0
            if s and self._prev_vel_sign[axis] and s != self._prev_vel_sign[axis]:
                self._flips.append((t, axis))
            if s:
                self._prev_vel_sign[axis] = s
        self._flips = [(ft, ax) for ft, ax in self._flips if t - ft < 0.6]
        for ax in (0, 1):
            if sum(1 for _, a in self._flips if a == ax) >= 3:
                self._shake_until = t + 0.15

        shaking = t < self._shake_until
        # Re-aim a just-launched swing while the stroke develops: the
        # trigger fires early, when direction isn't representative yet
        # (a tennis stroke starts by dropping out of the ready position
        # and read as DOWN); track the growing speed through the attack.
        if self._swing is not None and 0 <= t - self._swing.t0 < 0.08 \
                and speed > cfg.swing_off:
            direction = self._swing_direction()
            peak = min(cfg.swing_min_g + cfg.swing_gain * (speed - cfg.swing_on),
                       cfg.swing_max_g)
            with self._lock:
                self._swing.direction = direction
                self._swing.peak_g = max(self._swing.peak_g, peak)
        # swing: threshold crossing with hysteresis re-arm, suppressed by shake
        if self._swing_armed and speed > cfg.swing_on and not shaking:
            direction = self._swing_direction()
            peak = min(cfg.swing_min_g + cfg.swing_gain * (speed - cfg.swing_on),
                       cfg.swing_max_g)
            with self._lock:
                self._swing = Swing(t, direction, peak, cfg.swing_style)
            self._swing_armed = False
            if cfg.log_events:
                print(f"SWING {self.state.last_swing_dir:5s} "
                      f"{peak:.1f}g {cfg.swing_style} "
                      f"(speed {speed:.1f}, may re-aim)")
        elif not self._swing_armed and speed < cfg.swing_off:
            self._swing_armed = True

    def _swing_direction(self):
        """Dominant motion direction, image frame → device frame.
        image +x (right) → device -X (left is +X); image +y (down) → +Y
        (up is -Y); image -z (toward camera/screen) → +Z (forward)."""
        v = self._vel
        dev = np.array([-v[0], v[1], -v[2] * 0.5])  # damp noisy z
        # device X+ = left, Y+ = down, Z+ = forward
        names = {0: ("RIGHT", "LEFT"), 1: ("UP", "DOWN"), 2: ("BACK", "FWD")}
        dom = int(np.argmax(np.abs(dev)))
        with self._lock:
            self.state.last_swing_dir = names[dom][int(dev[dom] > 0)]
        n = np.linalg.norm(dev)
        return dev / n if n > 0 else np.array([0.0, 0.0, 1.0])

    # ---------------- DSU-thread side ----------------

    def sample(self):
        t = time.perf_counter()
        with self._lock:
            if self.tilt_lock:
                accel = np.array([0.0, -1.0, 0.0])
                gyro = np.zeros(3)
            else:
                accel = self._grav.copy()
                gyro = self._gyro
            swing = self._swing
            if t < self._shake_until + 0.2 and self._shake_until:
                phase = 2 * math.pi * self.cfg.shake_freq * t
                accel[1] += self.cfg.shake_g * math.sin(phase)
        if swing is not None:
            w = swing.sample(t)
            if w is not None:
                accel = accel + w
        return (float(accel[0]), float(accel[1]), float(accel[2]),
                float(gyro[0]), float(gyro[1]), float(gyro[2]))
