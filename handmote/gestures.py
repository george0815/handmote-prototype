"""Gesture detection: index pinch → A, fist or middle pinch → B.

Index and middle pinches are independent, so pinching both fingers to the
thumb holds A+B simultaneously (needed by e.g. Super Mario Galaxy).

All metrics are normalized by hand scale (wrist→middle-MCP distance) so they
don't change with distance from the camera. Each gesture has hysteresis
(separate on/off thresholds) and state changes are gated by hand velocity —
above the speed threshold, gesture state freezes, which kills the pinch
false-positives that fast motion blur causes.
"""

from dataclasses import dataclass

import numpy as np

from . import tracker as tk


class Hysteresis:
    """active when metric < on_below; releases when metric > off_above."""

    def __init__(self, on_below, off_above):
        self.on_below = on_below
        self.off_above = off_above
        self.active = False

    def update(self, metric, frozen=False):
        if frozen:
            # Block activations (motion-blur false positives), but allow a
            # DECISIVE release: bowling lets go of B at max hand speed, so
            # a fully opened hand must register even mid-swing.
            if self.active and metric > self.off_above * 1.6:
                self.active = False
            return self.active
        if self.active:
            if metric > self.off_above:
                self.active = False
        else:
            if metric < self.on_below:
                self.active = True
        return self.active


@dataclass
class GestureState:
    pinch: bool = False
    fist: bool = False
    mpinch: bool = False  # thumb+middle pinch — second B source, chords with pinch for A+B
    pinch_metric: float = 0.0
    fist_metric: float = 0.0
    mpinch_metric: float = 0.0
    frozen: bool = False


class GestureDetector:
    def __init__(
        self,
        pinch_on=0.40,
        pinch_off=0.60,
        fist_on=1.10,
        fist_off=1.35,
        freeze_speed=1.5,  # normalized frame units / second
    ):
        self._pinch = Hysteresis(pinch_on, pinch_off)
        self._mpinch = Hysteresis(pinch_on, pinch_off)
        self._fist = Hysteresis(fist_on, fist_off)
        self.freeze_speed = freeze_speed

    def update(self, hand: tk.HandResult, speed: float) -> GestureState:
        lm = hand.landmarks
        scale = hand.hand_scale()

        pinch_d = float(np.hypot(*(lm[tk.THUMB_TIP, :2] - lm[tk.INDEX_TIP, :2])))
        pinch_metric = pinch_d / scale

        mpinch_d = float(np.hypot(*(lm[tk.THUMB_TIP, :2] - lm[tk.MIDDLE_TIP, :2])))
        mpinch_metric = mpinch_d / scale

        tips = lm[[tk.INDEX_TIP, tk.MIDDLE_TIP, tk.RING_TIP, tk.PINKY_TIP], :2]
        wrist = lm[tk.WRIST, :2]
        fist_metric = float(np.linalg.norm(tips - wrist, axis=1).mean()) / scale

        frozen = speed > self.freeze_speed
        # A fist curls the fingers, which also shrinks thumb-fingertip
        # distances; don't let a fist read as a pinch.
        fist = self._fist.update(fist_metric, frozen)
        pinch = self._pinch.update(pinch_metric, frozen or fist) and not fist
        mpinch = self._mpinch.update(mpinch_metric, frozen or fist) and not fist

        return GestureState(pinch, fist, mpinch,
                            pinch_metric, fist_metric, mpinch_metric, frozen)

    def release_all(self):
        self._pinch.active = False
        self._mpinch.active = False
        self._fist.active = False
