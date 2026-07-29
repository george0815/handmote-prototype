"""One-Euro filter (Casiez et al. 2012).

Two tunables: min_cutoff (jitter at rest — lower = smoother/laggier) and
beta (lag during motion — higher = snappier when moving fast).
"""

import math


class _LowPass:
    def __init__(self):
        self.y = None

    def apply(self, x, alpha):
        if self.y is None:
            self.y = x
        else:
            self.y = alpha * x + (1.0 - alpha) * self.y
        return self.y


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t = None

    def reset(self):
        self._x = _LowPass()
        self._dx = _LowPass()
        self._t = None

    def apply(self, x, t):
        if self._t is None:
            self._t = t
            self._dx.apply(0.0, 1.0)
            return self._x.apply(x, 1.0)
        dt = t - self._t
        if dt <= 0.0:
            return self._x.y
        self._t = t
        prev = self._x.y
        dx = (x - prev) / dt
        edx = self._dx.apply(dx, _alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x.apply(x, _alpha(cutoff, dt))


class OneEuro2D:
    """Convenience pair of filters for an (x, y) point, with shared params."""

    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.fx = OneEuro(min_cutoff, beta, d_cutoff)
        self.fy = OneEuro(min_cutoff, beta, d_cutoff)

    @property
    def min_cutoff(self):
        return self.fx.min_cutoff

    @min_cutoff.setter
    def min_cutoff(self, v):
        self.fx.min_cutoff = self.fy.min_cutoff = max(0.05, v)

    @property
    def beta(self):
        return self.fx.beta

    @beta.setter
    def beta(self, v):
        self.fx.beta = self.fy.beta = max(0.0, v)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def apply(self, x, y, t):
        return self.fx.apply(x, t), self.fy.apply(y, t)
