# =============================================================================
# file    : filter.py
# role    : One Euro Filter (Casiez et al., CHI 2012).
#           Adaptive low-pass: heavy smoothing at rest, responsive on saccades.
# =============================================================================
"""GazeTracker v13 — filter.py"""

import math


class OneEuroFilter:
    """Adaptive low-pass filter for a scalar real-time signal."""

    def __init__(self, freq: float = 60.0, mincutoff: float = 1.0,
                 beta: float = 0.05, dcutoff: float = 1.0):
        self._freq      = max(freq, 1e-9)
        self._mincutoff = mincutoff
        self._beta      = beta
        self._dcutoff   = dcutoff
        self._x:  float | None = None
        self._dx: float        = 0.0
        self._last_t: float | None = None

    def _alpha(self, cutoff: float) -> float:
        te  = 1.0 / self._freq
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, t: float = None) -> float:
        if t is not None and self._last_t is not None:
            dt = t - self._last_t
            if dt > 1e-6:
                self._freq = 1.0 / dt
        if t is not None:
            self._last_t = t

        dx_raw   = (x - self._x) * self._freq if self._x is not None else 0.0
        ad       = self._alpha(self._dcutoff)
        self._dx = ad * dx_raw + (1.0 - ad) * self._dx

        cutoff  = self._mincutoff + self._beta * abs(self._dx)
        ax      = self._alpha(cutoff)
        self._x = ax * x + (1.0 - ax) * (self._x if self._x is not None else x)
        return self._x  # type: ignore[return-value]

    def reset(self):
        self._x = None; self._dx = 0.0; self._last_t = None


class OneEuroFilter2D:
    """One Euro Filter for a 2-D signal (e.g. screen x+y, yaw+pitch)."""

    def __init__(self, freq: float = 60.0, mincutoff: float = 1.0,
                 beta: float = 0.05, dcutoff: float = 1.0):
        self._fx = OneEuroFilter(freq, mincutoff, beta, dcutoff)
        self._fy = OneEuroFilter(freq, mincutoff, beta, dcutoff)

    def __call__(self, x: float, y: float, t: float = None):
        return self._fx(x, t), self._fy(y, t)

    def reset(self):
        self._fx.reset(); self._fy.reset()
