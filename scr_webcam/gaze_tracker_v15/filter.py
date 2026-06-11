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

    def reset_derivative(self):
        """Forget velocity history but keep the filtered value.

        Used after a blink hold: the raw signal may jump when tracking
        resumes, and a stale derivative would let the beta term pass that
        jump straight through.
        """
        self._dx = 0.0; self._last_t = None

    def set_mincutoff(self, mincutoff: float):
        self._mincutoff = mincutoff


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

    def reset_derivative(self):
        self._fx.reset_derivative(); self._fy.reset_derivative()

    def set_mincutoff(self, mincutoff: float):
        self._fx.set_mincutoff(mincutoff); self._fy.set_mincutoff(mincutoff)


class SaccadeGatedFilter2D:
    """F8 (v16): One Euro Filter with a fixation/saccade state machine.

    Screen-space gaze velocity drives a two-state machine with hysteresis
    (vel_on > vel_off).  Fixation uses the heavy `fix_mincutoff` so the dot
    sits still; a saccade raises the cutoff to `sac_mincutoff` so the dot
    snaps with the eye instead of trailing it.

    Unit-agnostic: vel_on / vel_off must be in input units per second
    (the caller scales config.SACCADE_VEL_*_FRAC by the screen diagonal).
    """

    def __init__(self, freq: float = 60.0,
                 fix_mincutoff: float = 1.5, sac_mincutoff: float = 4.5,
                 beta: float = 0.02, dcutoff: float = 1.0,
                 vel_on: float = 0.45, vel_off: float = 0.18):
        self._f = OneEuroFilter2D(freq, fix_mincutoff, beta, dcutoff)
        self._fix_mincutoff = fix_mincutoff
        self._sac_mincutoff = sac_mincutoff
        self._vel_on  = vel_on
        self._vel_off = vel_off
        self.in_saccade = False
        self._last_raw: tuple | None = None   # (x, y, t)

    def _velocity(self, x: float, y: float, t: float) -> float:
        if self._last_raw is None or t is None:
            return 0.0
        lx, ly, lt = self._last_raw
        dt = t - lt
        if dt <= 1e-6:
            return 0.0
        return math.hypot(x - lx, y - ly) / dt

    def __call__(self, x: float, y: float, t: float = None):
        vel = self._velocity(x, y, t)
        if t is not None:
            self._last_raw = (x, y, t)

        if self.in_saccade:
            if vel < self._vel_off:
                self.in_saccade = False
                self._f.set_mincutoff(self._fix_mincutoff)
        else:
            if vel > self._vel_on:
                self.in_saccade = True
                self._f.set_mincutoff(self._sac_mincutoff)

        return self._f(x, y, t)

    def reset(self):
        self._f.reset()
        self._f.set_mincutoff(self._fix_mincutoff)
        self.in_saccade = False
        self._last_raw = None

    def reset_derivative(self):
        self._f.reset_derivative()
        self._last_raw = None
