# =============================================================================
# file    : smooth.py
# role    : Signal smoothing filters used throughout the pipeline.
#
# classes:
#   OneEuroFilter      : adaptive low-pass filter for a single scalar.
#                        At rest (small velocity) → heavy smoothing (low cutoff).
#                        During fast movement → responsive (high cutoff).
#                        Used in estimate.py for sphere-model yaw/pitch angles
#                        and in main.py for final screen (x,y) coordinates.
#
#   OneEuroFilterVec2  : same filter for a 2-D signal (x, y together).
#                        Drop-in replacement for AdaptiveEMAFilter.
#
#   AdaptiveEMAFilter  : simpler velocity-adaptive EMA.  Blends slow and fast
#                        alpha based on displacement magnitude.
#
#   BBoxStabilizer     : plain EMA for bounding-box (x,y,w,h) jitter reduction.
#
#   ReliabilityEstimator : computes a [0,1] score from velocity variance.
#                          Calibration phase collects reference statistics;
#                          runtime variance above p95 drives score toward 0.
#
# tuning (in config.py):
#   OEF_MINCUTOFF_HZ / OEF_BETA      : sphere-model angle filter
#   OEF_SCREEN_MINCUTOFF / BETA       : screen coordinate filter
# =============================================================================
"""
Output smoothing (smooth)
=========================
Stabilizes raw screen coordinates and computes a reliability score.

Used by main.py in the tracking loop after calibrate.predict() produces
raw (x, y) coordinates. These classes reduce jitter and provide a
confidence measure for downstream consumers (e.g., OSC receivers).
"""

import numpy as np
import math
from collections import deque


# ──────────────────────────────────────────────────────────────────────
# One Euro Filter  (Casiez et al., CHI 2012)
# ──────────────────────────────────────────────────────────────────────
class OneEuroFilter:
    """Adaptive low-pass filter for scalar real-time signals.

    At rest (small velocity) the cutoff drops to ``mincutoff`` → very smooth.
    During fast movement the cutoff rises with velocity → no lag on saccades.

    Args:
        freq:      Nominal sample rate (Hz). Overridden frame-by-frame when
                   a real timestamp is supplied.
        mincutoff: Cutoff frequency (Hz) when the signal is stationary.
                   Lower = more jitter suppression.  Typical: 0.5–2.0.
        beta:      Speed coefficient.  Higher = less lag during fast change.
                   Unit matches the signal: use ~0.05 for degree-values,
                   ~0.007 for pixel-values.
        dcutoff:   Cutoff for the derivative low-pass (Hz).  Default 1.0 is
                   usually fine — it smooths out noisy velocity estimates.
    """

    def __init__(self, freq: float = 60.0, mincutoff: float = 1.0,
                 beta: float = 0.05, dcutoff: float = 1.0):
        self._freq      = max(freq, 1e-9)
        self._mincutoff = mincutoff
        self._beta      = beta
        self._dcutoff   = dcutoff
        self._x:    float | None = None
        self._dx:   float = 0.0
        self._last_t: float | None = None

    def _alpha(self, cutoff: float) -> float:
        te  = 1.0 / self._freq
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, t: float = None) -> float:
        # Update rate estimate from real timestamp when available
        if t is not None and self._last_t is not None:
            dt = t - self._last_t
            if dt > 1e-6:
                self._freq = 1.0 / dt
        if t is not None:
            self._last_t = t

        # Derivative (velocity) with derivative low-pass
        dx_raw    = (x - self._x) * self._freq if self._x is not None else 0.0
        ad        = self._alpha(self._dcutoff)
        self._dx  = ad * dx_raw + (1.0 - ad) * self._dx

        # Adaptive cutoff and main filter
        cutoff    = self._mincutoff + self._beta * abs(self._dx)
        ax        = self._alpha(cutoff)
        self._x   = ax * x + (1.0 - ax) * (self._x if self._x is not None else x)
        return self._x  # type: ignore[return-value]

    def reset(self):
        self._x = None; self._dx = 0.0; self._last_t = None


class OneEuroFilterVec2:
    """One Euro Filter for 2-D signals (e.g. yaw+pitch angles, screen x+y).

    Provides an ``update(x, y, t=None)`` method that matches the interface of
    ``AdaptiveEMAFilter.update()`` so the two are drop-in replacements.
    """

    def __init__(self, freq: float = 60.0, mincutoff: float = 1.0,
                 beta: float = 0.05, dcutoff: float = 1.0):
        self._fx = OneEuroFilter(freq, mincutoff, beta, dcutoff)
        self._fy = OneEuroFilter(freq, mincutoff, beta, dcutoff)

    def __call__(self, x: float, y: float, t: float = None):
        return self._fx(x, t), self._fy(y, t)

    def update(self, x: float, y: float, t: float = None):
        return self(x, y, t)

    def reset(self):
        self._fx.reset(); self._fy.reset()


class AdaptiveEMAFilter:
    """Velocity-adaptive exponential moving average for 2D coordinates.

    Blends between a slow alpha (heavy smoothing for small movements)
    and a fast alpha (responsive tracking for large movements) based on
    the displacement magnitude relative to ``vel_threshold_px``.

    Called by ``main._tracking_loop()`` on every frame after
    ``GazeCalibrator.predict()`` returns a new screen coordinate.
    """

    def __init__(self, alpha_slow=0.2, alpha_fast=0.9, vel_threshold_px=40.0):
        self.alpha_slow = alpha_slow; self.alpha_fast = alpha_fast
        self.vel_thr = vel_threshold_px; self.pos = None

    def reset(self):
        self.pos = None

    def update(self, x, y):
        """Return smoothed (x, y) given a new raw observation."""
        if self.pos is None: self.pos = np.array([x,y],np.float32); return x,y
        new = np.array([x,y],np.float32)
        t = min(1.0, float(np.linalg.norm(new-self.pos))/self.vel_thr)
        alpha = self.alpha_slow + t*(self.alpha_fast-self.alpha_slow)
        self.pos = alpha*new + (1-alpha)*self.pos
        return float(self.pos[0]), float(self.pos[1])


class BBoxStabilizer:
    """Simple EMA filter for bounding-box coordinates (x, y, w, h).

    Prevents the face detection rectangle from jittering between frames.
    """

    def __init__(self, alpha=0.40): self.alpha=alpha; self.bbox=None

    def update(self, b):
        """Return smoothed bounding box given a new raw detection."""
        if self.bbox is None: self.bbox = np.array(b,np.float32)
        else: self.bbox = self.alpha*np.array(b,np.float32)+(1-self.alpha)*self.bbox
        return [int(v) for v in self.bbox]


class ReliabilityEstimator:
    """Velocity-variance-based reliability score in [0, 1].

    During calibration, ``add_calibration_sample()`` collects velocity
    statistics. After ``finalize_normalization()``, the 95th-percentile
    velocity variance becomes the reference; runtime variance above this
    threshold drives the score toward 0.

    Called by ``main._tracking_loop()`` on every frame to produce the
    reliability value sent via OSC alongside gaze coordinates.
    """

    N_WINDOW = 12

    def __init__(self):
        self._hist = deque(maxlen=self.N_WINDOW)
        self._calib_vel = []; self._p95_vel = 4.0; self.is_normalized = False

    def _vel_var(self):
        if len(self._hist)<2: return 0.0
        h=list(self._hist)
        return float(np.var([math.hypot(h[i+1][0]-h[i][0],h[i+1][1]-h[i][1]) for i in range(len(h)-1)]))

    def add_calibration_sample(self, yaw, pitch):
        """Record a (yaw, pitch) sample during calibration."""
        self._hist.append((yaw,pitch)); self._calib_vel.append(self._vel_var())

    def finalize_normalization(self):
        """Compute the p95 velocity-variance threshold from calibration data."""
        if len(self._calib_vel)>=10:
            self._p95_vel = max(float(np.percentile(self._calib_vel,95)),0.01)
        self.is_normalized=True
        print(f"[Reliability] p95_vel={self._p95_vel:.3f} (n={len(self._calib_vel)})")

    def update(self, yaw, pitch):
        """Return a reliability score in [0, 1] for the current frame."""
        self._hist.append((yaw,pitch))
        return float(max(0.0, 1.0 - min(1.0, self._vel_var()/self._p95_vel)))

    def norm_params(self):
        """Return normalization parameters for serialization."""
        return {'p95_vel':self._p95_vel,'is_normalized':self.is_normalized}

    def load_norm_params(self,d):
        """Restore normalization parameters from a saved dict."""
        self._p95_vel=d.get('p95_vel',self._p95_vel); self.is_normalized=d.get('is_normalized',False)
