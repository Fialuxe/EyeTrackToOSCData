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
