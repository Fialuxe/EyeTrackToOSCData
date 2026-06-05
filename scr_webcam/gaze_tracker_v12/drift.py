# =============================================================================
# file    : drift.py
# role    : Detects when calibration has drifted (user moved / head shifted).
#           Watches gaze stability and classifies it as OK / SOFT / HARD.
#
# how_it_works:
#   Every frame: DriftMonitor.update(screen_xy) is called.
#   It keeps a 10-frame position buffer → computes distance from centroid.
#   Those residuals are accumulated in a 90-frame (≈3 s) rolling window.
#   rolling_residual() = mean of those residuals in pixels.
#
# states:
#   OK   : residual < DRIFT_SOFT_PX (120 px)  — normal
#   SOFT : residual ≥ DRIFT_SOFT_PX            — suppress OSC, wait 3 s
#   HARD : residual ≥ DRIFT_HARD_PX (300 px)  — request mini-recalibration
#
# used_by  : main.py _tracking_loop() — state machine transitions
# thresholds defined in: config.py (DRIFT_SOFT_PX, DRIFT_HARD_PX)
# =============================================================================
"""
GazeTracker v12 — drift.py
============================
Drift monitor: rolling residual tracking.

DriftMonitor tracks mean gaze stability and classifies it as OK / SOFT / HARD:
  OK   — normal tracking
  SOFT — suppress OSC output while waiting for convergence
  HARD — request mini-recalibration
"""

import math
from collections import deque

import numpy as np

try:
    from . import config
except ImportError:
    import config


class DriftMonitor:
    """Rolling residual tracker; classifies drift state each frame.

    Usage:
        monitor.update(screen_xy)   # call every frame
        state = monitor.drift_state # 'OK', 'SOFT', 'HARD'
    """
    _HISTORY = 90   # ~3 seconds at 30fps

    def __init__(self):
        self._residuals: deque = deque(maxlen=self._HISTORY)
        self._pos_buf:   deque = deque(maxlen=10)

    def update(self, screen_xy: "tuple[float, float] | None"):
        """Push the current gaze prediction (px) or None for tracking failure."""
        if screen_xy is None:
            return
        x, y = screen_xy
        self._pos_buf.append((x, y))

        if len(self._pos_buf) >= 3:
            pts = np.array(list(self._pos_buf))
            centroid = pts.mean(axis=0)
            r = math.sqrt((x - centroid[0])**2 + (y - centroid[1])**2)
            self._residuals.append(r)

    def rolling_residual(self) -> float:
        """Mean residual (px) over the last _HISTORY frames."""
        if not self._residuals:
            return 0.0
        return float(np.mean(self._residuals))

    @property
    def drift_state(self) -> str:
        """'OK', 'SOFT' (EKF re-converge), or 'HARD' (request recal)."""
        r = self.rolling_residual()
        if r > config.DRIFT_HARD_PX:
            return 'HARD'
        if r > config.DRIFT_SOFT_PX:
            return 'SOFT'
        return 'OK'

    def reset(self):
        self._residuals.clear()
        self._pos_buf.clear()
