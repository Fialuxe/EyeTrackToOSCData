# =============================================================================
# file    : screen.py
# role    : ScreenPlane — converts GazeRays to screen pixels.
#
# v13 vs v12:
#   - SCKG / 5-param construction removed; physical model only
#   - Constructed directly from (P_TL, e_x, e_y) produced by
#     geometry.screen_plane_from_physical()
# =============================================================================
"""GazeTracker v13 — screen.py"""

import math
import numpy as np

try:
    from .geometry import GazeRay, ray_to_screen_frac
except ImportError:
    from geometry import GazeRay, ray_to_screen_frac


class ScreenPlane:
    """Calibrated screen plane for gaze ray → pixel projection.

    Constructed once from physical screen geometry; queried every frame.
    All coordinates in mm, camera space (+X right, +Y down, +Z toward user).
    Camera is at origin, screen is at Z < 0 (in front of camera).
    """

    def __init__(self, P_TL: np.ndarray, e_x: np.ndarray, e_y: np.ndarray,
                 W_px: int, H_px: int):
        self._P_TL    = np.asarray(P_TL, dtype=np.float64)
        self._e_x     = np.asarray(e_x,  dtype=np.float64)
        self._e_y     = np.asarray(e_y,  dtype=np.float64)
        self._W_px    = W_px
        self._H_px    = H_px
        ex_n = self._e_x / (np.linalg.norm(self._e_x) + 1e-9)
        ey_n = self._e_y / (np.linalg.norm(self._e_y) + 1e-9)
        n    = np.cross(ex_n, ey_n)
        self._n_dir   = n / (np.linalg.norm(n) + 1e-9)
        self.W_mm = float(np.linalg.norm(e_x))
        self.H_mm = float(np.linalg.norm(e_y))

    def ray_to_screen_px(self, ray: GazeRay):
        """Project a gaze ray onto the screen. Returns (x_px, y_px) or None."""
        frac = ray_to_screen_frac(ray.origin, ray.direction,
                                   self._P_TL, self._e_x, self._e_y, self._n_dir)
        if frac is None:
            return None
        tx, ty = frac
        return tx * self._W_px, ty * self._H_px

    def fuse_rays(self, left: GazeRay | None, right: GazeRay | None,
                  weight_l: float = 1.0, weight_r: float = 1.0):
        """Quality-weighted binocular average on screen. Returns (x, y) or None."""
        hits = []
        for ray, w in ((left, weight_l), (right, weight_r)):
            if ray is None or w < 1e-6:
                continue
            px = self.ray_to_screen_px(ray)
            if px is not None:
                hits.append((px, w))
        if not hits:
            return None
        W_total = sum(w for _, w in hits)
        x = sum(p[0] * w for p, w in hits) / W_total
        y = sum(p[1] * w for p, w in hits) / W_total
        return x, y

    def corners_3d(self):
        """Return [TL, TR, BR, BL] in camera space (mm)."""
        return [
            self._P_TL.copy(),
            self._P_TL + self._e_x,
            self._P_TL + self._e_x + self._e_y,
            self._P_TL + self._e_y,
        ]
