# =============================================================================
# file    : screen.py
# role    : Calibrated screen model.  Converts a GazeRay into a pixel (x,y)
#           on the monitor.  Built once at calibration time, queried every
#           frame during tracking.
#
# main_class: ScreenPlane
#   construction:
#     - from_direct_solve(P_TL, e_x, e_y) — from screen_solver.py result
#     - ScreenPlane(p5, dz_mm)            — from SCKG result (legacy)
#   key_methods:
#     ray_to_screen_px(ray) → (x_px, y_px) or None
#     fuse_rays(left, right, w_l, w_r)   → weighted binocular pixel
#     corners_3d()          → [TL, TR, BR, BL] in camera space (mm)
#
# what_it_stores:
#   _P_TL : 3-D top-left corner of screen (mm, camera space)
#   _e_x  : vector from TL to TR  (length = screen physical width mm)
#   _e_y  : vector from TL to BL  (length = screen physical height mm)
#   _n_dir: unit normal pointing toward user
#
# depends_on : geometry.ray_to_screen_frac, geometry.build_screen5
# used_by    : main.py (_tracking_loop), calibrate.py (returns this object)
# =============================================================================
"""
GazeTracker v12 — screen.py
=============================
ScreenPlane: calibrated screen model for gaze ray → pixel projection.

v12 changes vs v11:
  - Constructed from SCKG 5-param output (P_TL/e_x/e_y pre-built)
  - update_from_sckg() for in-place update after mini-recalibration
  - fuse_rays() quality-weighted binocular average
"""

import math
import numpy as np

try:
    from . import config
    from .geometry import GazeRay, build_screen5, ray_to_screen_frac
except ImportError:
    import config
    from geometry import GazeRay, build_screen5, ray_to_screen_frac


class ScreenPlane:
    """Calibrated screen plane.

    Can be constructed from a SCKG 5-param result (legacy) or directly from
    the linear solver's (P_TL, e_x, e_y) vectors.  Provides ray_to_screen_px()
    and fuse_rays() for converting per-eye GazeRays to screen pixels.
    """

    def __init__(self, p5: np.ndarray, dz_mm: float,
                 screen_w_px: int = 1920, screen_h_px: int = 1080):
        self._screen_w = screen_w_px
        self._screen_h = screen_h_px
        self._dz_mm    = float(dz_mm)
        self._p5       = None
        self.update_from_sckg(p5)

    @classmethod
    def from_direct_solve(cls, P_TL: np.ndarray, e_x: np.ndarray, e_y: np.ndarray,
                          screen_w_px: int = 1920, screen_h_px: int = 1080) -> "ScreenPlane":
        """Construct ScreenPlane from direct solver output (no SCKG needed)."""
        obj = cls.__new__(cls)
        obj._screen_w = screen_w_px
        obj._screen_h = screen_h_px
        obj._dz_mm    = None
        obj._p5       = None
        obj.update_from_direct_solve(P_TL, e_x, e_y)
        return obj

    # ── Geometry update ────────────────────────────────────────────

    def update_from_sckg(self, p5: np.ndarray):
        """Replace screen geometry from a new SCKG estimate."""
        self._p5 = p5.copy()
        self._P_TL, self._e_x, self._e_y, self._n_dir = build_screen5(p5, self._dz_mm)

    def update_from_direct_solve(self, P_TL: np.ndarray,
                                  e_x: np.ndarray, e_y: np.ndarray):
        """Replace screen geometry from the direct linear solver output."""
        self._P_TL = np.asarray(P_TL, dtype=np.float64).copy()
        self._e_x  = np.asarray(e_x,  dtype=np.float64).copy()
        self._e_y  = np.asarray(e_y,  dtype=np.float64).copy()
        ex_n = self._e_x / (np.linalg.norm(self._e_x) + 1e-9)
        ey_n = self._e_y / (np.linalg.norm(self._e_y) + 1e-9)
        n = np.cross(ex_n, ey_n)
        self._n_dir = n / (np.linalg.norm(n) + 1e-9)

    # ── Properties ─────────────────────────────────────────────────

    @property
    def p5(self) -> np.ndarray:
        return self._p5.copy() if self._p5 is not None else None

    @property
    def H_mm(self) -> float:
        return float(np.linalg.norm(self._e_y))

    @property
    def W_mm(self) -> float:
        return float(np.linalg.norm(self._e_x))

    @property
    def normal(self) -> np.ndarray:
        return self._n_dir.copy()

    @property
    def P_TL(self) -> np.ndarray:
        return self._P_TL.copy()

    @property
    def e_x(self) -> np.ndarray:
        return self._e_x.copy()

    @property
    def e_y(self) -> np.ndarray:
        return self._e_y.copy()

    def corners_3d(self):
        """4 corner points [TL, TR, BR, BL] in camera space (mm)."""
        P = self._P_TL
        return [P.copy(), P + self._e_x, P + self._e_x + self._e_y, P + self._e_y]

    # ── Ray projection ─────────────────────────────────────────────

    def ray_to_screen_frac(self, ray: GazeRay):
        """Project a GazeRay to fractional coords (tx, ty), or None."""
        return ray_to_screen_frac(
            ray.origin, ray.direction,
            self._P_TL, self._e_x, self._e_y, self._n_dir,
        )

    def ray_to_screen_px(self, ray: GazeRay):
        """Project a GazeRay to pixel coords (x_px, y_px), or None."""
        result = self.ray_to_screen_frac(ray)
        if result is None:
            return None
        tx, ty = result
        return tx * self._screen_w, ty * self._screen_h

    def fuse_rays(self, left: GazeRay, right: GazeRay,
                  weight_l: float = 1.0, weight_r: float = 1.0):
        """Average left and right eye projections, weighted by quality.

        Returns (x_px, y_px) or None when both rays miss the screen.
        """
        lp = self.ray_to_screen_frac(left)
        rp = self.ray_to_screen_frac(right)

        if lp is not None and rp is not None:
            w = weight_l + weight_r
            tx = (weight_l * lp[0] + weight_r * rp[0]) / w
            ty = (weight_l * lp[1] + weight_r * rp[1]) / w
        elif lp is not None:
            tx, ty = lp
        elif rp is not None:
            tx, ty = rp
        else:
            return None

        return tx * self._screen_w, ty * self._screen_h


class AffineGazeMapper:
    """Direct (yaw,pitch)→(tx,ty) affine mapping.  No 3-D geometry assumed.

    Fits a 3→2 linear system: [tx, ty] = M.T @ [yaw_deg, pitch_deg, 1]
    from calibration pairs.  Always succeeds regardless of angular spread
    or depth-estimate quality.  Embodies the single assumption that the
    screen is in front of the user's face: the calibration grid spans it.
    """

    def __init__(self, M: np.ndarray,
                 screen_w_px: int = 1920, screen_h_px: int = 1080):
        self._M = np.asarray(M, dtype=np.float64)  # (3, 2)
        self._screen_w = screen_w_px
        self._screen_h = screen_h_px

    @classmethod
    def fit(cls, optical_rays: np.ndarray, targets_frac: np.ndarray,
            screen_w_px: int = 1920, screen_h_px: int = 1080) -> "AffineGazeMapper":
        """Least-squares affine fit.

        optical_rays : (N, 3) gaze direction vectors (need not be unit)
        targets_frac : (N, 2) screen fractions (tx, ty)
        """
        angles = []
        for d in optical_rays:
            n = d / (np.linalg.norm(d) + 1e-9)
            yaw   = math.degrees(math.atan2(float(n[0]), float(-n[2])))
            pitch = math.degrees(math.atan2(float(n[1]),
                                            math.sqrt(float(n[0])**2 + float(n[2])**2)))
            angles.append([yaw, pitch, 1.0])
        A = np.array(angles, dtype=np.float64)
        b = np.asarray(targets_frac, dtype=np.float64)
        M, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        rms = float(np.sqrt(np.mean((A @ M - b) ** 2)))
        print(f"[AffineMapper] fit on {len(A)} rays  RMS={rms:.4f}")
        return cls(M, screen_w_px, screen_h_px)

    @staticmethod
    def _ray_to_yp(ray: GazeRay):
        d = ray.direction
        n = d / (np.linalg.norm(d) + 1e-9)
        yaw   = math.degrees(math.atan2(float(n[0]), float(-n[2])))
        pitch = math.degrees(math.atan2(float(n[1]),
                                        math.sqrt(float(n[0])**2 + float(n[2])**2)))
        return yaw, pitch

    def project_ray(self, ray: GazeRay):
        """Return (tx, ty) fractions for a single GazeRay."""
        yaw, pitch = self._ray_to_yp(ray)
        tx, ty = self._M.T @ np.array([yaw, pitch, 1.0])
        return float(tx), float(ty)

    def fuse_rays(self, left: GazeRay, right: GazeRay,
                  weight_l: float = 1.0, weight_r: float = 1.0):
        """Binocular weighted average.  Same interface as ScreenPlane.fuse_rays()."""
        lp = self.project_ray(left)  if left  is not None else None
        rp = self.project_ray(right) if right is not None else None
        if lp is not None and rp is not None:
            w  = weight_l + weight_r
            tx = (weight_l * lp[0] + weight_r * rp[0]) / w
            ty = (weight_l * lp[1] + weight_r * rp[1]) / w
        elif lp is not None:
            tx, ty = lp
        elif rp is not None:
            tx, ty = rp
        else:
            return None
        return tx * self._screen_w, ty * self._screen_h

    # ── Compatibility stubs for main.py and render.py ─────────────────

    @property
    def H_mm(self) -> float:
        return float("nan")

    @property
    def p5(self):
        return None

    def corners_3d(self):
        return None  # render.py catches the exception this causes and skips 3-D overlay
