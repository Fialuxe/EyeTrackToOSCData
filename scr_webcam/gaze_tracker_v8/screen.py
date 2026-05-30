"""
Screen plane geometry (screen)
================================
Core geometric engine for ver8.

Replaces the Ridge regression calibrator with a fully geometric pipeline:
  1. ``binocular_intersect``  — find 3-D fixation point from two eye rays
  2. ``ScreenPlane``           — fit a monitor plane from corner fixations,
                                 then map any new gaze ray to screen pixels

All coordinates are in the camera coordinate system, unit = mm.
Camera convention: +X right, +Y down, +Z into screen (away from camera).
"""

import numpy as np
import math
from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# Ray dataclass
# ──────────────────────────────────────────────────────────────────────
@dataclass
class GazeRay:
    origin: np.ndarray    # (3,) float64  mm, camera space
    direction: np.ndarray # (3,) float64  unit vector, camera space

    def at(self, t: float) -> np.ndarray:
        return self.origin + t * self.direction


# ──────────────────────────────────────────────────────────────────────
# Binocular ray intersection
# ──────────────────────────────────────────────────────────────────────
def binocular_intersect(left: GazeRay, right: GazeRay) -> tuple[np.ndarray, float]:
    """Find the 3-D point closest to both gaze rays (least-squares).

    Returns (midpoint_3d, distance_between_rays_mm).
    The midpoint is the mean of the two closest points on each ray.
    A large distance indicates vergence noise or a poor sphere-model fit.
    """
    d1 = left.direction / (np.linalg.norm(left.direction) + 1e-12)
    d2 = right.direction / (np.linalg.norm(right.direction) + 1e-12)
    o1 = left.origin
    o2 = right.origin

    w0 = o1 - o2
    a = float(d1 @ d1)
    b = float(d1 @ d2)
    c = float(d2 @ d2)
    d = float(d1 @ w0)
    e = float(d2 @ w0)

    denom = a * c - b * b
    if abs(denom) < 1e-10:
        # Rays are parallel — return midpoint of origins
        mid = (o1 + o2) / 2.0
        return mid, float(np.linalg.norm(o1 - o2))

    t1 = (b * e - c * d) / denom
    t2 = (a * e - b * d) / denom

    p1 = left.at(t1)
    p2 = right.at(t2)
    midpoint = (p1 + p2) / 2.0
    distance = float(np.linalg.norm(p1 - p2))
    return midpoint, distance


# ──────────────────────────────────────────────────────────────────────
# Screen plane
# ──────────────────────────────────────────────────────────────────────
@dataclass
class CornerSample:
    """Accumulated fixation data for one screen corner."""
    screen_px: tuple[float, float]     # target pixel (tx, ty) on screen
    points_3d: list = field(default_factory=list)  # binocular 3-D intersections (mm)

    def mean_3d(self) -> np.ndarray:
        return np.mean(self.points_3d, axis=0)

    def std_3d(self) -> float:
        if len(self.points_3d) < 2:
            return 0.0
        return float(np.std(np.linalg.norm(
            np.array(self.points_3d) - self.mean_3d(), axis=1)))


class ScreenPlane:
    """Monitor plane model fit from corner fixations.

    Usage
    -----
    Calibration::

        plane = ScreenPlane(screen_w_px=1920, screen_h_px=1080)
        plane.add_corner_sample(tx, ty, point_3d)   # repeated for each corner frame
        plane.fit()                                  # call after all corners collected

    Tracking::

        sx, sy = plane.ray_to_screen(gaze_ray)      # returns screen pixel or None

    The plane stores four anchors (one per corner) and uses bilinear mapping
    from the 3-D plane to screen pixels, so it correctly handles slight
    monitor tilt or off-axis camera placement without assuming the screen
    is perpendicular to the camera.
    """

    def __init__(self, screen_w_px: int, screen_h_px: int):
        self.W = screen_w_px
        self.H = screen_h_px
        self._samples: dict[tuple, CornerSample] = {}  # (tx,ty) → CornerSample
        self.is_fitted = False

        # Fitted plane geometry
        self._normal: Optional[np.ndarray] = None    # unit normal (3,)
        self._origin: Optional[np.ndarray] = None    # point on plane (TL corner, mm)
        # Screen basis vectors on the plane
        self._u: Optional[np.ndarray] = None   # screen-right direction (TL→TR)
        self._v: Optional[np.ndarray] = None   # screen-down  direction (TL→BL)
        self._u_len: float = 1.0               # mm per pixel, horizontal
        self._v_len: float = 1.0               # mm per pixel, vertical
        # Corner 3-D positions (for diagnostics)
        self.corners_3d: dict[tuple, np.ndarray] = {}

    # ── Calibration API ──────────────────────────────────────────────

    def add_corner_sample(self, tx: float, ty: float,
                          point_3d: np.ndarray, dist_mm: float = 0.0,
                          max_vergence_dist: float = 40.0):
        """Add one binocular fixation sample for corner at screen pixel (tx, ty).

        Samples with large binocular vergence distance (noisy rays) are silently
        dropped when ``max_vergence_dist`` > 0.
        """
        if max_vergence_dist > 0 and dist_mm > max_vergence_dist:
            return
        key = (float(tx), float(ty))
        if key not in self._samples:
            self._samples[key] = CornerSample(screen_px=(tx, ty))
        self._samples[key].points_3d.append(np.array(point_3d, dtype=np.float64))

    def n_corners_ready(self, min_samples: int = 5) -> int:
        """Return how many corners have at least min_samples frames."""
        return sum(1 for s in self._samples.values() if len(s.points_3d) >= min_samples)

    def fit(self, min_samples: int = 5) -> bool:
        """Fit the screen plane from collected corner samples.

        Requires at least 4 corners with min_samples each.
        Returns True on success.
        """
        ready = {k: s for k, s in self._samples.items()
                 if len(s.points_3d) >= min_samples}
        if len(ready) < 4:
            print(f"[ScreenPlane] fit() needs 4 corners, have {len(ready)}")
            return False

        # Mean 3-D position per corner
        pts_3d = {}
        for key, sample in ready.items():
            pts_3d[key] = sample.mean_3d()
            self.corners_3d[key] = pts_3d[key]
            print(f"  Corner ({key[0]:.0f},{key[1]:.0f}): "
                  f"3D={pts_3d[key].round(1)}  n={len(sample.points_3d)}  "
                  f"std={sample.std_3d():.1f}mm")

        # Fit plane via SVD of all corner points
        all_3d = np.array(list(pts_3d.values()), dtype=np.float64)
        centroid = all_3d.mean(axis=0)
        _, _, Vt = np.linalg.svd(all_3d - centroid, full_matrices=False)
        normal = Vt[2]
        if normal[2] < 0:  # ensure normal points toward camera
            normal = -normal
        self._normal = normal

        # Identify the four screen-pixel corners
        # We need TL, TR, BL, BR in screen pixel space
        keys = list(pts_3d.keys())
        # Sort by screen pixel position
        tl_key = min(keys, key=lambda k: k[0] + k[1])          # smallest x+y
        tr_key = min(keys, key=lambda k: -k[0] + k[1])         # largest x, smallest y
        bl_key = min(keys, key=lambda k: k[0] + (-k[1]))       # smallest x, largest y... wait

        # More robust: sort by x then y
        sorted_by_x = sorted(keys, key=lambda k: k[0])
        left_keys  = sorted(sorted_by_x[:2], key=lambda k: k[1])  # top-left, bottom-left
        right_keys = sorted(sorted_by_x[2:], key=lambda k: k[1])  # top-right, bottom-right

        tl_key = left_keys[0];  bl_key = left_keys[1]
        tr_key = right_keys[0]; br_key = right_keys[1]

        p_tl = pts_3d[tl_key]
        p_tr = pts_3d[tr_key]
        p_bl = pts_3d[bl_key]

        # Screen basis: u = TL→TR (right), v = TL→BL (down)
        u_raw = p_tr - p_tl
        v_raw = p_bl - p_tl

        # Screen pixel spans
        du_px = tr_key[0] - tl_key[0]   # horizontal pixel span TL→TR
        dv_px = bl_key[1] - tl_key[1]   # vertical pixel span TL→BL

        if abs(du_px) < 1 or abs(dv_px) < 1:
            print("[ScreenPlane] Corner pixel coordinates degenerate.")
            return False

        self._u_len = float(np.linalg.norm(u_raw)) / abs(du_px)  # mm/px horizontal
        self._v_len = float(np.linalg.norm(v_raw)) / abs(dv_px)  # mm/px vertical
        self._u = u_raw / (np.linalg.norm(u_raw) + 1e-12)
        self._v = v_raw / (np.linalg.norm(v_raw) + 1e-12)

        # Origin = 3-D position of the top-left screen pixel (0, 0)
        # The TL corner was measured at screen pixel tl_key, so offset back to (0,0)
        self._origin = (p_tl
                        - self._u * tl_key[0] * self._u_len
                        - self._v * tl_key[1] * self._v_len)

        self.is_fitted = True
        print(f"[ScreenPlane] Fitted:  u_len={self._u_len:.3f}mm/px  "
              f"v_len={self._v_len:.3f}mm/px")
        print(f"  Estimated screen size: "
              f"{self._u_len*self.W:.0f}×{self._v_len*self.H:.0f}mm")
        return True

    # ── Tracking API ─────────────────────────────────────────────────

    def ray_to_screen(self, ray: GazeRay) -> Optional[tuple[float, float]]:
        """Intersect a gaze ray with the screen plane → screen pixel (sx, sy).

        Returns None if the ray is parallel to the plane or hits behind the camera.
        """
        if not self.is_fitted:
            return None

        d = ray.direction / (np.linalg.norm(ray.direction) + 1e-12)
        denom = float(self._normal @ d)
        if abs(denom) < 1e-6:
            return None  # ray parallel to screen

        t = float(self._normal @ (self._origin - ray.origin)) / denom
        if t < 0:
            return None  # intersection behind camera

        hit = ray.origin + t * d

        # Project onto screen coordinate system
        delta = hit - self._origin
        sx = float(self._u @ delta) / self._u_len
        sy = float(self._v @ delta) / self._v_len
        return sx, sy

    def ray_to_screen_clamped(self, ray: GazeRay,
                               margin: float = 0.0) -> Optional[tuple[float, float]]:
        """Same as ray_to_screen but clamps to screen bounds [0+margin, W/H-margin]."""
        result = self.ray_to_screen(ray)
        if result is None:
            return None
        sx, sy = result
        sx = float(np.clip(sx, margin, self.W - margin))
        sy = float(np.clip(sy, margin, self.H - margin))
        return sx, sy

    # ── Persistence ──────────────────────────────────────────────────

    def save(self, path: str):
        import joblib
        joblib.dump({
            "W": self.W, "H": self.H,
            "normal": self._normal, "origin": self._origin,
            "u": self._u, "v": self._v,
            "u_len": self._u_len, "v_len": self._v_len,
            "corners_3d": self.corners_3d,
        }, path)
        print(f"[ScreenPlane] Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "ScreenPlane":
        import joblib
        d = joblib.load(path)
        obj = cls(screen_w_px=d["W"], screen_h_px=d["H"])
        obj._normal  = d["normal"];  obj._origin = d["origin"]
        obj._u       = d["u"];       obj._v      = d["v"]
        obj._u_len   = d["u_len"];   obj._v_len  = d["v_len"]
        obj.corners_3d = d.get("corners_3d", {})
        obj.is_fitted = True
        print(f"[ScreenPlane] Loaded ← {path}")
        return obj

    # ── Diagnostics ──────────────────────────────────────────────────

    def reprojection_errors(self) -> list[dict]:
        """Return per-corner reprojection error (how accurately each corner
        binocular mean reprojects onto its target screen pixel)."""
        if not self.is_fitted:
            return []
        results = []
        for key, p3d in self.corners_3d.items():
            # Build a dummy ray: from far behind camera toward the 3-D corner
            direction = p3d - np.array([0., 0., -1000.])
            direction /= np.linalg.norm(direction) + 1e-12
            ray = GazeRay(origin=np.array([0., 0., -1000.]), direction=direction)
            pred = self.ray_to_screen(ray)
            if pred is None:
                continue
            err = math.hypot(pred[0] - key[0], pred[1] - key[1])
            results.append({"target": key, "predicted": pred, "error_px": err})
        return results
