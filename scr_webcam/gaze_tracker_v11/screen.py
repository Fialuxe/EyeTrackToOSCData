"""
Screen plane geometry (screen)
================================
v11: Screen plane is solved directly from calibration ray-pixel
correspondences via `fit_from_gaze_rays` (least-squares), replacing
the Z=0 homography + TPS pipeline of v10.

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
# Mean gaze ray (stable for screen-distance viewing)
# ──────────────────────────────────────────────────────────────────────
def mean_gaze_ray(rays) -> Optional[GazeRay]:
    """Return a single GazeRay that is the average of both eyes.

    For screen-distance gaze the two eye rays are nearly parallel
    (convergence angle < 6°), so binocular_intersect is ill-conditioned.
    Averaging the directions is numerically stable and sufficient for
    intersecting with a screen plane.
    """
    origin = (rays.left.origin + rays.right.origin) / 2.0
    d_l = rays.left.direction  / (np.linalg.norm(rays.left.direction)  + 1e-12)
    d_r = rays.right.direction / (np.linalg.norm(rays.right.direction) + 1e-12)
    d = (d_l + d_r) / 2.0
    norm = np.linalg.norm(d)
    if norm < 1e-9:
        return None
    return GazeRay(origin=origin, direction=d / norm)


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
    screen_px: tuple[float, float]      # target pixel (tx, ty) on screen
    points_3d: list = field(default_factory=list)  # binocular 3-D intersections (mm)
    rays: list = field(default_factory=list)        # GazeRay objects (mean per frame)

    def mean_3d(self) -> np.ndarray:
        return np.mean(self.points_3d, axis=0)

    def std_3d(self) -> float:
        if len(self.points_3d) < 2:
            return 0.0
        return float(np.std(np.linalg.norm(
            np.array(self.points_3d) - self.mean_3d(), axis=1)))


class ScreenPlane:
    """Monitor plane model fit from corner fixations.

    v11 primary path: ``fit_from_gaze_rays`` solves for the screen plane
    directly from calibration ray-pixel correspondences.  For each target i
    the system ``P_tl + (tx_i/W)*e_x + (ty_i/H)*e_y - t_i*D_i = O_i`` is
    built and solved via least squares (3N equations, 9+N unknowns; N≥5
    makes it overdetermined).  This recovers the screen origin and basis
    vectors without any Z=0 assumption, so the mapping is pose-invariant.
    """

    def __init__(self, screen_w_px: int, screen_h_px: int):
        self.W = screen_w_px
        self.H = screen_h_px
        self._samples: dict[tuple, CornerSample] = {}  # (tx,ty) → CornerSample
        self.is_fitted = False

        # Fitted plane geometry
        self._normal: Optional[np.ndarray] = None    # unit normal (3,)
        self._origin: Optional[np.ndarray] = None    # TL corner 3-D position (mm)
        self._u: Optional[np.ndarray] = None         # unit horizontal basis
        self._v: Optional[np.ndarray] = None         # unit vertical basis
        self._u_len: float = 1.0                     # mm per pixel, horizontal
        self._v_len: float = 1.0                     # mm per pixel, vertical
        self.corners_3d: dict[tuple, np.ndarray] = {}

        # v11: flag set by fit_from_gaze_rays; uses _ray_to_plane_uv as primary
        self._use_ray_plane: bool = False

        # Homography fallback (kept for backward compat when loading old calib)
        self._H: Optional[np.ndarray] = None   # (3,3) float64

    # ── Calibration API ──────────────────────────────────────────────

    def add_corner_sample(self, tx: float, ty: float,
                          point_3d: np.ndarray, dist_mm: float = 0.0,
                          max_vergence_dist: float = 40.0,
                          ray: Optional[GazeRay] = None):
        """Add one fixation sample for the target at screen pixel (tx, ty).

        ``ray`` (optional): the mean gaze ray for this frame, stored for
        ``fit_from_gaze_rays``.  Samples with large binocular vergence
        distance are dropped when ``max_vergence_dist`` > 0.
        """
        if max_vergence_dist > 0 and dist_mm > max_vergence_dist:
            return
        key = (float(tx), float(ty))
        if key not in self._samples:
            self._samples[key] = CornerSample(screen_px=(tx, ty))
        self._samples[key].points_3d.append(np.array(point_3d, dtype=np.float64))
        if ray is not None:
            self._samples[key].rays.append(ray)

    def n_corners_ready(self, min_samples: int = 5) -> int:
        """Return how many corners have at least min_samples frames."""
        return sum(1 for s in self._samples.values() if len(s.points_3d) >= min_samples)

    def fit(self, min_samples: int = 5) -> bool:
        """Fit the screen plane from collected corner samples (geometric SVD).

        Requires at least 4 corners with min_samples each.
        Used only as an internal step when rays are unavailable.
        """
        ready = {k: s for k, s in self._samples.items()
                 if len(s.points_3d) >= min_samples}
        if len(ready) < 4:
            print(f"[ScreenPlane] fit() needs 4 corners, have {len(ready)}")
            return False

        pts_3d = {}
        for key, sample in ready.items():
            pts_3d[key] = sample.mean_3d()
            self.corners_3d[key] = pts_3d[key]
            print(f"  Corner ({key[0]:.0f},{key[1]:.0f}): "
                  f"3D={pts_3d[key].round(1)}  n={len(sample.points_3d)}  "
                  f"std={sample.std_3d():.1f}mm")

        all_3d = np.array(list(pts_3d.values()), dtype=np.float64)
        centroid = all_3d.mean(axis=0)
        _, _, Vt = np.linalg.svd(all_3d - centroid, full_matrices=False)
        normal = Vt[2]
        if normal[2] < 0:
            normal = -normal
        self._normal = normal

        keys = list(pts_3d.keys())
        W, H = float(self.W), float(self.H)
        tl_key = min(keys, key=lambda k: math.hypot(k[0],     k[1]))
        tr_key = min(keys, key=lambda k: math.hypot(k[0] - W, k[1]))
        bl_key = min(keys, key=lambda k: math.hypot(k[0],     k[1] - H))

        p_tl = pts_3d[tl_key]
        p_tr = pts_3d[tr_key]
        p_bl = pts_3d[bl_key]

        u_raw = p_tr - p_tl
        v_raw = p_bl - p_tl
        du_px = tr_key[0] - tl_key[0]
        dv_px = bl_key[1] - tl_key[1]

        if abs(du_px) < 1 or abs(dv_px) < 1:
            print("[ScreenPlane] Corner pixel coordinates degenerate.")
            return False

        self._u_len = float(np.linalg.norm(u_raw)) / abs(du_px)
        self._v_len = float(np.linalg.norm(v_raw)) / abs(dv_px)
        self._u = u_raw / (np.linalg.norm(u_raw) + 1e-12)
        self._v = v_raw / (np.linalg.norm(v_raw) + 1e-12)

        self._origin = (p_tl
                        - self._u * tl_key[0] * self._u_len
                        - self._v * tl_key[1] * self._v_len)

        self.is_fitted = True
        print(f"[ScreenPlane] Fitted:  u_len={self._u_len:.3f}mm/px  "
              f"v_len={self._v_len:.3f}mm/px")
        print(f"  Estimated screen size: "
              f"{self._u_len*self.W:.0f}×{self._v_len*self.H:.0f}mm")
        return True

    def fit_from_gaze_rays(self, min_samples: int = 5) -> bool:
        """Fit screen plane directly from calibration ray-pixel correspondences.

        For each calibration target i at screen pixel (tx_i, ty_i) with mean
        gaze ray origin O_i and direction D_i, the constraint is:

            P_tl + (tx_i/W)*e_x + (ty_i/H)*e_y - t_i*D_i = O_i

        where P_tl (3), e_x (3), e_y (3) are screen geometry unknowns and
        t_i is the ray parameter (scalar per target).  Total unknowns: 9+N;
        equations: 3N.  Overdetermined for N≥5 (e.g. 9-point grid → 27 eq,
        18 unknowns).

        On success sets _origin=P_tl, _u, _v, _u_len, _v_len, _normal,
        _use_ray_plane=True, is_fitted=True.
        """
        ready = {k: s for k, s in self._samples.items()
                 if len(s.rays) >= min_samples}
        N = len(ready)
        if N < 5:
            print(f"[ScreenPlane] fit_from_gaze_rays needs ≥5 targets with rays, "
                  f"have {N}")
            return False

        W, H = float(self.W), float(self.H)
        keys = list(ready.keys())

        # ── Build linear system A x = b ──────────────────────────────
        # x = [P_tl(3), e_x(3), e_y(3), t_0, t_1, ..., t_{N-1}]
        # A: (3N, 9+N),  b: (3N,)
        A = np.zeros((3 * N, 9 + N), dtype=np.float64)
        b_vec = np.zeros(3 * N, dtype=np.float64)

        mean_dirs = []
        mean_origs = []
        for i, key in enumerate(keys):
            sample = ready[key]
            tx, ty = key

            origins = np.array([r.origin for r in sample.rays], dtype=np.float64)
            dirs    = np.array([r.direction for r in sample.rays], dtype=np.float64)
            O_i  = origins.mean(axis=0)
            d_mn = dirs.mean(axis=0)
            nd   = np.linalg.norm(d_mn)
            if nd < 1e-9:
                print(f"[ScreenPlane] fit_from_gaze_rays: degenerate ray at {key}")
                return False
            D_i = d_mn / nd
            mean_origs.append(O_i)
            mean_dirs.append(D_i)

            rows = slice(3 * i, 3 * i + 3)
            # P_tl  (cols 0-2): identity
            A[rows, 0:3] = np.eye(3)
            # e_x   (cols 3-5): (tx/W) * I
            A[rows, 3:6] = (tx / W) * np.eye(3)
            # e_y   (cols 6-9): (ty/H) * I
            A[rows, 6:9] = (ty / H) * np.eye(3)
            # t_i   (col 9+i): -D_i
            A[rows, 9 + i] = -D_i
            # RHS
            b_vec[rows] = O_i

        # ── Solve ────────────────────────────────────────────────────
        x, _, rank, _ = np.linalg.lstsq(A, b_vec, rcond=None)

        P_tl = x[0:3]
        e_x  = x[3:6]
        e_y  = x[6:9]

        # ── Sanity guard ─────────────────────────────────────────────
        norm_ex = float(np.linalg.norm(e_x))
        norm_ey = float(np.linalg.norm(e_y))
        if norm_ex < 100.0 or norm_ey < 100.0:
            print(f"[ScreenPlane] fit_from_gaze_rays: degenerate solution "
                  f"(|e_x|={norm_ex:.1f}mm, |e_y|={norm_ey:.1f}mm; need ≥100mm)")
            return False

        # ── Gram-Schmidt: orthogonalize e_y w.r.t. e_x ───────────────
        u_hat = e_x / norm_ex
        e_y_orth = e_y - float(e_y @ u_hat) * u_hat
        norm_ey_orth = float(np.linalg.norm(e_y_orth))
        if norm_ey_orth < 1.0:
            print("[ScreenPlane] fit_from_gaze_rays: e_y nearly parallel to e_x")
            return False
        v_hat = e_y_orth / norm_ey_orth

        # mm/px: e_x spans the full width W, e_y spans the full height H
        u_len = norm_ex / W
        v_len = norm_ey_orth / H

        # Screen normal (points toward camera, i.e. negative Z)
        normal = np.cross(u_hat, v_hat)
        if normal[2] > 0:  # should point toward camera (negative Z in our convention)
            normal = -normal

        self._origin = P_tl
        self._u      = u_hat
        self._v      = v_hat
        self._u_len  = u_len
        self._v_len  = v_len
        self._normal = normal
        self._use_ray_plane = True
        self.is_fitted = True

        screen_w_mm = norm_ex
        screen_h_mm = norm_ey_orth
        print(f"[ScreenPlane] fit_from_gaze_rays: "
              f"screen={screen_w_mm:.0f}×{screen_h_mm:.0f}mm  "
              f"u={u_len:.3f}mm/px  v={v_len:.3f}mm/px  rank={rank}")

        # ── Reprojection errors ──────────────────────────────────────
        errors = []
        for i, key in enumerate(keys):
            tx, ty = key
            O_i = mean_origs[i]
            D_i = mean_dirs[i]
            denom = float(self._normal @ D_i)
            if abs(denom) > 1e-6:
                t = float(self._normal @ (self._origin - O_i)) / denom
                hit = O_i + t * D_i
                self.corners_3d[key] = hit
                delta = hit - self._origin
                px_pred = float(self._u @ delta) / self._u_len
                py_pred = float(self._v @ delta) / self._v_len
                err = math.hypot(px_pred - tx, py_pred - ty)
                errors.append(err)
        if errors:
            print(f"  Reprojection: mean={np.mean(errors):.1f}px  "
                  f"max={np.max(errors):.1f}px")

        return True

    def fit_homography(self, min_samples: int = 5) -> bool:
        """Fit a Z=0-plane homography from mean 3-D fixation points → screen pixels.

        Requires at least 4 corners.  Used as the tracking fallback when
        ``fit_from_gaze_rays`` cannot recover a well-conditioned screen plane
        (typically during bootstrap before kappa correction is applied).
        """
        import cv2 as _cv2
        ready = {k: s for k, s in self._samples.items()
                 if len(s.points_3d) >= min_samples}
        if len(ready) < 4:
            print(f"[ScreenPlane] fit_homography needs 4 corners, have {len(ready)}")
            return False

        src_pts = np.array(
            [[s.mean_3d()[0], s.mean_3d()[1]] for s in ready.values()],
            dtype=np.float32)
        dst_pts = np.array(
            [[k[0], k[1]] for k in ready.keys()],
            dtype=np.float32)

        H, _ = _cv2.findHomography(src_pts, dst_pts, 0)
        if H is None:
            print("[ScreenPlane] fit_homography: findHomography failed")
            return False

        self._H = H.astype(np.float64)
        self.is_fitted = True

        res = dst_pts - self._apply_H(src_pts)
        residual = float(np.mean(np.linalg.norm(res, axis=1)))
        print(f"[ScreenPlane] Homography fitted  residual={residual:.1f}px")
        return True

    def pixel_to_3D(self, px: float, py: float) -> Optional[np.ndarray]:
        """Convert screen pixel (px, py) to 3-D camera-space position (mm)."""
        if not self.is_fitted:
            return None
        return (self._origin
                + self._u * float(px) * self._u_len
                + self._v * float(py) * self._v_len)

    # ── Tracking API ─────────────────────────────────────────────────

    def _ray_to_plane_uv(self, ray: GazeRay) -> Optional[tuple[float, float]]:
        """Intersect ray with the fitted screen plane → screen pixel (u, v).

        When _use_ray_plane=True, (u, v) are directly in screen pixels because
        _u_len/_v_len encode mm/px and the origin is at pixel (0, 0).
        """
        d = ray.direction / (np.linalg.norm(ray.direction) + 1e-12)
        denom = float(self._normal @ d)
        if abs(denom) < 1e-6:
            return None
        t = float(self._normal @ (self._origin - ray.origin)) / denom
        if t < 0:
            return None
        hit = ray.origin + t * d
        delta = hit - self._origin
        u_coord = float(self._u @ delta) / self._u_len
        v_coord = float(self._v @ delta) / self._v_len
        return u_coord, v_coord

    def _project_ray_to_Z0(self, ray: GazeRay) -> Optional[np.ndarray]:
        """Project a gaze ray to Z=0 (camera plane).  Returns (X, Y) or None."""
        d = ray.direction / (np.linalg.norm(ray.direction) + 1e-12)
        dz = d[2]
        if abs(dz) < 0.05:
            return None
        t = -ray.origin[2] / dz
        if t <= 0:
            return None
        hit = ray.origin + t * d
        return hit[:2]

    def _ray_to_screen_hom(self, ray: GazeRay) -> Optional[tuple[float, float]]:
        """Homography-based mapping: project ray to Z=0, apply H (legacy)."""
        hit_xy = self._project_ray_to_Z0(ray)
        if hit_xy is None:
            return None
        pt = self._H @ np.array([hit_xy[0], hit_xy[1], 1.0])
        w = pt[2]
        if abs(w) < 1e-9:
            return None
        return float(pt[0] / w), float(pt[1] / w)

    def ray_to_screen(self, ray: GazeRay) -> Optional[tuple[float, float]]:
        """Map a gaze ray to screen pixel (sx, sy).

        Priority order:
          1. fit_from_gaze_rays plane  (v11 primary, pose-invariant)
          2. Z=0 homography            (v10 legacy, loaded from old calib)
          3. SVD plane fallback        (geometry-only, no pixel mapping)
        """
        if not self.is_fitted:
            return None
        if self._use_ray_plane:
            return self._ray_to_plane_uv(ray)
        if self._H is not None:
            return self._ray_to_screen_hom(ray)
        return self._ray_to_plane_uv(ray)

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

    def _apply_H(self, pts_xy: np.ndarray) -> np.ndarray:
        """Apply homography to Nx2 array of (X, Y) hit points → Nx2 screen pixels."""
        ones = np.ones((len(pts_xy), 1), dtype=np.float64)
        pts_h = np.hstack([pts_xy.astype(np.float64), ones])
        out = (self._H @ pts_h.T).T
        w = out[:, 2:3]
        w = np.where(np.abs(w) < 1e-9, 1e-9, w)
        return out[:, :2] / w

    # ── Persistence ──────────────────────────────────────────────────

    def save(self, path: str):
        import joblib
        joblib.dump({
            "W": self.W, "H": self.H,
            "normal": self._normal, "origin": self._origin,
            "u": self._u, "v": self._v,
            "u_len": self._u_len, "v_len": self._v_len,
            "corners_3d": self.corners_3d,
            "H_hom": self._H,
            "use_ray_plane": self._use_ray_plane,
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
        obj._H = d.get("H_hom", None)
        obj._use_ray_plane = d.get("use_ray_plane", False)
        obj.is_fitted = True
        print(f"[ScreenPlane] Loaded ← {path}")
        return obj

    # ── Diagnostics ──────────────────────────────────────────────────

    def reprojection_errors(self) -> list[dict]:
        """Return per-corner reprojection error."""
        if not self.is_fitted:
            return []
        results = []
        for key, p3d in self.corners_3d.items():
            direction = p3d - np.array([0., 0., -1000.])
            direction /= np.linalg.norm(direction) + 1e-12
            ray = GazeRay(origin=np.array([0., 0., -1000.]), direction=direction)
            pred = self.ray_to_screen(ray)
            if pred is None:
                continue
            err = math.hypot(pred[0] - key[0], pred[1] - key[1])
            results.append({"target": key, "predicted": pred, "error_px": err})
        return results
