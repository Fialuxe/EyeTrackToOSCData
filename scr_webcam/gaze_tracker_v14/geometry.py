# =============================================================================
# file    : geometry.py
# role    : Pure-math primitives.  No CV2, no MediaPipe — just geometry.
#
# v13 changes vs v12:
#   - fuse_depth: 4th source (nose_z) with σ ≈ 10% (less consistent than IOD)
#   - build_screen5 / SCKG helpers removed (v13 uses physical model only)
#   - screen_plane_from_physical kept unchanged
# =============================================================================
"""GazeTracker v14 — geometry.py"""

import math
from dataclasses import dataclass

import numpy as np

try:
    from . import config
except ImportError:
    import config


# ── GazeRay ───────────────────────────────────────────────────────────

@dataclass
class GazeRay:
    """Per-eye metric gaze ray in camera space (mm).

    origin    : eyeball centre, shape (3,) float64
    direction : unit gaze vector, shape (3,) float64
    """
    origin:    np.ndarray
    direction: np.ndarray

    def at(self, t: float) -> np.ndarray:
        return self.origin + t * self.direction


# ── Kappa correction ──────────────────────────────────────────────────

def apply_kappa(d: np.ndarray, kappa_yaw_deg: float, kappa_pitch_deg: float) -> np.ndarray:
    """Rotate direction d by (kappa_yaw, kappa_pitch) to align optical→visual axis."""
    ky = math.radians(kappa_yaw_deg)
    kp = math.radians(kappa_pitch_deg)
    Ry = np.array([[ math.cos(ky), 0, math.sin(ky)],
                   [0,             1, 0            ],
                   [-math.sin(ky), 0, math.cos(ky)]])
    Rx = np.array([[1, 0,            0           ],
                   [0, math.cos(kp), -math.sin(kp)],
                   [0, math.sin(kp),  math.cos(kp)]])
    return Rx @ Ry @ d


# ── Physical screen geometry ──────────────────────────────────────────

def screen_plane_from_physical(diagonal_inch: float,
                                aspect_w: float, aspect_h: float,
                                bezel_mm: float,
                                depth_mm: float) -> tuple:
    """Compute screen plane vectors from physical screen specifications.

    Camera is at origin [0,0,0] at top-centre of the screen.
    Coord system: +X right, +Y down, +Z toward user.

    Returns (P_TL, e_x, e_y, W_mm, H_mm).
    """
    scale = diagonal_inch * 25.4 / math.sqrt(aspect_w ** 2 + aspect_h ** 2)
    W_mm  = scale * aspect_w
    H_mm  = scale * aspect_h
    P_TL  = np.array([-W_mm / 2.0, bezel_mm, -depth_mm], dtype=np.float64)
    e_x   = np.array([W_mm, 0.0, 0.0], dtype=np.float64)
    e_y   = np.array([0.0, H_mm, 0.0], dtype=np.float64)
    return P_TL, e_x, e_y, W_mm, H_mm


# ── Ray-plane intersection ────────────────────────────────────────────

def ray_to_screen_frac(ray_origin: np.ndarray, ray_dir: np.ndarray,
                        P_TL: np.ndarray, e_x: np.ndarray,
                        e_y: np.ndarray, n_dir: np.ndarray):
    """Intersect a ray with the screen plane → fractional coords (tx, ty).

    Returns (tx, ty) where tx ∈ [0,1] is across width, ty ∈ [0,1] is down
    height.  Returns None if parallel to plane or behind camera.
    """
    denom = float(ray_dir @ n_dir)
    if abs(denom) < 1e-9:
        return None
    t = float((P_TL - ray_origin) @ n_dir) / denom
    if t < 0:
        return None
    hit       = ray_origin + t * ray_dir
    hit_local = hit - P_TL
    W_mm = float(np.linalg.norm(e_x))
    H_mm = float(np.linalg.norm(e_y))
    tx = float((hit_local @ (e_x / W_mm)) / W_mm)
    ty = float((hit_local @ (e_y / H_mm)) / H_mm)
    return tx, ty


# ── Multi-source depth fusion (4 sources) ────────────────────────────

def fuse_depth(iod_z: float, face_z: float,
               iris_l_z, iris_r_z,
               yaw_deg: float,
               nose_z = None,
               pitch_deg: float = 0.0) -> float:
    """Inverse-variance fusion of up to 4 independent depth estimates (mm).

    Source σ models (relative, empirical):
      IOD   : 3%, degrades as 1/cos(yaw) — foreshortened by lateral rotation
      Face-H: 5%, degrades as 1/cos(pitch) — foreshortened by nodding
      Iris  : 4% per eye, yaw-invariant
      Nose  : 10% (nose tip-to-sellion is more variable across individuals)
    """
    cos_yaw   = max(abs(math.cos(math.radians(yaw_deg))),   0.20)
    cos_pitch = max(abs(math.cos(math.radians(pitch_deg))), 0.20)

    w_iod  = (cos_yaw   / 0.03) ** 2
    w_face = (cos_pitch / 0.05) ** 2

    Z_num = w_iod * iod_z + w_face * face_z
    W_sum = w_iod + w_face

    w_iris = (1.0 / 0.04) ** 2
    if iris_l_z is not None:
        Z_num += w_iris * iris_l_z
        W_sum += w_iris
    if iris_r_z is not None:
        Z_num += w_iris * iris_r_z
        W_sum += w_iris

    if nose_z is not None:
        w_nose = (1.0 / 0.10) ** 2
        Z_num += w_nose * nose_z
        W_sum += w_nose

    return Z_num / W_sum


# ── Eyeball sphere model ──────────────────────────────────────────────

def iris_sphere_gaze(iris_cx: float, iris_cy: float,
                     socket_pts_3d: np.ndarray,
                     R_iris_2d: float,
                     R_head: np.ndarray,
                     Z_mm: float,
                     img_w: int,
                     img_h: int,
                     focal: float = None,
                     r_eye_mm: float = None):
    """Compute per-eye gaze direction via 3-D sphere-ray intersection (mm).

    Algorithm:
      1. Socket landmarks → eyeball centre C_mm in camera space.
      2. Camera ray d through iris pixel.
      3. Ray-sphere intersection (radius R_EYE_MM) → iris_3d_mm.
      4. gaze_cam = iris_3d_mm − C_mm  (pose-invariant in camera space).
      5. gaze_local = R_head.T @ gaze_cam.

    Returns (yaw_deg, pitch_deg, gaze_cam_unit, gaze_local, C_mm) or None.
    """
    fl = float(focal) if focal is not None else float(img_w)
    cx = img_w / 2.0
    cy = img_h / 2.0

    sock_px   = socket_pts_3d.mean(axis=0)
    socket_mm = np.array([
        (sock_px[0] - cx) * Z_mm / fl,
        (sock_px[1] - cy) * Z_mm / fl,
        Z_mm,
    ], dtype=np.float64)

    R_eye_mm = r_eye_mm if r_eye_mm is not None else config.R_EYE_MM
    C_mm = socket_mm + R_head[:, 2] * R_eye_mm

    d = np.array([
        (iris_cx - cx) / fl,
        (iris_cy - cy) / fl,
        1.0,
    ], dtype=np.float64)
    d /= np.linalg.norm(d)

    b    = float(d @ C_mm)
    disc = b * b - float(C_mm @ C_mm) + R_eye_mm ** 2
    if disc < 0:
        return None

    t = b - math.sqrt(disc)
    if t <= 0:
        return None

    iris_3d_mm = t * d
    gaze_cam   = iris_3d_mm - C_mm
    g_norm     = np.linalg.norm(gaze_cam)
    if g_norm < 1e-9:
        return None
    gaze_cam /= g_norm

    gaze_local = R_head.T @ gaze_cam
    yaw_deg    = math.degrees(math.atan2(gaze_local[0], -gaze_local[2]))
    pitch_deg  = math.degrees(math.atan2(
        gaze_local[1], math.sqrt(gaze_local[0]**2 + gaze_local[2]**2)))

    return yaw_deg, pitch_deg, gaze_cam, gaze_local, C_mm
