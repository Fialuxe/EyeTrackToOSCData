# =============================================================================
# file    : geometry.py
# role    : Pure-math primitives shared by all other modules.
#           No side effects, no CV2, no MediaPipe — just geometry.
#
# exports:
#   GazeRay            : dataclass (origin mm, direction unit-vec) — one ray
#                        per eye, in camera space
#   iris_sphere_gaze   : core eyeball sphere model.  Input: iris pixel (cx,cy)
#                        + eye socket + head pose → Output: gaze direction
#   apply_kappa        : rotate a gaze vector by the optical→visual axis offset
#   build_screen5             : build screen corner vectors from SCKG 5-param result
#   screen_plane_from_physical: build screen plane from physical specs (diagonal + bezel)
#   ray_to_screen_frac        : ray-plane intersection → fractional (tx,ty) on screen
#   fuse_depth                : inverse-variance fusion of 4 independent Z estimates
#
# coordinate_system:
#   Camera at origin.  +X = right, +Y = down, +Z = toward user.
#   Screen is at Z ≈ −8 mm (slightly behind the webcam).
#   User eyes at Z ≈ +800 mm (in front of camera).
#   Gaze directions therefore have negative Z (pointing from user to screen).
#
# key_math:
#   iris_sphere_gaze : ray from camera through iris pixel intersects the
#                      eyeball sphere (radius R_EYE_MM) → iris 3-D point →
#                      gaze = iris_3d − eyeball_centre (normalised)
# =============================================================================
"""
GazeTracker v12 — geometry.py
==============================
Low-level geometric primitives shared across all v12 modules.

Exports:
  GazeRay            : (origin, direction) per-eye ray in camera space (mm)
  apply_kappa        : rotate a gaze direction by personal kappa offset
  build_screen5      : construct screen basis from 5-param SCKG vector
  ray_to_screen_frac : ray-plane intersection → fractional screen coords
  fuse_depth         : inverse-variance fusion of 4 independent depth estimates
  iris_sphere_gaze   : 3D sphere-ray eyeball model (ported verbatim from v11)
"""

import math
from dataclasses import dataclass

import numpy as np

try:
    from . import config
except ImportError:
    import config

# Default screen resolution — used only by callers that need pixel conversion
W_PX: int = 1920
H_PX: int = 1080
ASPECT: float = W_PX / H_PX


# ── Data types ────────────────────────────────────────────────────────

@dataclass
class GazeRay:
    """Per-eye metric gaze ray in camera coordinate space (mm).

    origin    : eyeball centre, shape (3,) float64
    direction : unit gaze vector, shape (3,) float64
    """
    origin:    np.ndarray
    direction: np.ndarray

    def at(self, t: float) -> np.ndarray:
        return self.origin + t * self.direction


# ── Kappa correction ──────────────────────────────────────────────────

def apply_kappa(d: np.ndarray, kappa_yaw_deg: float, kappa_pitch_deg: float) -> np.ndarray:
    """Rotate direction d by (kappa_yaw, kappa_pitch).

    Positive kappa rotates the optical axis nasally and upward to align it
    with the visual axis.  Use negative values to invert the transform.
    """
    ky = math.radians(kappa_yaw_deg)
    kp = math.radians(kappa_pitch_deg)
    Ry = np.array([[ math.cos(ky), 0, math.sin(ky)],
                   [0,             1, 0            ],
                   [-math.sin(ky), 0, math.cos(ky)]])
    Rx = np.array([[1, 0,            0           ],
                   [0, math.cos(kp), -math.sin(kp)],
                   [0, math.sin(kp),  math.cos(kp)]])
    return Rx @ Ry @ d


# ── Screen plane construction ─────────────────────────────────────────

def build_screen5(p5: np.ndarray, dz_mm: float,
                  aspect: float = ASPECT) -> tuple:
    """Construct screen basis vectors from a 5-param SCKG vector.

    Camera coordinate convention: +X right, +Y down, +Z toward user.
    Camera is at origin [0,0,0]; screen surface is at Z ≈ −dz_mm.

    p5 = [H_mm, tilt_back_deg, rotate_deg, cx_frac, cy_frac]
      H_mm      : physical screen height (mm)
      tilt_back : degrees screen top tilts away from user
      rotate    : degrees screen rotates in-plane
      cx_frac   : camera horizontal fraction across screen width
      cy_frac   : camera vertical fraction down screen height

    Returns (P_TL, e_x, e_y, n_dir):
      P_TL  : top-left corner position in camera space (mm)
      e_x   : right-edge vector (mm), ‖e_x‖ = W_mm
      e_y   : bottom-edge vector (mm), ‖e_y‖ = H_mm
      n_dir : screen normal unit vector pointing toward user
    """
    H_mm, tilt_back, rotate, cx_frac, cy_frac = p5
    W_mm = H_mm * aspect

    tx = math.radians(tilt_back)
    ty = math.radians(rotate)
    Rx = np.array([[1, 0,            0           ],
                   [0, math.cos(tx), -math.sin(tx)],
                   [0, math.sin(tx),  math.cos(tx)]])
    Ry = np.array([[ math.cos(ty), 0, math.sin(ty)],
                   [0,             1, 0            ],
                   [-math.sin(ty), 0, math.cos(ty)]])
    R = Ry @ Rx

    ey_dir = R @ np.array([0.0, 1.0, 0.0])
    n_dir  = R @ np.array([0.0, 0.0, 1.0])
    # cross(n, ey) → ex points toward camera-right = user's left = screen tx=0 side.
    # (cross(ey, n) would give the mirror and is incorrect for a face-facing camera.)
    ex_dir = np.cross(n_dir, ey_dir)
    ex_dir /= np.linalg.norm(ex_dir)

    e_x  = ex_dir * W_mm
    e_y  = ey_dir * H_mm
    P_TL = -(dz_mm * n_dir + cx_frac * e_x + cy_frac * e_y)
    return P_TL, e_x, e_y, n_dir


# ── Physical screen geometry ──────────────────────────────────────────

def screen_plane_from_physical(diagonal_inch: float,
                                aspect_w: float, aspect_h: float,
                                bezel_mm: float,
                                depth_mm: float) -> tuple:
    """Compute screen plane vectors from physical screen specifications.

    Camera is at origin [0,0,0] at the top-center of the screen.
    Coord system: +X right, +Y down, +Z toward user.

    Returns (P_TL, e_x, e_y, W_mm, H_mm):
      P_TL : top-left corner of screen in camera space (mm)
      e_x  : right-edge vector, |e_x| = W_mm
      e_y  : down-edge vector,  |e_y| = H_mm
    """
    scale = diagonal_inch * 25.4 / math.sqrt(aspect_w ** 2 + aspect_h ** 2)
    W_mm  = scale * aspect_w
    H_mm  = scale * aspect_h

    P_TL = np.array([-W_mm / 2.0, bezel_mm, -depth_mm], dtype=np.float64)
    e_x  = np.array([W_mm, 0.0, 0.0], dtype=np.float64)
    e_y  = np.array([0.0, H_mm, 0.0], dtype=np.float64)
    return P_TL, e_x, e_y, W_mm, H_mm


# ── Ray-plane intersection ────────────────────────────────────────────

def ray_to_screen_frac(ray_origin: np.ndarray, ray_dir: np.ndarray,
                        P_TL: np.ndarray, e_x: np.ndarray,
                        e_y: np.ndarray, n_dir: np.ndarray):
    """Intersect a ray with the screen plane; return fractional screen coords.

    Returns (tx, ty) where tx ∈ [0,1] is across the width and ty ∈ [0,1] is
    down the height, or None if the ray is parallel to the plane or behind it.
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


# ── Multi-source depth fusion ─────────────────────────────────────────

def fuse_depth(iod_z: float, face_z: float,
               iris_l_z, iris_r_z,
               yaw_deg: float) -> float:
    """Inverse-variance fusion of up to 4 independent depth estimates (mm).

    Sources and relative σ models:
      IOD        : ~3% but degrades as 1/cos(yaw) with head rotation
      Face-height: ~5% constant; yaw-insensitive
      Iris (each): ~4% per eye; yaw-invariant

    Args:
        iod_z    : IOD-based depth estimate (mm)
        face_z   : face-height-based depth estimate (mm)
        iris_l_z : iris-radius depth for left eye, or None
        iris_r_z : iris-radius depth for right eye, or None
        yaw_deg  : current head yaw (deg) for IOD foreshortening weight
    """
    cos_yaw = max(abs(math.cos(math.radians(yaw_deg))), 0.20)

    w_iod  = (cos_yaw / 0.03) ** 2
    w_face = (1.0    / 0.05) ** 2

    Z_num = w_iod * iod_z + w_face * face_z
    W_sum = w_iod + w_face

    w_iris = (1.0 / 0.04) ** 2
    if iris_l_z is not None:
        Z_num += w_iris * iris_l_z
        W_sum += w_iris
    if iris_r_z is not None:
        Z_num += w_iris * iris_r_z
        W_sum += w_iris

    return Z_num / W_sum


# ── Eyeball sphere model ──────────────────────────────────────────────

def iris_sphere_gaze(iris_cx: float, iris_cy: float,
                     socket_pts_3d: np.ndarray,
                     R_iris_2d: float,
                     R_head: np.ndarray,
                     Z_mm: float,
                     img_w: int,
                     img_h: int,
                     focal: float = None):
    """Compute per-eye gaze direction via 3D sphere-ray intersection (mm).

    Ported verbatim from gaze_tracker_v11/estimate.py.  The math is correct and
    does not require modification for v12.

    Algorithm:
      1. Socket landmarks → eyeball centre C_mm in camera space.
      2. Camera ray d through the detected iris pixel.
      3. Ray-sphere intersection (radius R_EYE_MM) → iris_3d_mm.
      4. gaze_cam = iris_3d_mm − C_mm  (pose-invariant).
      5. gaze_local = R_head.T @ gaze_cam  (head-local frame).

    Args:
        focal: focal length in pixels.  Defaults to img_w (legacy; pass
               the calibrated value from GazeEstimatorV12._focal_px instead).

    Returns (yaw_deg, pitch_deg, gaze_cam_unit, debug_dict) or None.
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

    R_eye_mm = config.R_EYE_MM
    C_mm = socket_mm + R_head[:, 2] * R_eye_mm

    d = np.array([
        (iris_cx - cx) / fl,
        (iris_cy - cy) / fl,
        1.0,
    ], dtype=np.float64)
    d /= np.linalg.norm(d)

    b    = float(d @ C_mm)
    disc = b * b - float(C_mm @ C_mm) + R_eye_mm * R_eye_mm
    if disc < 0:
        return None

    t = b - math.sqrt(disc)
    if t <= 0:
        return None

    iris_3d_mm = t * d

    gaze_cam = iris_3d_mm - C_mm
    g_norm   = np.linalg.norm(gaze_cam)
    if g_norm < 1e-9:
        return None
    gaze_cam /= g_norm

    gaze_local = R_head.T @ gaze_cam

    yaw_deg   = math.degrees(math.atan2(gaze_local[0], -gaze_local[2]))
    pitch_deg = math.degrees(math.atan2(
        gaze_local[1], math.sqrt(gaze_local[0]**2 + gaze_local[2]**2)))

    return yaw_deg, pitch_deg, gaze_cam, {
        'model':      'S3D',
        'C_eye':      C_mm.copy(),
        'C_eye_mm':   C_mm.copy(),
        'R_eye':      R_eye_mm,
        'iris_3d_mm': iris_3d_mm.copy(),
        'gaze_cam':   gaze_cam.copy(),
        'gaze_local': gaze_local.copy(),
        'yaw':        yaw_deg,
        'pitch':      pitch_deg,
    }
