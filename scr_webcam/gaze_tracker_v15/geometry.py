# =============================================================================
# file    : geometry.py
# role    : Pure-math primitives.  No CV2, no MediaPipe — just geometry.
#
# v15 additions vs v14:
#   - iris_gaze_from_ellipse(): F1 — conic backprojection + eigendecomposition
#     to recover 3D iris plane normal from 2D ellipse (Świrski 2013 / Safaee-Rad 1992)
#   - apply_corneal_refraction(): F3 — single-surface Snell correction
#   - apply_kappa_with_ocr(): F5 — OCR-aware kappa rotation (Otkhmezuri 2023)
# =============================================================================
"""GazeTracker v15 — geometry.py"""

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
    """Per-eye metric gaze ray in camera space (mm)."""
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


def apply_kappa_with_ocr(d: np.ndarray,
                          kappa_yaw_deg: float, kappa_pitch_deg: float,
                          head_roll_deg: float,
                          ocr_gain: float = None) -> np.ndarray:
    """Kappa correction with Ocular Counter-Rolling (OCR) compensation.

    The eye rolls opposite to head roll (VOR, gain ≈ 0.08 from Otkhmezuri 2023).
    This rotates the effective kappa direction in camera space by the eye-roll angle.
    """
    gain = ocr_gain if ocr_gain is not None else config.OCR_GAIN
    ocr_roll = math.radians(-gain * head_roll_deg)
    cos_r, sin_r = math.cos(ocr_roll), math.sin(ocr_roll)
    # Rotate kappa direction around optical (Z) axis by ocr_roll
    ky_eff = kappa_yaw_deg   * cos_r - kappa_pitch_deg * sin_r
    kp_eff = kappa_yaw_deg   * sin_r + kappa_pitch_deg * cos_r
    return apply_kappa(d, ky_eff, kp_eff)


# ── F3: Corneal refraction correction ────────────────────────────────

def apply_corneal_refraction(d_app: np.ndarray,
                              R_head: np.ndarray,
                              n_medium: float = None) -> np.ndarray:
    """Single-surface Snell correction for corneal refraction (Dierkes 2019 linearized).

    The apparent gaze direction d_app is displaced radially outward from the true
    direction because the iris is viewed through the curved cornea (n≈1.3375).

    Correction: rotate d_app toward the optical axis by α·(1 - 1/n),
    where α is the angle between d_app and the eye's optical axis.
    """
    n = n_medium if n_medium is not None else config.CORNEA_N

    # Optical axis: face-forward = -R_head[:,2]
    d_opt = -R_head[:, 2].astype(np.float64)
    d_opt /= np.linalg.norm(d_opt) + 1e-9

    d_app = np.asarray(d_app, dtype=np.float64)
    d_app_n = d_app / (np.linalg.norm(d_app) + 1e-9)

    cos_alpha = float(np.clip(np.dot(d_app_n, d_opt), -1.0, 1.0))
    alpha = math.acos(cos_alpha)
    if alpha < 1e-6:
        return d_app_n

    axis = np.cross(d_app_n, d_opt)
    axis_n = np.linalg.norm(axis)
    if axis_n < 1e-9:
        return d_app_n
    axis /= axis_n

    # Rotate d_app toward d_opt by delta = α·(1 - 1/n)
    delta = alpha * (1.0 - 1.0 / n)
    cos_d, sin_d = math.cos(delta), math.sin(delta)
    d_corr = (d_app_n * cos_d
              + np.cross(axis, d_app_n) * sin_d
              + axis * float(np.dot(axis, d_app_n)) * (1.0 - cos_d))
    n_corr = np.linalg.norm(d_corr)
    return d_corr / n_corr if n_corr > 1e-9 else d_app_n


# ── F1: Iris ellipse 3D unprojection ─────────────────────────────────

def _ellipse_to_conic(cx: float, cy: float,
                       semi_a: float, semi_b: float,
                       angle_deg: float):
    """Return the 3×3 homogeneous conic matrix for an ellipse."""
    theta = math.radians(angle_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    a2, b2 = semi_a ** 2, semi_b ** 2
    if a2 < 1e-6 or b2 < 1e-6:
        return None

    # Implicit conic coefficients for rotated, translated ellipse
    A = cos_t**2 / a2 + sin_t**2 / b2
    B = 2.0 * cos_t * sin_t * (1.0/a2 - 1.0/b2)
    C = sin_t**2 / a2 + cos_t**2 / b2
    D = -2.0*A*cx - B*cy
    E = -B*cx - 2.0*C*cy
    F = A*cx**2 + B*cx*cy + C*cy**2 - 1.0

    return np.array([
        [A,       B/2.0,   D/2.0],
        [B/2.0,   C,       E/2.0],
        [D/2.0,   E/2.0,   F    ],
    ], dtype=np.float64)


def iris_gaze_from_ellipse(semi_a: float, semi_b: float, angle_deg: float,
                            cx_px: float, cy_px: float,
                            C_eye_mm: np.ndarray,
                            R_head: np.ndarray,
                            focal: float, img_cx: float, img_cy: float,
                            r_eye_mm: float) -> np.ndarray | None:
    """Recover 3D gaze direction from an observed iris ellipse.

    Algorithm (Safaee-Rad 1992 / Świrski & Dodgson 2013):
      1. Convert the ellipse to NORMALIZED camera coordinates (divide by focal).
         Building the cone in pixel coordinates loses the tiny eigenvalues to
         cancellation for small irises (~10 px) and yields garbage normals.
      2. The conic of the normalized ellipse IS the viewing-cone matrix Q for
         rays (x, y, 1).
      3. Eigendecompose Q (signature +,+,−). The circle-plane normal is the
         Safaee-Rad combination  n = ±g·e1 ± h·e3  with
         g = sqrt((λ1−λ2)/(λ1−λ3)),  h = sqrt((λ2−λ3)/(λ1−λ3)),
         λ1 ≥ λ2 > 0 > λ3.  (Raw eigenvectors are NOT the normals.)
      4. Disambiguate: choose the candidate most aligned with the direction
         from the eye centre toward the camera.

    Returns unit gaze direction in camera space, or None (fall back to sphere-ray).
    """
    # Reject near-circular iris (unprojection ill-conditioned)
    if semi_a < 1.0 or semi_b < 1.0:
        return None
    aspect = semi_b / semi_a
    if aspect > config.ELLIPSE_UNPROJECT_ASPECT_MIN:
        return None
    if focal <= 0:
        return None

    # Cone matrix in normalized camera coordinates (uniform x/y scaling keeps
    # the ellipse an ellipse with the same orientation angle)
    Q = _ellipse_to_conic((cx_px - img_cx) / focal, (cy_px - img_cy) / focal,
                          semi_a / focal, semi_b / focal, angle_deg)
    if Q is None:
        return None

    eigenvalues, eigenvectors = np.linalg.eigh(Q)   # ascending

    # A real viewing cone has exactly one eigenvalue of opposite sign.
    # Normalize to the (+, +, −) convention.
    if int(np.sum(eigenvalues < 0)) == 2:
        eigenvalues = -eigenvalues
        order = np.argsort(eigenvalues)
        eigenvalues  = eigenvalues[order]
        eigenvectors = eigenvectors[:, order]

    lam3 = eigenvalues[0]; e3 = eigenvectors[:, 0]
    lam2 = eigenvalues[1]
    lam1 = eigenvalues[2]; e1 = eigenvectors[:, 2]
    if not (lam3 < 0.0 < lam2) or (lam1 - lam3) < 1e-12:
        return None

    g = math.sqrt(max((lam1 - lam2) / (lam1 - lam3), 0.0))
    h = math.sqrt(max((lam2 - lam3) / (lam1 - lam3), 0.0))

    candidates = []
    for s1 in (1.0, -1.0):
        for s3 in (1.0, -1.0):
            n_vec = s1 * g * e1 + s3 * h * e3
            nrm = np.linalg.norm(n_vec)
            if nrm > 1e-9:
                candidates.append(n_vec / nrm)

    if not candidates:
        return None

    # Iris normal (pointing FROM iris TOWARD camera) should agree with direction
    # from eye center toward camera: -C_eye_mm/|C_eye_mm|
    C_toward_cam = -C_eye_mm / (np.linalg.norm(C_eye_mm) + 1e-9)

    best_n = None
    best_score = -2.0
    for n_vec in candidates:
        score = float(np.dot(n_vec, C_toward_cam))
        if score > best_score:
            best_score = score
            best_n = n_vec

    if best_n is None or best_score < 0.1:
        return None

    # Gaze direction = iris normal toward camera (same sign convention as iris_sphere_gaze:
    # gaze points from eyeball center toward iris surface, i.e., negative z in forward gaze).
    gaze_cam = best_n.copy()
    gaze_cam /= np.linalg.norm(gaze_cam) + 1e-9
    return gaze_cam


# ── Physical screen geometry ──────────────────────────────────────────

def screen_plane_from_physical(diagonal_inch: float,
                                aspect_w: float, aspect_h: float,
                                bezel_mm: float,
                                depth_mm: float) -> tuple:
    """Compute screen plane vectors from physical screen specifications."""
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
    """Intersect a ray with the screen plane → fractional coords (tx, ty)."""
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
               yaw_deg: float,
               nose_z = None,
               pitch_deg: float = 0.0) -> float:
    """Inverse-variance fusion of up to 4 independent depth estimates (mm)."""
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
