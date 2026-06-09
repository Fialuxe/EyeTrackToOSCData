# =============================================================================
# file    : pose.py
# role    : Head pose estimation and multi-source depth fusion.
#
# pipeline:
#   1. solvePnP on 14-point face subset (canonical 3-D model) → R_head
#      Falls back to SVD if PnP fails (e.g. degenerate configuration).
#   2. Depth fusion: IOD + face-height + iris-radius × 2 + nose tip-sellion
#   3. Focal length from camera calibration or face-based self-calibration
#
# v14 vs v13:
#   - SVD rotation replaced by PnP (perspective-correct, known 3-D geometry)
#   - _CANONICAL_3D_MM: 14 face points from MediaPipe canonical_face_model.obj
#     (coords in OBJ × 10 → approximately mm; scale does not affect R)
#   - estimate_head_pose() always constructs K (pseudo if camera_K is None)
# =============================================================================
"""GazeTracker v14 — pose.py"""

import math

import cv2
import numpy as np

try:
    from . import config
    from .geometry import fuse_depth
except ImportError:
    import config
    from geometry import fuse_depth


# MediaPipe landmark indices used here (0-based)
_FACE_PLANE_IDX = np.array([
    10, 109, 338, 234, 454, 93, 323, 152, 176, 400, 168, 6, 21, 251,
], dtype=np.int32)

# Corresponding 3-D positions from MediaPipe canonical_face_model.obj × 10 ≈ mm.
# Order matches _FACE_PLANE_IDX exactly.
# Coordinates from canonical_face_model.obj × 10 (OBJ units ≈ cm → ×10 ≈ mm).
# Scale does not affect rotation; only the 3-D shape matters for solvePnP.
_CANONICAL_3D_MM = np.array([
    [  0.000000,  82.61778,  44.81535],   # lm10  vertex 11  — forehead centre
    [-18.913990,  82.36377,  42.74997],   # lm109 vertex 110 — forehead L
    [ 18.913990,  82.36377,  42.74997],   # lm338 vertex 339 — forehead R
    [-76.641820,   6.73132, -24.35867],   # lm234 vertex 235 — ear L
    [ 76.641820,   6.73132, -24.35867],   # lm454 vertex 455 — ear R
    [-75.422440, -10.49282, -24.31321],   # lm93  vertex 94  — jaw L
    [ 75.422440, -10.49282, -24.31321],   # lm323 vertex 324 — jaw R
    [  0.000000, -94.03378,  42.64492],   # lm152 vertex 153 — chin
    [-23.089770, -89.74196,  36.09070],   # lm176 vertex 177 — chin L
    [ 23.089770, -89.74196,  36.09070],   # lm400 vertex 401 — chin R
    [  0.000000,  32.71027,  52.36015],   # lm168 vertex 169 — glabella
    [  0.000000,  24.73255,  57.88627],   # lm6   vertex 7   — nose bridge lower
    [-70.879600,  54.34801,   0.99620],   # lm21  vertex 22  — temple L
    [ 70.879600,  54.34801,   0.99620],   # lm251 vertex 252 — temple R
], dtype=np.float64)

_IOD_L    = 33    # left outer canthus
_IOD_R    = 263   # right outer canthus
_FOREHEAD = 10
_CHIN     = 152
_NOSE_TIP = 4
_SELLION  = 168


def _svd_rotation(pts_px: np.ndarray) -> np.ndarray:
    """SVD fallback: estimate R_head from 2-D face plane (z=0 embedding)."""
    c   = pts_px.mean(axis=0)
    pc  = pts_px - c
    pts3 = np.zeros((len(pc), 3), dtype=np.float64)
    pts3[:, :2] = pc
    _, _, Vt = np.linalg.svd(pts3, full_matrices=False)
    R = Vt.T[:, :3]
    if R[2, 2] < 0:
        R[:, 2] = -R[:, 2]
    if np.linalg.det(R) < 0:
        R[:, 0] = -R[:, 0]
    return R


def _pnp_rotation(lm_2d: np.ndarray, camera_K: np.ndarray) -> np.ndarray | None:
    """solvePnP head rotation using known 3-D canonical face geometry.

    Returns 3×3 rotation matrix (camera ← face-local), or None on failure.
    Falls back automatically if PnP does not converge (SOLVEPNP_ITERATIVE
    sets ok=False in that case).
    """
    pts_2d = lm_2d[_FACE_PLANE_IDX].astype(np.float64)
    ok, rvec, _ = cv2.solvePnP(
        _CANONICAL_3D_MM,
        pts_2d,
        camera_K,
        np.zeros(4, dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)

    # The canonical model has +Z = face outward normal (toward camera).
    # solvePnP maps OBJ +Z to camera space, so for a front-facing face
    # column 2 points *toward* the camera → R[2,2] < 0.
    # Downstream code (iris_sphere_gaze, yaw/pitch extraction) requires
    # column 2 to point INTO the scene (away from camera), matching the SVD
    # convention: flip column 2, then restore det = +1 by flipping column 0.
    if R[2, 2] < 0:
        R[:, 2] = -R[:, 2]
    if np.linalg.det(R) < 0:
        R[:, 0] = -R[:, 0]

    if abs(np.linalg.det(R) - 1.0) > 0.05:
        return None
    return R


def estimate_head_pose(landmarks: np.ndarray,
                       img_w: int, img_h: int,
                       focal_px: float,
                       camera_K: np.ndarray = None,
                       iris_r_l: float = None,
                       iris_r_r: float = None) -> dict:
    """Estimate head pose and user depth from MediaPipe face landmarks.

    Args:
        landmarks  : (478, 2) pixel coords
        img_w/h    : frame dimensions
        focal_px   : focal length in pixels (used to build pseudo-K when camera_K is None)
        camera_K   : 3×3 calibrated camera matrix, or None (pseudo-K built from focal_px)
        iris_r_l/r : iris radius per eye in pixels, or None

    Returns dict with R_head, Z_mm, yaw_deg, pitch_deg, roll_deg, Z_sources.
    """
    lm = landmarks

    # Build camera matrix (calibrated or pseudo from focal estimate)
    if camera_K is not None:
        K = camera_K
    else:
        K = np.array([[focal_px,    0.0, img_w / 2.0],
                      [0.0,    focal_px, img_h / 2.0],
                      [0.0,         0.0,         1.0]], dtype=np.float64)

    R_head = _pnp_rotation(lm, K)
    if R_head is None:
        R_head = _svd_rotation(lm[_FACE_PLANE_IDX].astype(np.float64))

    yaw_deg   = math.degrees(math.atan2(R_head[0, 2], R_head[2, 2]))
    pitch_deg = math.degrees(math.asin(float(np.clip(-R_head[1, 2], -1.0, 1.0))))
    roll_deg  = math.degrees(math.atan2(R_head[1, 0], R_head[1, 1]))

    # ── Depth: IOD ────────────────────────────────────────────────
    iod_px  = math.hypot(float(lm[_IOD_L][0] - lm[_IOD_R][0]),
                          float(lm[_IOD_L][1] - lm[_IOD_R][1]))
    iod_px  = max(iod_px, 1.0)
    cos_yaw = max(abs(math.cos(math.radians(yaw_deg))), 0.20)
    Z_iod   = focal_px * config.IOD_MM * cos_yaw / iod_px

    # ── Depth: face height ────────────────────────────────────────
    face_h_px = math.hypot(float(lm[_FOREHEAD][0] - lm[_CHIN][0]),
                            float(lm[_FOREHEAD][1] - lm[_CHIN][1]))
    face_h_px = max(face_h_px, 1.0)
    cos_pitch = max(abs(math.cos(math.radians(pitch_deg))), 0.20)
    Z_face    = focal_px * config.FACE_HEIGHT_MM * cos_pitch / face_h_px

    # ── Depth: iris radius ────────────────────────────────────────
    Z_iris_l = None
    Z_iris_r = None
    if iris_r_l is not None and iris_r_l > 1.0:
        Z_iris_l = focal_px * config.R_IRIS_MM / iris_r_l
    if iris_r_r is not None and iris_r_r > 1.0:
        Z_iris_r = focal_px * config.R_IRIS_MM / iris_r_r

    # ── Depth: nose tip-to-sellion ────────────────────────────────
    nose_tip = lm[_NOSE_TIP].astype(float)
    sellion  = lm[_SELLION].astype(float)
    nose_px  = math.hypot(nose_tip[0] - sellion[0], nose_tip[1] - sellion[1])
    Z_nose   = None
    if nose_px > 3.0:
        Z_nose = focal_px * config.NOSE_TIP_SELLION_MM * cos_pitch / nose_px

    Z_mm = fuse_depth(Z_iod, Z_face, Z_iris_l, Z_iris_r,
                      yaw_deg=yaw_deg, nose_z=Z_nose, pitch_deg=pitch_deg)

    return {
        "R_head":    R_head,
        "Z_mm":      Z_mm,
        "yaw_deg":   yaw_deg,
        "pitch_deg": pitch_deg,
        "roll_deg":  roll_deg,
        "Z_sources": {
            "iod":    Z_iod,
            "face":   Z_face,
            "iris_l": Z_iris_l,
            "iris_r": Z_iris_r,
            "nose":   Z_nose,
        },
    }
