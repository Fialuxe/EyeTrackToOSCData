# =============================================================================
# file    : pose.py
# role    : Head pose estimation and multi-source depth fusion.
#
# pipeline:
#   1. SVD on 14-point face-plane subset → R_head rotation matrix
#   2. Depth fusion: IOD + face-height + iris-radius × 2 + nose tip-sellion
#   3. Focal length from camera calibration or face-based self-calibration
#
# v13 vs v12:
#   - 4th depth source: nose tip-sellion (lm 4 and 168)
#   - pitch correction for face-height and nose depth (mirrors IOD yaw correction)
#   - EMA smoothing for R_head removed — caller applies One Euro Filter
# =============================================================================
"""GazeTracker v13 — pose.py"""

import math

import numpy as np

try:
    from . import config
    from .geometry import fuse_depth
except ImportError:
    import config
    from geometry import fuse_depth


# MediaPipe landmark indices used here
_FACE_PLANE_IDX = np.array([
    10, 109, 338, 234, 454, 93, 323, 152, 176, 400, 168, 6, 21, 251,
], dtype=np.int32)

_IOD_L  = 33    # left outer canthus
_IOD_R  = 263   # right outer canthus
_FOREHEAD = 10
_CHIN     = 152
_NOSE_TIP = 4   # pronasale
_SELLION  = 168  # nose bridge between eyes

_L_IRIS_RING = [468, 469, 470, 471, 472]
_R_IRIS_RING = [473, 474, 475, 476, 477]


def _svd_rotation(pts_px: np.ndarray) -> np.ndarray:
    """Estimate head rotation from a coplanar set of 2-D face points via SVD.

    Each landmark contributes its (x, y) pixel with z=0. SVD of the centred
    point cloud gives the principal axes of the face plane in camera space.
    The rotation matrix R_head maps face-local axes to camera axes.

    Returns R_head (3×3) with columns [right, down, forward] in camera space.
    """
    c  = pts_px.mean(axis=0)
    pc = pts_px - c
    # Embed in 3D with z = 0
    pts3 = np.zeros((len(pc), 3), dtype=np.float64)
    pts3[:, :2] = pc
    _, _, Vt = np.linalg.svd(pts3, full_matrices=False)
    # Vt rows: principal axes of face point cloud in 3-D
    # V[:, 0]=right, V[:, 1]=down, V[:, 2]=normal (into screen)
    R = Vt.T[:, :3]
    # Ensure right-handed coordinate system and forward = +Z toward user
    if R[2, 2] < 0:
        R[:, 2] = -R[:, 2]
    if np.linalg.det(R) < 0:
        R[:, 0] = -R[:, 0]
    return R


def estimate_head_pose(landmarks: np.ndarray,
                       img_w: int, img_h: int,
                       focal_px: float,
                       iris_r_l: float = None,
                       iris_r_r: float = None) -> dict:
    """Estimate head pose and user depth from MediaPipe face landmarks.

    Args:
        landmarks  : (478, 2) array of (x, y) pixel coords
        img_w/h    : image dimensions in pixels
        focal_px   : camera focal length in pixels
        iris_r_l/r : detected iris radius (pixels) per eye, or None

    Returns dict with keys:
        R_head     : (3, 3) rotation matrix (camera ← face-local)
        Z_mm       : fused user depth (camera origin to eye midpoint, mm)
        yaw_deg    : head yaw  (positive = turning right)
        pitch_deg  : head pitch (positive = looking down)
        roll_deg   : head roll
        Z_sources  : dict of individual depth estimates for diagnostics
    """
    lm = landmarks  # shape (N, 2)

    # ── SVD head pose ─────────────────────────────────────────────
    plane_pts = lm[_FACE_PLANE_IDX].astype(np.float64)
    R_head    = _svd_rotation(plane_pts)

    yaw_deg   = math.degrees(math.atan2(R_head[0, 2], R_head[2, 2]))
    pitch_deg = math.degrees(math.asin(float(np.clip(-R_head[1, 2], -1.0, 1.0))))
    roll_deg  = math.degrees(math.atan2(R_head[1, 0], R_head[1, 1]))

    # ── Depth: IOD ────────────────────────────────────────────────
    iod_px = math.hypot(float(lm[_IOD_L][0] - lm[_IOD_R][0]),
                         float(lm[_IOD_L][1] - lm[_IOD_R][1]))
    iod_px = max(iod_px, 1.0)
    # Correct for yaw foreshortening: actual span = observed / cos(yaw)
    cos_yaw   = max(abs(math.cos(math.radians(yaw_deg))), 0.20)
    Z_iod     = focal_px * config.IOD_MM * cos_yaw / iod_px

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
    # Landmarks 4 (nose tip) and 168 (sellion) are in the face-plane subset.
    # Physical distance ≈ 25mm; corrected for pitch foreshortening.
    nose_tip  = lm[_NOSE_TIP].astype(float)
    sellion   = lm[_SELLION].astype(float)
    nose_px   = math.hypot(nose_tip[0] - sellion[0], nose_tip[1] - sellion[1])
    Z_nose = None
    if nose_px > 3.0:
        Z_nose = focal_px * config.NOSE_TIP_SELLION_MM * cos_pitch / nose_px

    # ── Fuse all depth sources ────────────────────────────────────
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
