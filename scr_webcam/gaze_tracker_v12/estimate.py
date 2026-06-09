# =============================================================================
# file    : estimate.py
# role    : Per-frame gaze estimation.  The biggest and most complex file.
#           Input: BGR camera frame → Output: GazeRays + GazeDebugInfo.
#
# pipeline (in order):
#   1. MediaPipe FaceMesh    : 478 3-D face landmarks (incl. iris rings)
#   2. Blink detection       : EAR (Eye Aspect Ratio) gate
#   3. Iris detection        : detect_iris_center_morpho()
#      - ROI anchored to EYE SOCKET corners (not eyelids!) so the iris
#        center moves in the ROI when the eye rotates vertically
#      - Morphological dark-region centroid + small Gaussian anchor to
#        MediaPipe estimate (sigma = eye_w × 0.07)
#      - Eyelid occlusion bias correction: _eyelid_bias_correction()
#   4. Head pose             : SVD on face-plane landmarks → R_head, Z_mm
#      - Depth fused from IOD + face-height + iris-radius sources
#   5. Sphere model          : iris_sphere_gaze() from geometry.py
#      - Camera ray through iris pixel intersects eyeball sphere
#        → gaze direction in head-local space
#   6. One Euro Filter       : smooth per-eye yaw/pitch angles
#   7. Iris foreshortening   : blend with ellipse-based yaw estimate
#   8. ATWGF trust fusion    : head_yaw + eye_trust_h × eye_yaw_rel
#      (stored in features[] only; GazeRays use per-eye sphere output)
#   9. Kappa correction      : anatomical optical→visual axis offset
#   10. GazeRays assembly    : _make_gaze_dir() → camera-space unit vectors
#
# main_class  : GazeEstimatorV12
#   method    : process(frame) → (features[12], is_blinking, GazeDebugInfo)
#
# key_functions:
#   detect_iris_center_morpho   : iris pixel detection inside eye ROI
#   iris_ellipse_foreshortening : yaw correction from ellipse aspect ratio
#   _eyelid_bias_correction     : upward centroid shift for lid occlusion
#   GazeDebugInfo               : all intermediate values for render.py
# =============================================================================
"""
GazeTracker v12 — estimate.py
===============================
Per-frame gaze estimation: camera frame → GazeRays + debug info.

Pipeline:
  1. MediaPipe FaceMesh — 478 3D facial landmarks
  2. Morphological mask + Starburst — iris centre detection
  3. SVD head-pose — R_head, Z_mm (fused from 3 depth sources)
  4. Eyeball sphere model — per-eye optical gaze direction
  5. Iris ellipse foreshortening — yaw magnitude blend
  6. ATWGF trust fusion — quality-weighted per-eye combination
  7. Kappa correction in head-local space (pose-invariant)
  8. GazeRays assembly for screen.py

v12 changes vs v11:
  - iris_sphere_gaze imported from geometry.py (not defined here)
  - GazeRay imported from geometry.py
  - fuse_depth() used for multi-source Z_mm estimation
  - kappa applied via geometry.apply_kappa (same math, cleaner import)
  - Class renamed GazeEstimatorV12
"""

import cv2
import math
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

try:
    from . import config
    from .geometry import (GazeRay, iris_sphere_gaze, apply_kappa,
                            fuse_depth)
    from .smooth import OneEuroFilterVec2
    from .camera_calib import CameraCalib
except ImportError:
    import config
    from geometry import (GazeRay, iris_sphere_gaze, apply_kappa,
                          fuse_depth)
    try:
        from smooth import OneEuroFilterVec2
        from camera_calib import CameraCalib
    except ImportError:
        OneEuroFilterVec2 = None
        CameraCalib = None


# ── GazeRays container ────────────────────────────────────────────────

@dataclass
class GazeRays:
    """Per-eye metric gaze rays produced each frame."""
    left:  GazeRay
    right: GazeRay


# ── MediaPipe landmark indices ────────────────────────────────────────

L_EYE_OUTER  = 33;   L_EYE_INNER  = 133
L_EYE_TOP1   = 159;  L_EYE_TOP2   = 158
L_EYE_BOT1   = 145;  L_EYE_BOT2   = 153
L_IRIS_CENTER = 468

R_EYE_OUTER  = 263;  R_EYE_INNER  = 362
R_EYE_TOP1   = 386;  R_EYE_TOP2   = 385
R_EYE_BOT1   = 374;  R_EYE_BOT2   = 380
R_IRIS_CENTER = 473

L_IRIS_RING = [468, 469, 470, 471, 472]
R_IRIS_RING = [473, 474, 475, 476, 477]

L_SOCKET_IDX = np.array([33, 133], dtype=np.int32)
R_SOCKET_IDX = np.array([263, 362], dtype=np.int32)

FACE_PLANE_IDX = np.array([
    10, 109, 338, 234, 454, 93, 323, 152, 176, 400, 168, 6, 21, 251,
], dtype=np.int32)

FACE_OVAL_IDS = [
    10,338,297,332,284,251,389,356,454,323,361,288,
    397,365,379,378,400,377,152,148,176,149,150,136,
    172,58,132,93,234,127,162,21,54,103,67,109
]

FACEMESH_CONTOURS = frozenset([
    (10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),
    (356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),
    (379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),
    (149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),
    (234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10),
    (33,7),(7,163),(163,144),(144,145),(145,153),(153,154),(154,155),
    (155,133),(133,173),(173,157),(157,158),(158,159),(159,160),(160,161),(161,246),(246,33),
    (362,382),(382,381),(381,380),(380,374),(374,373),(373,390),(390,249),
    (249,263),(263,466),(466,388),(388,387),(387,386),(386,385),(385,384),(384,398),(398,362),
])
FACEMESH_IRISES = frozenset([
    (468,469),(469,470),(470,471),(471,472),(472,468),
    (473,474),(474,475),(475,476),(476,477),(477,473),
])

EAR_L_OUTER=33; EAR_L_INNER=133; EAR_L_TOP1=160; EAR_L_TOP2=158; EAR_L_BOT1=144; EAR_L_BOT2=153
EAR_R_OUTER=263;EAR_R_INNER=362; EAR_R_TOP1=387; EAR_R_TOP2=385; EAR_R_BOT1=373; EAR_R_BOT2=380

FOREHEAD_IDX = 10   # landmark near forehead top
CHIN_IDX     = 152  # landmark near chin


# ── Starburst iris boundary detection ────────────────────────────────

def _starburst_iris_radius(gray_roi: np.ndarray,
                            cx: float, cy: float,
                            r_min: int, r_max: int,
                            n_rays: int = 36,
                            grad_blur: int = 3,
                            block_top_frac: float = 0.0) -> tuple:
    h, w = gray_roi.shape[:2]
    if grad_blur > 1:
        blurred = cv2.GaussianBlur(gray_roi, (grad_blur, grad_blur), 0)
    else:
        blurred = gray_roi

    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    boundary_r = []
    boundary_pts = []
    block_half_deg = block_top_frac * 90.0

    for angle in angles:
        if config.STARBURST_IGNORE_VERTICAL_RAYS:
            deg = math.degrees(angle) % 360
            if (60 < deg < 120) or (240 < deg < 300):
                continue
        if block_top_frac > 0.0:
            deg = math.degrees(angle) % 360
            diff = min(abs(deg - 270.0), 360.0 - abs(deg - 270.0))
            if diff < block_half_deg:
                continue

        cos_a = math.cos(angle); sin_a = math.sin(angle)
        prev_lum = None; best_r = r_min; best_grad = -1.0
        best_pt = (int(round(cx + r_min*cos_a)), int(round(cy + r_min*sin_a)))
        for r in range(r_min, min(r_max+1, min(h,w)//2)):
            sx = int(round(cx + r*cos_a)); sy = int(round(cy + r*sin_a))
            if sx < 0 or sx >= w or sy < 0 or sy >= h:
                break
            lum = float(blurred[sy, sx])
            if prev_lum is not None:
                grad = lum - prev_lum
                if grad > best_grad:
                    best_grad = grad; best_r = r; best_pt = (sx, sy)
            prev_lum = lum
        boundary_r.append(best_r)
        boundary_pts.append(best_pt)

    return float(np.median(boundary_r)), boundary_pts


def _fit_circle_kasa(pts):
    """Algebraic least-squares circle fit (Kasa method).

    Returns (cx, cy, r) in the same coordinate space as pts, or None if the
    fit is degenerate (fewer than 4 points, singular system, or negative r²).
    """
    if len(pts) < 4:
        return None
    arr = np.array(pts, dtype=np.float64)
    x, y = arr[:, 0], arr[:, 1]
    A = np.column_stack([x, y, np.ones(len(x))])
    b = x ** 2 + y ** 2
    try:
        res, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    cx = res[0] / 2.0
    cy = res[1] / 2.0
    r_sq = cx ** 2 + cy ** 2 + res[2]
    if r_sq <= 0:
        return None
    return float(cx), float(cy), float(np.sqrt(r_sq))


def detect_iris_center_morpho(gray, eye_outer, eye_inner, eye_top, eye_bot,
                               mp_iris, starburst_rmin=4, starburst_rmax=24):
    h_img, w_img = gray.shape[:2]

    x1 = max(0, int(min(eye_outer[0], eye_inner[0])))
    x2 = min(w_img, int(max(eye_outer[0], eye_inner[0])))
    eye_w_px_x = abs(eye_outer[0] - eye_inner[0])

    # Fix: use fixed y-bounds anchored to the eye socket (canthus corners, which
    # don't move with eye rotation).  Eyelid-based bounds (eye_top/bot) track the
    # iris, making the iris appear stationary in the ROI and killing vertical
    # sensitivity (observed: only ~9° pitch range vs expected ~37°).
    y_socket = (float(eye_outer[1]) + float(eye_inner[1])) / 2.0
    eye_h_half = eye_w_px_x * 0.75  # ±75% of eye-width — large enough for downward gaze
    y1 = max(0, int(y_socket - eye_h_half))
    y2 = min(h_img, int(y_socket + eye_h_half))

    if x2 <= x1 or y2 <= y1:
        cx = float(mp_iris[0]); cy = float(mp_iris[1])
        r  = abs(float(eye_outer[0])-float(eye_inner[0])) * 0.2
        return cx, cy, max(r, 1.0), {"roi": None}

    roi = gray[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ks = max(3, int(min(rw,rh)*0.12) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    eroded = cv2.erode(bw, kernel, iterations=1)

    mp_cx_roi = float(mp_iris[0]) - x1
    mp_cy_roi = float(mp_iris[1]) - y1
    eye_w_px  = eye_w_px_x  # already computed above

    Y, X = np.indices((rh, rw))
    # Plain morphological centroid — no Gaussian anchor.  The previous Gaussian
    # (sigma≈7px centred on MP) was pulling iris_cy within ~1px of the MP
    # estimate, eliminating all vertical tracking signal.
    W = eroded.astype(np.float32)
    sum_W = np.sum(W)
    if sum_W > 1e-6:
        seed_x = float(np.sum(X * W) / sum_W)
        seed_y = float(np.sum(Y * W) / sum_W)
    else:
        seed_x, seed_y = mp_cx_roi, mp_cy_roi

    top_to_seed_img = max(0.0, seed_y + y1 - float(eye_top[1]))
    eye_h_img = max(1.0, float(eye_bot[1]) - float(eye_top[1]))
    asymmetry_ratio = top_to_seed_img / eye_h_img

    DROOP_THRESHOLD = getattr(config, 'EYELID_DROOP_THRESHOLD', 0.30)
    DROOP_MAX_BLOCK = getattr(config, 'EYELID_DROOP_MAX_BLOCK', 1.0)
    if asymmetry_ratio < DROOP_THRESHOLD:
        droop_amount = (DROOP_THRESHOLD - asymmetry_ratio) / DROOP_THRESHOLD
        block_top_frac = float(np.clip(droop_amount * DROOP_MAX_BLOCK, 0.0, 1.0))
    else:
        block_top_frac = 0.0

    starburst_rmax = max(starburst_rmin + 4, int(eye_w_px * 0.28))
    r_min_px = max(starburst_rmin, 2)
    r_max_px = min(starburst_rmax, min(rw, rh)//2)
    # Run starburst from the morphological centroid (seed), not the MediaPipe
    # estimate — anchoring from MP would make the Kasa fit just rediscover MP's
    # own output, defeating the purpose of independent geometric iris detection.
    iris_r_px, boundary_pts = _starburst_iris_radius(
        roi, seed_x, seed_y, r_min_px, r_max_px, block_top_frac=block_top_frac)

    # Circle fit on starburst boundary → geometric iris centre independent of MP.
    fit = _fit_circle_kasa(boundary_pts)
    if (fit is not None
            and 0 <= fit[0] < rw and 0 <= fit[1] < rh
            and r_min_px * 0.5 < fit[2] < rw * 0.5):
        iris_cx_img = float(x1 + fit[0])
        iris_cy_img = float(y1 + fit[1])
        iris_r_px   = fit[2]
    else:
        iris_cx_img = float(x1 + seed_x)
        iris_cy_img = float(y1 + seed_y)

    mp_cx_img = float(mp_iris[0]); mp_cy_img = float(mp_iris[1])
    # Axis-separated deviation guard.
    # Horizontal: pull toward MP when X deviates (false-detection safety net).
    # Vertical: only hard-clamp on extreme Y deviation — downward gaze legitimately
    #   moves iris_cy far from MP, so a symmetric 2-D check kills vertical range.
    _dev_warn = iris_r_px * getattr(config, 'IRIS_DEV_WARN_RATIO', 2.2)
    _dev_max  = iris_r_px * getattr(config, 'IRIS_DEV_MAX_RATIO', 7.0)
    dist_x = abs(iris_cx_img - mp_cx_img)
    dist_y = abs(iris_cy_img - mp_cy_img)
    if dist_x > _dev_warn:
        t_x = min(1.0, dist_x / (_dev_max + 1e-9))
        iris_cx_img = (1 - t_x) * iris_cx_img + t_x * mp_cx_img
    if dist_y > _dev_max:          # extreme-only Y fallback
        iris_cy_img = mp_cy_img

    dbg = {
        "roi": roi.copy(),
        "eroded": eroded.copy(),
        "seed": (seed_x, seed_y),
        "iris_r_px": iris_r_px,
        "boundary_pts": boundary_pts,
        "roi_box": (x1, y1, x2, y2),
        "asymmetry_ratio": asymmetry_ratio,
        "block_top_frac": block_top_frac,
        "mp_iris_cy": float(mp_iris[1]),
        "iris_cy_img": iris_cy_img,
    }
    return iris_cx_img, iris_cy_img, max(iris_r_px, 1.0), dbg


# ── Iris ellipse foreshortening ───────────────────────────────────────

def iris_ellipse_foreshortening(ring_pts_px, Z_mm, img_w, img_h,
                                 R_head, undistort_fn=None,
                                 R_iris_mm=None, min_ratio=None,
                                 focal=None):
    if R_iris_mm is None:
        R_iris_mm = getattr(config, 'R_IRIS_MM', 6.0)
    if min_ratio is None:
        min_ratio = getattr(config, 'FORE_MIN_RATIO', 0.08)

    pts_2d = ring_pts_px[:, :2].astype(np.float64)
    if undistort_fn is not None:
        pts_2d = undistort_fn(pts_2d)

    fl = float(focal) if focal is not None else float(img_w)
    cx_img = img_w / 2.0; cy_img = img_h / 2.0
    pts_cam = np.empty((5, 3), dtype=np.float64)
    pts_cam[:, 0] = (pts_2d[:, 0] - cx_img) * Z_mm / fl
    pts_cam[:, 1] = (pts_2d[:, 1] - cy_img) * Z_mm / fl
    pts_cam[:, 2] = Z_mm

    pts_local = (R_head.T @ pts_cam.T).T

    rx = abs(pts_local[1, 0] - pts_local[3, 0]) / 2.0
    ry = abs(pts_local[2, 1] - pts_local[4, 1]) / 2.0

    rx_ratio = float(np.clip(rx / R_iris_mm, min_ratio, 1.0))
    ry_ratio = float(np.clip(ry / R_iris_mm, min_ratio, 1.0))

    return math.degrees(math.acos(rx_ratio)), math.degrees(math.acos(ry_ratio))


# ── Eyelid occlusion centroid bias correction (Method C) ─────────────

def _eyelid_bias_correction(iris_cy: float, iris_r: float,
                              upper_lid_y: float,
                              ear: float) -> "tuple[float, float, float]":
    """
    Shift iris_cy upward to cancel the downward bias introduced by the upper
    eyelid partially occluding the iris disk.

    Derivation — circle-arc geometry
    ─────────────────────────────────
    Frame: math y↑, iris true centre at origin, radius R.
    Upper eyelid (modelled as a horizontal line) sits at math_y = d,
      where d = iris_cy_img − y_lid_img  (image coords y↓, d > 0 when
      the lid is above the iris centre as expected for normal open eyes).

    When d < R the lid creates an occluded cap above y = d.

    Cap geometry (standard circular-segment result):
      half-angle  θ = arccos(d / R)              θ ∈ [0, π]
      area        A_cap = R²(θ − sinθ cosθ)
      centroid_y  ȳ_cap = 2R sin³θ / (3(θ − sinθ cosθ))    [> 0]

    Visible major segment (below y = d) — centre-of-mass conservation:
      A_vis·ȳ_vis + A_cap·ȳ_cap = 0
      ȳ_vis = −2R sin³θ / (3(π − θ + sinθ cosθ))           [< 0]

    Image-coord implication (y↓):
      detected iris_cy = true_cy − ȳ_vis = true_cy + |ȳ_vis|
    So the detected centre is shifted downward by |ȳ_vis|.
    Correction: iris_cy_corrected = iris_cy_detected − |ȳ_vis|

    Sanity check (d = 0, half iris visible):
      bias = 2R / (3·π/2) = 4R/(3π) ≈ 0.424 R  ✓  (semicircle centroid)

    Gain note:
      The actual detector uses a Gaussian-weighted centroid (σ ≈ 7px, R ≈ 15px)
      pulled toward the MediaPipe landmark, so the geometric formula tends to
      over-predict the bias.  EYELID_CORRECTION_GAIN < 1.0 compensates; tune
      empirically by logging (occl_ratio, bias_px, sphere_pitch) during a
      slow vertical sweep.

    Args:
        iris_cy      : EMA-smoothed detected iris centre y [image px, y↓].
        iris_r       : EMA-smoothed iris radius [px].
        upper_lid_y  : y-coordinate of upper eyelid landmark above iris [px].
        ear          : current Eye Aspect Ratio (blink gate).

    Returns:
        (iris_cy_corrected, occlusion_ratio, bias_px)
          occlusion_ratio = d/R : ≥1 no occlusion, ~0.5 half, <0.15 blink.
          bias_px               : correction applied (0 when skipped).
    """
    EAR_BLINK = config.EAR_BLINK_REFERENCE                       # 0.15
    OCCL_MIN  = float(getattr(config, 'EYELID_OCCL_RATIO_MIN',  0.15))
    GAIN      = float(getattr(config, 'EYELID_CORRECTION_GAIN', 1.0))

    d = iris_cy - upper_lid_y          # positive when lid is above iris centre
    occlusion_ratio = d / max(iris_r, 1.0)

    # Blink or iris nearly covered: signal unreliable, skip correction.
    if ear < EAR_BLINK or occlusion_ratio < OCCL_MIN:
        return iris_cy, occlusion_ratio, 0.0

    # Lid above iris top edge: no occlusion, nothing to correct.
    if occlusion_ratio >= 1.0:
        return iris_cy, occlusion_ratio, 0.0

    # Partial occlusion: apply centroid bias correction.
    theta = math.acos(float(np.clip(occlusion_ratio, -1.0, 1.0)))
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    denom = math.pi - theta + sin_t * cos_t   # proportional to A_vis / R²
    if denom < 1e-9:
        return iris_cy, occlusion_ratio, 0.0

    bias_px = GAIN * (2.0 * iris_r * sin_t ** 3) / (3.0 * denom)
    return iris_cy - bias_px, occlusion_ratio, bias_px


# ── Debug info container ──────────────────────────────────────────────

class GazeDebugInfo:
    __slots__ = [
        'head_yaw', 'head_pitch', 'head_roll',
        'sphere_yaw_l', 'sphere_pitch_l',
        'sphere_yaw_r', 'sphere_pitch_r',
        'sphere_dbg_l', 'sphere_dbg_r',
        'iris_dbg_l', 'iris_dbg_r',
        'fore_yaw_l', 'fore_yaw_r',
        'vergence',
        'iris_cx_l', 'iris_cy_l', 'iris_r_l',
        'iris_cx_r', 'iris_cy_r', 'iris_r_r',
        'occl_ratio_l', 'occl_ratio_r',
        'bias_px_l', 'bias_px_r',
        'ear', 'is_blinking',
        'landmarks', 'R_head',
        'eye_quality_l', 'eye_quality_r',
        'eye_trust_v', 'eye_trust_h',
        'fused_yaw', 'fused_pitch',
        'gaze_rays',
        'Z_mm',
        'C_eye_l_mm', 'C_eye_r_mm',
    ]
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


# ── GazeEstimatorV12 ─────────────────────────────────────────────────

class GazeEstimatorV12:
    """Main estimator — camera frame → GazeRays + 12-D feature vector.

    Compared to v11:
      - iris_sphere_gaze from geometry.py
      - fuse_depth() for multi-source Z_mm
      - kappa stored and applied the same way; updated via set_kappa()
    """
    FEAT_DIM = 12

    def __init__(self, img_w: int, img_h: int,
                 blink_ratio: float = 0.75,
                 mp_scale: float = 1.0,
                 starburst_rmin: int = 4,
                 starburst_rmax: int = 26,
                 sphere_ema: float = 0.45,
                 iris_ema: float = 0.45,
                 camera_calib=None):

        print("[Loading] mediapipe ...", flush=True)
        import mediapipe as mp

        self.mp_w = max(1, int(img_w * mp_scale))
        self.mp_h = max(1, int(img_h * mp_scale))
        self.img_w = self.mp_w
        self.img_h = self.mp_h
        self.blink_ratio = blink_ratio
        self.starburst_rmin = starburst_rmin
        self.starburst_rmax = starburst_rmax
        self.feat_dim = self.FEAT_DIM

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.6)

        self._ear_history = deque(maxlen=60)
        self._R_head_ema  = None

        self._iris_l_ema   = np.zeros(3, np.float64); self._iris_l_init = False
        self._iris_r_ema   = np.zeros(3, np.float64); self._iris_r_init = False
        self._iris_ema_alpha = iris_ema
        self._sphere_ema     = sphere_ema

        _mc = getattr(config, 'OEF_MINCUTOFF_HZ', 1.2)
        _b  = getattr(config, 'OEF_BETA',         0.07)
        _dc = getattr(config, 'OEF_DCUTOFF_HZ',   1.0)
        if OneEuroFilterVec2 is not None:
            self._oef_l = OneEuroFilterVec2(freq=60.0, mincutoff=_mc, beta=_b, dcutoff=_dc)
            self._oef_r = OneEuroFilterVec2(freq=60.0, mincutoff=_mc, beta=_b, dcutoff=_dc)
        else:
            self._oef_l = self._oef_r = None

        self._gaze_cam_l_ema = np.array([0., 0., 1.], np.float64)
        self._gaze_cam_r_ema = np.array([0., 0., 1.], np.float64)

        if CameraCalib is not None:
            self._cam_calib = camera_calib if camera_calib is not None else CameraCalib.identity()
        else:
            self._cam_calib = None

        # Kappa correction — anatomical prior, fixed at init
        self._kappa_yaw   = 0.0
        self._kappa_pitch = 0.0

        print("[Loading] GazeEstimatorV12 ready.", flush=True)

    @property
    def _focal_px(self) -> float:
        """Focal length in pixels.

        Uses the calibrated camera matrix (K[0,0]) when available.
        Falls back to a 70° horizontal-FOV assumption: f = w / (2·tan(35°)).
        Most built-in webcams are 60–75°; the legacy default of f=img_w
        assumed a 53° FOV and overestimated Z_mm by ~30–40%.
        """
        if (self._cam_calib is not None and self._cam_calib.available
                and self._cam_calib.K is not None):
            return float(self._cam_calib.K[0, 0])
        return float(self.mp_w) / (2.0 * math.tan(math.radians(35.0)))

    def set_kappa(self, kappa_yaw_deg: float, kappa_pitch_deg: float):
        """Set kappa anatomical offset (yaw/pitch deg)."""
        self._kappa_yaw   = float(kappa_yaw_deg)
        self._kappa_pitch = float(kappa_pitch_deg)

    # Keep v11 name for compatibility
    set_head_local_kappa = set_kappa

    def reset_head_pose(self):
        self._R_head_ema = None

    # ── EAR ────────────────────────────────────────────────────────

    def _ear(self, lm):
        def _e6(o, i, t1, t2, b1, b2):
            pts = np.array([[lm[k].x, lm[k].y] for k in [o, i, t1, t2, b1, b2]])
            horiz = np.linalg.norm(pts[0]-pts[1]) + 1e-9
            return (np.linalg.norm(pts[2]-pts[4])+np.linalg.norm(pts[3]-pts[5])) / (2*horiz)
        return (_e6(EAR_L_OUTER,EAR_L_INNER,EAR_L_TOP1,EAR_L_TOP2,EAR_L_BOT1,EAR_L_BOT2) +
                _e6(EAR_R_OUTER,EAR_R_INNER,EAR_R_TOP1,EAR_R_TOP2,EAR_R_BOT1,EAR_R_BOT2)) / 2.0

    # ── Head pose + fused depth ─────────────────────────────────────

    def _estimate_head_pose(self, pts, w, h, iris_l_r_px=None, iris_r_r_px=None):
        """SVD head-pose with multi-source depth fusion.

        Returns (R_head, tvec) — tvec[2] = fused Z_mm.
        """
        p33  = pts[33][:2]
        p263 = pts[263][:2]
        p168 = pts[168][:2]

        iod_px = float(np.linalg.norm(p33 - p263)) + 1e-9
        focal  = self._focal_px
        Z_iod  = focal * config.IOD_MM / iod_px

        # Face-height depth source (forehead top to chin).
        # When head pitches forward, projected face height shrinks → Z_face inflates.
        # Correct with cos(pitch) from R_raw (available before Z is needed).
        face_h_px = float(abs(pts[FOREHEAD_IDX][1] - pts[CHIN_IDX][1])) + 1e-9
        Z_face    = focal * config.FACE_HEIGHT_MM / face_h_px

        # Rotation matrix
        plane = pts[FACE_PLANE_IDX].astype(np.float64)
        centroid = plane.mean(axis=0)
        _, _, Vt = np.linalg.svd(plane - centroid, full_matrices=False)
        z_ax = Vt[2].copy()
        if z_ax[2] < 0:
            z_ax = -z_ax

        x_ax = pts[263] - pts[33]
        x_ax -= np.dot(x_ax, z_ax) * z_ax
        x_ax /= np.linalg.norm(x_ax) + 1e-9
        if x_ax[0] < 0:
            x_ax = -x_ax

        y_ax = np.cross(z_ax, x_ax)
        y_ax /= np.linalg.norm(y_ax) + 1e-9
        if y_ax[1] < 0:
            y_ax = -y_ax
            z_ax = np.cross(x_ax, y_ax)

        R_raw = np.column_stack([x_ax, y_ax, z_ax]).astype(np.float64)

        # IOD foreshortening correction (yaw)
        _xz = math.hypot(R_raw[0, 2], R_raw[2, 2])
        _cos_yaw = float(np.clip(R_raw[2, 2] / max(_xz, 1e-6), 0.3, 1.0))
        Z_iod *= _cos_yaw

        # Face-height pitch correction: Z_face = Z_true / cos(pitch) when head
        # tilts forward, so multiply by cos(pitch) = _xz to undo the inflation.
        # (_xz = sqrt(R[0,2]²+R[2,2]²) = cos(pitch) because z_ax is unit)
        Z_face *= float(np.clip(_xz, 0.2, 1.0))

        # Iris depth sources (if iris radii available)
        Z_iris_l = None
        Z_iris_r = None
        R_iris_mm = getattr(config, 'R_IRIS_MM', 6.0)
        if iris_l_r_px is not None and iris_l_r_px > 2.0:
            Z_iris_l = focal * R_iris_mm / iris_l_r_px
        if iris_r_r_px is not None and iris_r_r_px > 2.0:
            Z_iris_r = focal * R_iris_mm / iris_r_r_px

        head_yaw_est = math.degrees(math.atan2(R_raw[0, 2], R_raw[2, 2]))
        Z_mm = fuse_depth(Z_iod, Z_face, Z_iris_l, Z_iris_r, head_yaw_est)

        # EMA-smooth rotation
        _EMA = 0.4
        if self._R_head_ema is None:
            self._R_head_ema = R_raw.copy()
        else:
            bl = _EMA*R_raw + (1-_EMA)*self._R_head_ema
            U, _, Vt2 = np.linalg.svd(bl)
            self._R_head_ema = U @ np.diag([1., 1., float(np.linalg.det(U@Vt2))]) @ Vt2

        Ox = (p168[0] - w/2.0) * Z_mm / focal
        Oy = (p168[1] - h/2.0) * Z_mm / focal
        tvec = np.array([Ox, Oy, Z_mm], dtype=np.float64)
        return self._R_head_ema, tvec

    @staticmethod
    def _project_z_to_face_plane(pts, centroid, z_axis):
        out = pts.copy()
        denom = max(float(z_axis[2]), 0.1)
        out[:, 2] = centroid[2] - (
            z_axis[0]*(out[:,0]-centroid[0]) + z_axis[1]*(out[:,1]-centroid[1])
        ) / denom
        return out

    # ── Main processing pipeline ──────────────────────────────────

    def process(self, frame: np.ndarray):
        """Process one camera frame.

        Returns (features, is_blinking, dbg) or (None, False, None).
        features : 12-D numpy array
        dbg      : GazeDebugInfo with gaze_rays (GazeRays)
        """
        small = cv2.resize(frame, (self.mp_w, self.mp_h), interpolation=cv2.INTER_LINEAR)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res   = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None, False, None

        lm = res.multi_face_landmarks[0].landmark
        all_pts = np.array([[l.x * self.mp_w, l.y * self.mp_h, l.z * self.mp_w]
                             for l in lm], np.float64)

        # Blink
        ear = self._ear(lm)
        self._ear_history.append(ear)
        thr = float(np.mean(self._ear_history))*self.blink_ratio \
              if len(self._ear_history) >= 30 else 0.18
        is_blinking = ear < thr

        # Iris detection (need r before head pose for depth fusion)
        l_outer = all_pts[L_EYE_OUTER, :2]; l_inner = all_pts[L_EYE_INNER, :2]
        l_top1  = all_pts[L_EYE_TOP1,  :2]; l_top2  = all_pts[L_EYE_TOP2,  :2]
        l_bot1  = all_pts[L_EYE_BOT1,  :2]; l_bot2  = all_pts[L_EYE_BOT2,  :2]
        l_mp    = all_pts[L_IRIS_CENTER,:2]

        r_outer = all_pts[R_EYE_OUTER, :2]; r_inner = all_pts[R_EYE_INNER, :2]
        r_top1  = all_pts[R_EYE_TOP1,  :2]; r_top2  = all_pts[R_EYE_TOP2,  :2]
        r_bot1  = all_pts[R_EYE_BOT1,  :2]; r_bot2  = all_pts[R_EYE_BOT2,  :2]
        r_mp    = all_pts[R_IRIS_CENTER,:2]

        l_top_avg = (l_top1 + l_top2) / 2.0
        l_bot_avg = (l_bot1 + l_bot2) / 2.0
        r_top_avg = (r_top1 + r_top2) / 2.0
        r_bot_avg = (r_bot1 + r_bot2) / 2.0

        l_cx, l_cy, l_r, dbg_l = detect_iris_center_morpho(
            gray, l_outer, l_inner, l_top_avg, l_bot_avg, l_mp,
            self.starburst_rmin, self.starburst_rmax)
        r_cx, r_cy, r_r, dbg_r = detect_iris_center_morpho(
            gray, r_outer, r_inner, r_top_avg, r_bot_avg, r_mp,
            self.starburst_rmin, self.starburst_rmax)

        # Iris EMA
        _ia = self._iris_ema_alpha
        if not self._iris_l_init:
            self._iris_l_ema[:] = [l_cx, l_cy, l_r]; self._iris_l_init = True
        else:
            self._iris_l_ema = _ia*np.array([l_cx,l_cy,l_r]) + (1-_ia)*self._iris_l_ema
        l_cx, l_cy, l_r = float(self._iris_l_ema[0]), float(self._iris_l_ema[1]), float(self._iris_l_ema[2])

        if not self._iris_r_init:
            self._iris_r_ema[:] = [r_cx, r_cy, r_r]; self._iris_r_init = True
        else:
            self._iris_r_ema = _ia*np.array([r_cx,r_cy,r_r]) + (1-_ia)*self._iris_r_ema
        r_cx, r_cy, r_r = float(self._iris_r_ema[0]), float(self._iris_r_ema[1]), float(self._iris_r_ema[2])

        # Eyelid occlusion centroid bias correction (Method C).
        # Applied after EMA so the smooth iris position is corrected using the
        # current frame's eyelid landmark.  upper_lid_y = mean of the two upper
        # eyelid margin landmarks (158/159 left, 385/386 right), which are
        # positioned roughly above the iris centre in the face mesh.
        l_cy, l_occl_ratio, l_bias_px = _eyelid_bias_correction(
            l_cy, l_r, float(l_top_avg[1]), ear)
        r_cy, r_occl_ratio, r_bias_px = _eyelid_bias_correction(
            r_cy, r_r, float(r_top_avg[1]), ear)

        # Head pose with fused depth
        R_head, tvec = self._estimate_head_pose(
            all_pts, self.mp_w, self.mp_h,
            iris_l_r_px=l_r, iris_r_r_px=r_r)
        Z_mm = float(tvec[2])

        head_yaw   = float(np.degrees(np.arctan2( R_head[0,2], R_head[2,2])))
        head_pitch = float(np.degrees(np.arctan2(-R_head[1,2],
                                       np.sqrt(R_head[0,2]**2 + R_head[2,2]**2))))
        head_roll  = float(np.degrees(np.arctan2( R_head[1,0], R_head[0,0])))

        plane_pts  = all_pts[FACE_PLANE_IDX].astype(np.float64)
        centroid   = plane_pts.mean(axis=0)
        z_axis_fp  = R_head[:, 2]

        sock_l_3d = self._project_z_to_face_plane(
            all_pts[L_SOCKET_IDX].astype(np.float64), centroid, z_axis_fp)
        sock_r_3d = self._project_z_to_face_plane(
            all_pts[R_SOCKET_IDX].astype(np.float64), centroid, z_axis_fp)

        _now = time.monotonic()

        # Sphere model
        _focal = self._focal_px
        sphere_l = iris_sphere_gaze(l_cx, l_cy, sock_l_3d, l_r, R_head, Z_mm, self.mp_w, self.mp_h, focal=_focal)
        sphere_r = iris_sphere_gaze(r_cx, r_cy, sock_r_3d, r_r, R_head, Z_mm, self.mp_w, self.mp_h, focal=_focal)

        def arcsin_fallback(iris_x, c_outer_x, c_inner_x, iris_y, top_y, bot_y):
            eye_w = abs(c_outer_x - c_inner_x) + 1e-9
            eye_h = abs(bot_y - top_y) + 1e-9
            dx_n  = (iris_x - (c_outer_x+c_inner_x)/2) / eye_w
            dy_n  = (iris_y - (top_y+bot_y)/2) / eye_h
            yaw_rad   = math.asin(max(-0.97, min(0.97, dx_n*3.5)))
            pitch_rad = math.asin(max(-0.97, min(0.97, dy_n*3.0)))
            yaw   = math.degrees(yaw_rad)
            pitch = math.degrees(pitch_rad)
            gx = math.sin(yaw_rad); gy = math.sin(pitch_rad)
            gz = -math.sqrt(max(0, 1.0 - gx*gx - gy*gy))
            return yaw, pitch, np.array([gx, gy, gz], dtype=np.float64)

        _sa = self._sphere_ema

        if sphere_l is not None:
            s_yaw_l, s_pitch_l, gaze_cam_l, sdbg_l = sphere_l
            if self._oef_l is not None:
                yaw_l, pitch_l = self._oef_l(s_yaw_l, s_pitch_l, t=_now)
            else:
                yaw_l, pitch_l = s_yaw_l, s_pitch_l
            self._gaze_cam_l_ema = _sa*gaze_cam_l + (1-_sa)*self._gaze_cam_l_ema
            gaze_cam_l = self._gaze_cam_l_ema
            sdbg_l['yaw'] = yaw_l; sdbg_l['pitch'] = pitch_l
        else:
            yaw_l, pitch_l, gaze_cam_l = arcsin_fallback(
                l_cx, float(l_outer[0]), float(l_inner[0]),
                l_cy, float(l_top_avg[1]), float(l_bot_avg[1]))
            sdbg_l = {'model': 'A', 'yaw': yaw_l, 'pitch': pitch_l}

        if sphere_r is not None:
            s_yaw_r, s_pitch_r, gaze_cam_r, sdbg_r = sphere_r
            if self._oef_r is not None:
                yaw_r, pitch_r = self._oef_r(s_yaw_r, s_pitch_r, t=_now)
            else:
                yaw_r, pitch_r = s_yaw_r, s_pitch_r
            self._gaze_cam_r_ema = _sa*gaze_cam_r + (1-_sa)*self._gaze_cam_r_ema
            gaze_cam_r = self._gaze_cam_r_ema
            sdbg_r['yaw'] = yaw_r; sdbg_r['pitch'] = pitch_r
        else:
            yaw_r, pitch_r, gaze_cam_r = arcsin_fallback(
                r_cx, float(r_outer[0]), float(r_inner[0]),
                r_cy, float(r_top_avg[1]), float(r_bot_avg[1]))
            sdbg_r = {'model': 'A', 'yaw': yaw_r, 'pitch': pitch_r}

        # Foreshortening — yaw only (pitch foreshortening is disabled:
        # eyelids occlude iris top/bottom ring points, so ry ≈ R_iris
        # regardless of actual vertical gaze; see v11 comment history)
        _fore_alpha_yaw = getattr(config, 'FORE_YAW_BLEND_ALPHA', 0.30)
        _fore_yaw_max   = getattr(config, 'FORE_YAW_MAX_DEG', 35.0)
        _undist_fn = self._cam_calib.undistort if (self._cam_calib is not None and
                                                    self._cam_calib.available) else None

        l_ring = all_pts[L_IRIS_RING]
        r_ring = all_pts[R_IRIS_RING]

        fore_l = iris_ellipse_foreshortening(l_ring, Z_mm, self.mp_w, self.mp_h, R_head, _undist_fn, focal=_focal)
        fore_r = iris_ellipse_foreshortening(r_ring, Z_mm, self.mp_w, self.mp_h, R_head, _undist_fn, focal=_focal)

        fore_yaw_l = fore_yaw_r = None

        if fore_l is not None and sphere_l is not None:
            _fm_y, _ = fore_l
            fore_yaw_l = float(np.clip(math.copysign(_fm_y, yaw_l) if abs(yaw_l) > 0.3 else _fm_y,
                                       -_fore_yaw_max, _fore_yaw_max))
            yaw_l = (1 - _fore_alpha_yaw) * yaw_l + _fore_alpha_yaw * fore_yaw_l

        if fore_r is not None and sphere_r is not None:
            _fm_y, _ = fore_r
            fore_yaw_r = float(np.clip(math.copysign(_fm_y, yaw_r) if abs(yaw_r) > 0.3 else _fm_y,
                                       -_fore_yaw_max, _fore_yaw_max))
            yaw_r = (1 - _fore_alpha_yaw) * yaw_r + _fore_alpha_yaw * fore_yaw_r

        # ATWGF trust fusion
        def cam_to_angles(gc):
            gc = gc / (np.linalg.norm(gc) + 1e-9)
            y = math.degrees(math.atan2( gc[0], -gc[2]))
            p = math.degrees(math.atan2(-gc[1],  math.sqrt(gc[0]**2 + gc[2]**2)))
            return y, p

        gaze_yaw_l, gaze_pitch_l = cam_to_angles(gaze_cam_l)
        gaze_yaw_r, gaze_pitch_r = cam_to_angles(gaze_cam_r)
        gaze_yaw_abs   = (gaze_yaw_l   + gaze_yaw_r)   / 2.0
        gaze_pitch_abs = (gaze_pitch_l + gaze_pitch_r) / 2.0

        eye_yaw_rel   = gaze_yaw_abs   - head_yaw
        eye_pitch_rel = gaze_pitch_abs - head_pitch

        EAR_BLINK = getattr(config, 'EAR_BLINK_REFERENCE', 0.15)
        EAR_OPEN  = getattr(config, 'EAR_OPEN_REFERENCE',  0.28)
        ear_trust = float(np.clip((ear - EAR_BLINK) / max(EAR_OPEN - EAR_BLINK, 1e-6), 0.0, 1.0))
        block_avg = (dbg_l.get('block_top_frac', 0.0) + dbg_r.get('block_top_frac', 0.0)) / 2.0
        V_FLOOR = getattr(config, 'EYE_TRUST_V_FLOOR', 0.0)
        eye_trust_v = float(np.clip(ear_trust * (1.0 - block_avg) + V_FLOOR, 0.0, 1.0))
        H_FLOOR = getattr(config, 'EYE_TRUST_H_FLOOR', 0.3)
        eye_trust_h = float(np.clip(ear_trust + H_FLOOR, 0.0, 1.0))

        fused_yaw   = head_yaw   + eye_trust_h * eye_yaw_rel
        fused_pitch = head_pitch + eye_trust_v * eye_pitch_rel

        head_size = float(np.linalg.norm(all_pts[L_EYE_OUTER,:2] - all_pts[R_EYE_OUTER,:2]))
        ox_norm_deg = math.degrees(math.atan2(float(tvec[0]), max(float(tvec[2]), 1.0)))
        oy_norm_deg = math.degrees(math.atan2(float(tvec[1]), max(float(tvec[2]), 1.0)))

        features = np.array([
            fused_yaw, fused_pitch,
            head_yaw,  head_pitch,
            eye_yaw_rel, eye_pitch_rel,
            eye_trust_v, eye_trust_h,
            yaw_l - yaw_r,   # vergence
            head_size,
            ox_norm_deg, oy_norm_deg,
        ], dtype=np.float64)

        # Metric eye centres
        def _px_to_mm(px_pos):
            return np.array([
                (px_pos[0] - self.mp_w/2.0) * Z_mm / _focal,
                (px_pos[1] - self.mp_h/2.0) * Z_mm / _focal,
                Z_mm,
            ], dtype=np.float64)

        C_eye_l_mm = sdbg_l.get('C_eye_mm', _px_to_mm(l_mp))
        C_eye_r_mm = sdbg_r.get('C_eye_mm', _px_to_mm(r_mp))

        # Per-eye iris quality weighting
        _R_iris_mm   = getattr(config, 'R_IRIS_MM', 6.0)
        _expected_r  = _R_iris_mm * _focal / max(Z_mm, 1.0)
        _EYE_Q_FLOOR = getattr(config, 'EYE_QUALITY_FLOOR', 0.15)
        _q_l = float(np.clip(l_r / max(_expected_r, 1.0), 0.0, 1.0))
        _q_r = float(np.clip(r_r / max(_expected_r, 1.0), 0.0, 1.0))
        _w_l = max(_q_l, _EYE_Q_FLOOR)
        _w_r = max(_q_r, _EYE_Q_FLOOR)
        _w_sum = _w_l + _w_r
        _w_l /= _w_sum; _w_r /= _w_sum

        def _make_gaze_dir(yaw_deg, pitch_deg):
            yr = math.radians(yaw_deg   + self._kappa_yaw)
            pr = math.radians(pitch_deg + self._kappa_pitch)
            lx = math.sin(yr) * math.cos(pr)
            ly = math.sin(pr)
            lz = -math.sqrt(max(0.0, 1.0 - lx*lx - ly*ly))
            g  = R_head @ np.array([lx, ly, lz], dtype=np.float64)
            n  = np.linalg.norm(g)
            return g / n if n > 1e-9 else np.array([0., 0., -1.], dtype=np.float64)

        gaze_dir_l = _make_gaze_dir(yaw_l, pitch_l)
        gaze_dir_r = _make_gaze_dir(yaw_r, pitch_r)

        gaze_rays = GazeRays(
            left=GazeRay(origin=C_eye_l_mm, direction=gaze_dir_l),
            right=GazeRay(origin=C_eye_r_mm, direction=gaze_dir_r),
        )

        dbg = GazeDebugInfo(
            head_yaw=head_yaw, head_pitch=head_pitch, head_roll=head_roll,
            sphere_yaw_l=yaw_l, sphere_pitch_l=pitch_l,
            sphere_yaw_r=yaw_r, sphere_pitch_r=pitch_r,
            sphere_dbg_l=sdbg_l, sphere_dbg_r=sdbg_r,
            iris_dbg_l=dbg_l, iris_dbg_r=dbg_r,
            fore_yaw_l=fore_yaw_l, fore_yaw_r=fore_yaw_r,
            vergence=yaw_l - yaw_r,
            iris_cx_l=l_cx, iris_cy_l=l_cy, iris_r_l=l_r,
            iris_cx_r=r_cx, iris_cy_r=r_cy, iris_r_r=r_r,
            occl_ratio_l=l_occl_ratio, occl_ratio_r=r_occl_ratio,
            bias_px_l=l_bias_px, bias_px_r=r_bias_px,
            ear=ear, is_blinking=is_blinking,
            landmarks=lm, R_head=R_head,
            eye_quality_l=_q_l, eye_quality_r=_q_r,
            eye_trust_v=eye_trust_v, eye_trust_h=eye_trust_h,
            fused_yaw=fused_yaw, fused_pitch=fused_pitch,
            gaze_rays=gaze_rays, Z_mm=Z_mm,
            C_eye_l_mm=C_eye_l_mm, C_eye_r_mm=C_eye_r_mm,
        )
        return features, is_blinking, dbg
