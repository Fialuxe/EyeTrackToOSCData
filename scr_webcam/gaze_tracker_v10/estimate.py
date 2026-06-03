"""
Gaze feature estimation (estimate) — v10
==========================================
Takes a camera frame and produces a ``GazeRays`` object (metric eye rays
in camera space) plus a legacy 12-D feature vector and debug info.

Pipeline (all executed inside ``GazeEstimatorV8.process()``):
  1. MediaPipe FaceMesh — detect 478 facial landmarks
  2. Morphological mask + Starburst — locate iris centre
  3. Eyeball sphere model — compute per-eye yaw/pitch angles
  4. Iris ellipse foreshortening — blend corrected yaw/pitch (replaces vEAR)
  5. SVD head-pose — estimate head rotation matrix R_head
  6. Convert eye centres to metric mm (camera space)
  7. Assemble GazeRays(origin_l, dir_l, origin_r, dir_r) for screen.py
"""

import cv2
import numpy as np
import math
from collections import deque
from dataclasses import dataclass
import time

try:
    from . import config
    from .screen import GazeRay
    from .smooth import OneEuroFilterVec2
    from .camera_calib import CameraCalib
except ImportError:
    import config
    from screen import GazeRay
    from smooth import OneEuroFilterVec2
    from camera_calib import CameraCalib


@dataclass
class GazeRays:
    """Metric gaze rays for both eyes, in camera coordinate space (mm).

    Produced by GazeEstimatorV8.process() and consumed by screen.ScreenPlane
    for geometric gaze-to-screen mapping.
    """
    left:  GazeRay   # left eye ray  (origin in mm, direction unit vector)
    right: GazeRay   # right eye ray


# ──────────────────────────────────────────────────────────────────────
# MediaPipe Landmark Indices
# ──────────────────────────────────────────────────────────────────────
# Eye contour
L_EYE_OUTER  = 33;   L_EYE_INNER  = 133
L_EYE_TOP1   = 159;  L_EYE_TOP2   = 158
L_EYE_BOT1   = 145;  L_EYE_BOT2   = 153
L_IRIS_CENTER = 468

R_EYE_OUTER  = 263;  R_EYE_INNER  = 362
R_EYE_TOP1   = 386;  R_EYE_TOP2   = 385
R_EYE_BOT1   = 374;  R_EYE_BOT2   = 380
R_IRIS_CENTER = 473

# Iris ring (centre + 4 cardinal points)
L_IRIS_RING = [468, 469, 470, 471, 472]
R_IRIS_RING = [473, 474, 475, 476, 477]

# Eye socket anchors for eyeball-centre estimation (outer + inner corners only; eyelids move with rotation)
L_SOCKET_IDX = np.array([33, 133], dtype=np.int32)
R_SOCKET_IDX = np.array([263, 362], dtype=np.int32)

# Landmarks used for SVD head-plane estimation
FACE_PLANE_IDX = np.array([
    10, 109, 338, 234, 454, 93, 323, 152, 176, 400, 168, 6, 21, 251,
], dtype=np.int32)

# Face oval landmarks
FACE_OVAL_IDS = [
    10,338,297,332,284,251,389,356,454,323,361,288,
    397,365,379,378,400,377,152,148,176,149,150,136,
    172,58,132,93,234,127,162,21,54,103,67,109
]

# FaceMesh edge pairs for rendering (used by render.py)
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
_CONTOUR_IDX = np.array(sorted(FACEMESH_CONTOURS), dtype=np.int32)
_IRIS_IDX    = np.array(sorted(FACEMESH_IRISES),   dtype=np.int32)

# EAR (Eye Aspect Ratio) landmark indices
EAR_L_OUTER=33; EAR_L_INNER=133; EAR_L_TOP1=160; EAR_L_TOP2=158; EAR_L_BOT1=144; EAR_L_BOT2=153
EAR_R_OUTER=263;EAR_R_INNER=362; EAR_R_TOP1=387; EAR_R_TOP2=385; EAR_R_BOT1=373; EAR_R_BOT2=380



# ──────────────────────────────────────────────────────────────────────
# Starburst-variant iris boundary detection
# ──────────────────────────────────────────────────────────────────────
def _starburst_iris_radius(gray_roi: np.ndarray,
                            cx: float, cy: float,
                            r_min: int, r_max: int,
                            n_rays: int = 36,
                            grad_blur: int = 3,
                            block_top_frac: float = 0.0) -> tuple[float, list[tuple[int, int]]]:
    """block_top_frac: if > 0, rays within ±(block_top_frac*90°) of straight-up
    (angle ≈ 270° / −90° in image coords, where Y-down) are skipped.
    Use this when the upper eyelid droops and would corrupt the iris-center estimate.
    """
    """Estimate iris radius using radial luminance-gradient rays.

    Called by ``detect_iris_center_morpho()`` after the iris seed point
    has been located.

    Algorithm:
      1. Gaussian-blur the ROI to suppress high-frequency noise.
      2. Cast *n_rays* radial rays outward from (cx, cy).
      3. Along each ray, find the pixel with the steepest positive
         luminance gradient (iris-to-sclera boundary).
      4. Return the median boundary radius (robust to eyelid outliers) and boundary points.

    Returns:
        (Estimated iris radius, list of boundary coordinates (x, y))
    """
    h, w = gray_roi.shape[:2]
    if grad_blur > 1:
        blurred = cv2.GaussianBlur(gray_roi, (grad_blur, grad_blur), 0)
    else:
        blurred = gray_roi

    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    boundary_r = []
    boundary_pts = []

    # Pre-compute blocked arc: in image coords (Y-down), "straight up" is angle=270°
    # block_top_frac=1.0 → block all 90° above; 0.5 → block 45° arc either side of up
    block_half_deg = block_top_frac * 90.0

    for angle in angles:
        if config.STARBURST_IGNORE_VERTICAL_RAYS:
            deg = math.degrees(angle) % 360
            if (60 < deg < 120) or (240 < deg < 300):
                continue
        # Dynamic upper-eyelid masking: block rays pointing upward in image space
        if block_top_frac > 0.0:
            deg = math.degrees(angle) % 360
            # "Up" in image coords is 270° (sin is negative Y)
            diff = min(abs(deg - 270.0), 360.0 - abs(deg - 270.0))
            if diff < block_half_deg:
                continue

        cos_a = math.cos(angle); sin_a = math.sin(angle)
        prev_lum = None; best_r = r_min; best_grad = -1.0
        best_pt = (int(round(cx + r_min*cos_a)), int(round(cy + r_min*sin_a)))
        for r in range(r_min, min(r_max+1, min(h,w)//2)):
            sx = int(round(cx + r*cos_a)); sy = int(round(cy + r*sin_a))
            if sx < 0 or sx >= w or sy < 0 or sy >= h: break
            lum = float(blurred[sy, sx])
            if prev_lum is not None:
                grad = lum - prev_lum   # iris-to-sclera: luminance increases
                if grad > best_grad:
                    best_grad = grad; best_r = r; best_pt = (sx, sy)
            prev_lum = lum
        boundary_r.append(best_r)
        boundary_pts.append(best_pt)

    # Median filters out eyelid-direction ray outliers
    return float(np.median(boundary_r)), boundary_pts



# ──────────────────────────────────────────────────────────────────────
# Iris centre detection (morphological mask + Starburst)
# ──────────────────────────────────────────────────────────────────────
def detect_iris_center_morpho(gray: np.ndarray,
                               eye_outer: np.ndarray,
                               eye_inner: np.ndarray,
                               eye_top:   np.ndarray,
                               eye_bot:   np.ndarray,
                               mp_iris:   np.ndarray,
                               starburst_rmin: int = 4,
                               starburst_rmax: int = 24,
                               ) -> tuple[float, float, float, dict]:
    """Detect iris centre and radius via morphological erosion + Starburst.

    Called by ``GazeEstimatorV7.process()`` once per eye per frame.

    Steps:
      1. Crop a grayscale ROI around the eye using eyelid landmarks.
      2. Otsu-threshold + morphological erosion to isolate dark iris pixels.
      3. Fit an ellipse to the largest connected component as the search seed.
      4. Refine the radius with ``_starburst_iris_radius()``.
      5. Guard against large deviations from MediaPipe's iris landmark.

    Returns:
        (iris_cx, iris_cy, iris_r) — normalised [0, 1] coordinates and radius.
    """
    h_img, w_img = gray.shape[:2]

    outer_px = eye_outer; inner_px = eye_inner
    top_px   = eye_top;   bot_px   = eye_bot

    # ROI rectangle bounded by eye corners and eyelids
    x1 = max(0, int(min(outer_px[0], inner_px[0])))
    x2 = min(w_img, int(max(outer_px[0], inner_px[0])))
    y1 = max(0, int(top_px[1]))
    y2 = min(h_img, int(bot_px[1]))
    if x2 <= x1 or y2 <= y1:
        cx = float(mp_iris[0]); cy = float(mp_iris[1])
        r  = abs(float(eye_outer[0])-float(eye_inner[0])) * 0.2
        return cx, cy, max(r, 1.0), {"roi": None, "eroded": None, "seed": None, "refined_center": None, "boundary_pts": None, "iris_r_px": None}

    roi = gray[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    # ── Step 1: morphological erosion mask ──────────────────────────
    # Otsu binarisation (dark iris/pupil → white)
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Erode thin structures (e.g. glasses frames) while preserving iris core
    ks = max(3, int(min(rw,rh)*0.12) | 1)   # odd kernel size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    eroded = cv2.erode(bw, kernel, iterations=1)

    # ── Step 2: Spatial-Weighted Center of Mass (Patent-Safe Anti-Jitter) ──
    # MediaPipeの推測にはフレームごとのジッター（ブレ）があります。
    # しかし、特許にある「第2領域の切り出し（クロップ）」を行うと抵触リスクがあります。
    # そこで「切り出し」を一切行わず、領域全体（第1領域）の二値化マスクに対して、
    # MediaPipe座標を中心とした「ガウス重み（中心が高く、端に行くほど0に近づく）」を掛け算します。
    # この重み付きマスクの「重心（Center of Mass）」を求めることで：
    # 1. 物理的な画素群の重心なので、MediaPipeがブレても結果はピタッと安定する（ジッター撲滅）
    # 2. 端にあるまぶたの影はガウス重みで消えるため、半開きでも成功する（ノイズ排除）
    # 3. 領域を絞り込んでいない（全領域を計算している）ため、特許を完全に回避できる
    mp_cx_roi = float(mp_iris[0]) - x1
    mp_cy_roi = float(mp_iris[1]) - y1
    eye_w_px = abs(outer_px[0] - inner_px[0])

    Y, X = np.indices((rh, rw))
    sigma = max(3.0, eye_w_px * 0.18)
    g_weight = np.exp(-((X - mp_cx_roi)**2 + (Y - mp_cy_roi)**2) / (2 * sigma**2))

    W = eroded.astype(np.float32) * g_weight
    sum_W = np.sum(W)

    if sum_W > 1e-6:
        seed_x = float(np.sum(X * W) / sum_W)
        seed_y = float(np.sum(Y * W) / sum_W)
    else:
        seed_x, seed_y = mp_cx_roi, mp_cy_roi

    # ── Step 2b: Eyelid Asymmetry — detect downward gaze (Eyelid Droop) ─
    # Measure how close the upper eyelid is to the iris seed (in ROI coords).
    # top_px[1] is in image space; y1 is the ROI top offset.
    upper_dist_px = max(0.0, seed_y - 0.0)          # distance from seed to ROI top edge
    lower_dist_px = max(0.0, float(rh) - 1.0 - seed_y)  # distance from seed to ROI bottom edge
    eye_h_px = float(rh)

    # Normalised upper margin: 0.5 = centred, < 0.3 means iris has sunk toward upper eyelid
    # (In image coords, upper_dist_px shrinks when the iris moves upward, but when the *eyelid*
    # droops *downward* onto the iris, the ROI top edge (y1) is pushed down to track the eyelid,
    # so the true indicator is the *eyelid-to-seed* gap in full image space.)
    # Use landmark-space distances for a more reliable measure:
    top_to_seed_img  = max(0.0, seed_y + y1 - float(top_px[1]))   # how far seed is below the upper lid lm
    bot_to_seed_img  = max(0.0, float(bot_px[1]) - (seed_y + y1)) # how far seed is above the lower lid lm
    eye_h_img = max(1.0, float(bot_px[1]) - float(top_px[1]))

    # asymmetry_ratio: 0 = iris at top of eye opening, 1 = iris at bottom
    asymmetry_ratio = top_to_seed_img / eye_h_img  # ∈ [0, 1], ~0.5 when centred

    # Eyelid droop threshold: if upper eyelid covers more than ~35% of the iris zone from top,
    # the upper rays will be contaminated → start masking them progressively.
    # This uses the ratio purely as an image-processing trigger — NOT as a gaze-angle estimator.
    DROOP_THRESHOLD = getattr(config, 'EYELID_DROOP_THRESHOLD', 0.30)   # iris is in upper 30% of eye opening
    DROOP_MAX_BLOCK = getattr(config, 'EYELID_DROOP_MAX_BLOCK', 1.0)    # max fraction of 90° blocked
    if asymmetry_ratio < DROOP_THRESHOLD:
        droop_amount = (DROOP_THRESHOLD - asymmetry_ratio) / DROOP_THRESHOLD
        block_top_frac = float(np.clip(droop_amount * DROOP_MAX_BLOCK, 0.0, 1.0))
    else:
        block_top_frac = 0.0

    # ── Step 3: Refine iris boundary radius via Starburst ──────────
    # 重心（シード点）が極めて安定したため、暴れる原因だった円フィッティングを撤廃し、
    # 外れ値に強い「中央値（Median）」による半径計算に戻します。
    starburst_rmax = max(starburst_rmin + 4, int(eye_w_px * 0.28))
    r_min_px = max(starburst_rmin, 2)
    r_max_px = min(starburst_rmax, min(rw, rh)//2)
    iris_r_px, boundary_pts = _starburst_iris_radius(
        roi, seed_x, seed_y, r_min_px, r_max_px,
        block_top_frac=block_top_frac)

    # 最終的な中心座標は、非常に安定した「重み付き重心」をそのまま採用
    refined_cx = seed_x
    refined_cy = seed_y

    # Convert back to full-image coordinates
    iris_cx_img = float(x1 + refined_cx)
    iris_cy_img = float(y1 + refined_cy)

    # ── Step 4: guard against large deviation from MediaPipe iris ──
    mp_cx_img = float(mp_iris[0]); mp_cy_img = float(mp_iris[1])
    dist = math.hypot(iris_cx_img-mp_cx_img, iris_cy_img-mp_cy_img)
    if dist > iris_r_px * getattr(config, 'IRIS_DEV_WARN_RATIO', 2.2):
        dev_max = iris_r_px * getattr(config, 'IRIS_DEV_MAX_RATIO', 3.5)
        t = min(1.0, dist/(dev_max+1e-9))
        iris_cx_img = (1-t)*iris_cx_img + t*mp_cx_img
        iris_cy_img = (1-t)*iris_cy_img + t*mp_cy_img

    dbg = {
        "roi": roi.copy(),
        "eroded": eroded.copy() if 'eroded' in locals() else None,
        "seed": (seed_x, seed_y),
        "refined_center": (refined_cx, refined_cy),
        "iris_r_px": iris_r_px,
        "boundary_pts": boundary_pts,
        "roi_box": (x1, y1, x2, y2),
        "asymmetry_ratio": asymmetry_ratio,
        "block_top_frac": block_top_frac,
    }

    return iris_cx_img, iris_cy_img, max(iris_r_px, 1.0), dbg



# ──────────────────────────────────────────────────────────────────────
# Eyeball sphere model — gaze direction from iris position
# ──────────────────────────────────────────────────────────────────────
def iris_sphere_gaze(iris_cx: float, iris_cy: float,
                     socket_pts_3d: np.ndarray,
                     R_iris_2d: float,
                     R_head: np.ndarray,
                     Z_mm: float,
                     img_w: int,
                     img_h: int,
                     ) -> tuple[float, float, np.ndarray, dict] | None:
    """Compute per-eye gaze direction via 3D sphere-ray intersection in camera space (mm).

    All computation is performed in a single consistent 3-D coordinate system
    (camera space, unit = mm).  This eliminates the systematic bias that arose
    when the previous pixel-space sphere model mixed the 2-D iris pixel position
    with the 3-D eyeball-centre X/Y components: on a rotated face, the face-normal
    depth offset contributed a spurious horizontal displacement to C_eye that was
    incorrectly interpreted as an eye rotation.

    Algorithm:
      1. Convert socket landmarks to camera-space mm → eyeball centre C_mm.
      2. Form a camera ray d through the detected iris pixel.
      3. Intersect d with the eyeball sphere (radius R_EYE_MM) to get iris_3d_mm.
      4. gaze_cam = iris_3d_mm − C_mm  (pure 3-D, head-pose invariant).
      5. gaze_local = R_head.T @ gaze_cam  (head-local gaze).

    Args:
        iris_cx, iris_cy : Starburst-refined iris centre (image pixels).
        socket_pts_3d    : (N, 3) socket landmarks in isotropic pixel space.
        R_iris_2d        : iris radius in pixels (kept for API compatibility, unused).
        R_head           : (3, 3) head rotation from _estimate_head_pose.
        Z_mm             : head depth in mm (tvec[2] from IOD-based estimation).
        img_w, img_h     : image dimensions in pixels.

    Returns (yaw_deg, pitch_deg, gaze_cam_unit, debug_dict) or None.
    """
    fl = float(img_w)
    cx = img_w / 2.0
    cy = img_h / 2.0

    # ── Eyeball centre in camera space (mm) ──────────────────────────────
    # Project socket pixel mean to mm, then offset along face normal into head.
    sock_px   = socket_pts_3d.mean(axis=0)
    socket_mm = np.array([
        (sock_px[0] - cx) * Z_mm / fl,
        (sock_px[1] - cy) * Z_mm / fl,
        Z_mm,
    ], dtype=np.float64)

    R_eye_mm  = config.R_EYE_MM
    # Place eyeball centre exactly R_EYE_MM behind the socket along the face normal.
    # This guarantees: iris_px == socket_px  →  gaze_local = [0,0,−1]  (yaw=0),
    # which is the correct geometric invariant for the sphere-ray model.
    C_mm = socket_mm + R_head[:, 2] * R_eye_mm

    # ── Camera ray direction to iris (unit vector) ────────────────────────
    d = np.array([
        (iris_cx - cx) / fl,
        (iris_cy - cy) / fl,
        1.0,
    ], dtype=np.float64)
    d /= np.linalg.norm(d)

    # ── Sphere-ray intersection ────────────────────────────────────────────
    # ||t·d − C_mm||² = R²  →  t² − 2t(d·C) + |C|² − R² = 0
    b    = float(d @ C_mm)
    disc = b * b - float(C_mm @ C_mm) + R_eye_mm * R_eye_mm
    if disc < 0:
        # Ray misses sphere (extreme eccentricity / occlusion) → caller uses fallback
        return None

    t = b - math.sqrt(disc)   # smaller root = front (iris-side) surface
    if t <= 0:
        return None

    iris_3d_mm = t * d        # iris position in camera space (mm)

    # ── Gaze direction ────────────────────────────────────────────────────
    gaze_cam = iris_3d_mm - C_mm
    g_norm   = np.linalg.norm(gaze_cam)
    if g_norm < 1e-9:
        return None
    gaze_cam /= g_norm

    # Head-local gaze: R_head.T removes the head-rotation contribution
    gaze_local = R_head.T @ gaze_cam

    yaw_deg   = math.degrees(math.atan2(gaze_local[0], -gaze_local[2]))
    pitch_deg = math.degrees(math.atan2(
        gaze_local[1], math.sqrt(gaze_local[0]**2 + gaze_local[2]**2)))

    return yaw_deg, pitch_deg, gaze_cam, {
        'model':       'S3D',
        'C_eye':       C_mm.copy(),       # kept for field-name compatibility (now in mm)
        'C_eye_mm':    C_mm.copy(),       # explicit mm field for process() extraction
        'R_eye':       R_eye_mm,
        'iris_3d_mm':  iris_3d_mm.copy(),
        'gaze_cam':    gaze_cam.copy(),
        'gaze_local':  gaze_local.copy(),
        'yaw':         yaw_deg,
        'pitch':       pitch_deg,
    }



# ──────────────────────────────────────────────────────────────────────
# Iris ellipse foreshortening — gaze-angle magnitudes from iris shape
# ──────────────────────────────────────────────────────────────────────
def iris_ellipse_foreshortening(
        ring_pts_px: np.ndarray,
        Z_mm: float,
        img_w: int,
        img_h: int,
        R_head: np.ndarray,
        undistort_fn=None,
        R_iris_mm: float | None = None,
        min_ratio: float | None = None,
) -> tuple[float, float] | None:
    """Estimate per-eye gaze rotation magnitudes from iris ellipse shape.

    Measurements are taken in **head-local space**, not camera/image space.
    This is critical: the iris ring's apparent foreshortening in camera space
    reflects both head rotation and eye rotation.  Rotating the ring into the
    head-local frame (via R_head.T) removes the head contribution, leaving
    only the eye-rotation signal — which is the same reference frame as the
    sphere-model yaw/pitch angles.

    Geometry:
        rx_local = R_iris_mm * cos(eye_yaw_local)
        ry_local = R_iris_mm * cos(eye_pitch_local)
        → arccos(rx_local / R_iris_mm) = |eye_yaw_local|

    Args:
        ring_pts_px : (5, 2+) array — iris ring in pixel coords.
                      Layout: [center, right(3h), bottom(6h), left(9h), top(12h)].
                      Matches MediaPipe L_IRIS_RING / R_IRIS_RING order.
        Z_mm        : head depth (mm) from IOD-based estimation.
        img_w, img_h: frame dimensions (pixels); fl = img_w is assumed for
                      both axes, consistent with iris_sphere_gaze().
        R_head      : (3,3) head rotation matrix from _estimate_head_pose().
                      R_head.T transforms camera space → head-local space.
        undistort_fn: optional callable (pts_2d) → pts_2d for lens correction.
        R_iris_mm   : anatomical iris radius (mm); falls back to config value.
        min_ratio   : lower bound on rx/R_iris before arccos to prevent domain
                      errors; arccos(min_ratio) sets the effective angle cap.

    Returns:
        (yaw_mag_deg, pitch_mag_deg) — magnitudes (≥ 0) in degrees, or None.
    """
    if R_iris_mm is None:
        R_iris_mm = getattr(config, 'R_IRIS_MM', 6.0)
    if min_ratio is None:
        min_ratio = getattr(config, 'FORE_MIN_RATIO', 0.08)

    # Optionally undistort the 5 ring points
    pts_2d = ring_pts_px[:, :2].astype(np.float64)
    if undistort_fn is not None:
        pts_2d = undistort_fn(pts_2d)

    # Back-project pixel coords → camera-space mm using the same pinhole model
    # as iris_sphere_gaze(): fl = img_w for both axes, principal point = centre.
    fl = float(img_w)
    cx_img = img_w / 2.0
    cy_img = img_h / 2.0
    pts_cam = np.empty((5, 3), dtype=np.float64)
    pts_cam[:, 0] = (pts_2d[:, 0] - cx_img) * Z_mm / fl
    pts_cam[:, 1] = (pts_2d[:, 1] - cy_img) * Z_mm / fl
    pts_cam[:, 2] = Z_mm   # all ring points approximated at head depth

    # Rotate camera mm → head-local mm (removes head rotation contribution).
    # R_head @ local = camera  →  local = R_head.T @ camera
    pts_local = (R_head.T @ pts_cam.T).T   # (5, 3) in head-local mm

    # Semi-axes in head-local mm: ring order [center, right, bottom, left, top]
    rx = abs(pts_local[1, 0] - pts_local[3, 0]) / 2.0   # mm
    ry = abs(pts_local[2, 1] - pts_local[4, 1]) / 2.0   # mm

    # In head-local mm: rx = R_iris_mm * cos(eye_yaw_local)
    # r_ref is simply R_iris_mm (physical radius, no pixel conversion needed)
    rx_ratio = float(np.clip(rx / R_iris_mm, min_ratio, 1.0))
    ry_ratio = float(np.clip(ry / R_iris_mm, min_ratio, 1.0))

    return math.degrees(math.acos(rx_ratio)), math.degrees(math.acos(ry_ratio))


# ──────────────────────────────────────────────────────────────────────
# Vertical gaze component via vEAR (Vertical Eye Aspect Ratio)
# ──────────────────────────────────────────────────────────────────────
def compute_vear_pitch(iris_cy: float,
                        top1_y: float, top2_y: float,
                        bot1_y: float, bot2_y: float,
                        base_ratio: float = None) -> float:
    """Legacy vEAR using gamma = d_top/(d_top+d_bot) — kept for debug comparison only.

    JP2021081788 (Panasonic) risk: gamma = d_top/(d_top+d_bot) matches the
    patented formula.  Do NOT use in the active gaze pipeline.
    Use compute_vear_signed() instead.
    """
    d_top = (abs(iris_cy - top1_y) + abs(iris_cy - top2_y)) / 2.0
    d_bot = (abs(iris_cy - bot1_y) + abs(iris_cy - bot2_y)) / 2.0
    eye_h = d_top + d_bot + 1e-9
    gamma = d_top / eye_h
    if base_ratio is None:
        base_ratio = config.VEAR_BASE_RATIO
    vear_v = (base_ratio - gamma) * 100.0
    return float(np.clip(vear_v, -50, 50))


def compute_vear_signed(iris_cy: float,
                         top1_y: float, top2_y: float,
                         bot1_y: float, bot2_y: float,
                         iris_r: float,
                         rest_offset: float = 0.0) -> float:
    """Vertical iris position relative to eyelid midpoint, in iris-radius units.

    Non-patented alternative to JP2021081788 gamma = d_top/(d_top+d_bot).
    Normalises by iris radius rather than eye height, making the formula
    structurally distinct: the denominator is an independent iris-size
    measurement, not the sum of the same eyelid distances used in the numerator.

    Positive = iris below midpoint (looking down).
    Negative = iris above midpoint (looking up).
    Typical range: [-1.5, +1.5] iris radii.

    Args:
        iris_cy            : iris centre Y in image pixels.
        top1_y, top2_y     : two upper-eyelid landmark Y positions.
        bot1_y, bot2_y     : two lower-eyelid landmark Y positions.
        iris_r             : iris radius in pixels (Starburst-measured).
        rest_offset        : anatomical rest-position in same units (subtract).
    """
    midpoint_y = (top1_y + top2_y + bot1_y + bot2_y) / 4.0
    return float((iris_cy - midpoint_y) / max(iris_r, 1.0) - rest_offset)



# ──────────────────────────────────────────────────────────────────────
# GazeEstimatorV7 — main estimator
# ──────────────────────────────────────────────────────────────────────
class GazeDebugInfo:
    __slots__ = [
        'head_yaw', 'head_pitch', 'head_roll',
        'sphere_yaw_l', 'sphere_pitch_l',
        'sphere_yaw_r', 'sphere_pitch_r',
        'sphere_dbg_l', 'sphere_dbg_r',
        'iris_dbg_l', 'iris_dbg_r',
        'vear_v_l', 'vear_v_r',
        'fore_yaw_l', 'fore_pitch_l',   # foreshortening estimates (or None)
        'fore_yaw_r', 'fore_pitch_r',
        'vergence',
        'iris_cx_l', 'iris_cy_l', 'iris_r_l',
        'iris_cx_r', 'iris_cy_r', 'iris_r_r',
        'ear', 'is_blinking',
        'landmarks', 'R_head',
        'eye_quality_l', 'eye_quality_r',   # per-eye iris quality [0,1]
        'eye_trust_v', 'eye_trust_h',
        'fused_yaw', 'fused_pitch',
        'gaze_rays',      # GazeRays — metric rays for screen.py
        'Z_mm',           # estimated head depth (mm)
        'C_eye_l_mm',     # left  eyeball centre (mm, camera space)
        'C_eye_r_mm',     # right eyeball centre (mm, camera space)
    ]
    def __init__(self, **kw):
        for k,v in kw.items(): setattr(self,k,v)


class GazeEstimatorV8:
    """Main gaze estimator — frame in, GazeRays + feature vector out.

    Orchestrates the full estimation pipeline:
      - Eyeball sphere model for per-eye yaw/pitch
      - Morphological-erosion + Starburst for iris-centre detection
      - vEAR for vertical gaze correction
      - SVD-based head-pose (R_head)
      - Metric eye-centre conversion (pixel → mm via IOD depth)
      - GazeRays assembly for geometric screen mapping

    Instantiated once in ``main()`` and passed to both the calibration
    session and the tracking loop.
    """
    FEAT_DIM = 12

    def __init__(self, img_w: int, img_h: int,
                 blink_ratio: float = 0.75,
                 mp_scale: float = 1.0,
                 starburst_rmin: int = 4,
                 starburst_rmax: int = 26,
                 sphere_ema: float = 0.45,
                 iris_ema: float = 0.45,
                 camera_calib: "CameraCalib | None" = None):

        print("[Loading] mediapipe ...", flush=True)
        import mediapipe as mp

        self.mp_w = max(1, int(img_w*mp_scale)); self.mp_h = max(1, int(img_h*mp_scale))
        self.img_w = self.mp_w; self.img_h = self.mp_h
        self.blink_ratio = blink_ratio
        self.starburst_rmin = starburst_rmin; self.starburst_rmax = starburst_rmax
        self.feat_dim = self.FEAT_DIM

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.6)

        self._ear_history  = deque(maxlen=60)
        self._R_head_ema   = None

        # Iris centre & radius EMA
        self._iris_l_ema = np.zeros(3, np.float64); self._iris_l_init = False
        self._iris_r_ema = np.zeros(3, np.float64); self._iris_r_init = False
        self._iris_ema_alpha = iris_ema

        # One Euro Filter for per-eye sphere-model angles (yaw, pitch in degrees).
        # Replaces the fixed-alpha EMA: aggressive smoothing at rest (fixation),
        # transparent during saccades — both without trading one against the other.
        _mc = getattr(config, 'OEF_MINCUTOFF_HZ', 1.2)
        _b  = getattr(config, 'OEF_BETA',         0.05)
        _dc = getattr(config, 'OEF_DCUTOFF_HZ',   1.0)
        self._oef_l = OneEuroFilterVec2(freq=60.0, mincutoff=_mc, beta=_b, dcutoff=_dc)
        self._oef_r = OneEuroFilterVec2(freq=60.0, mincutoff=_mc, beta=_b, dcutoff=_dc)

        # Legacy EMA for gaze_cam vector (used only by ATWGF feature vector, not tracking)
        self._gaze_cam_l_ema = np.array([0., 0., 1.], np.float64)
        self._gaze_cam_r_ema = np.array([0., 0., 1.], np.float64)
        self._sphere_ema = sphere_ema   # kept for gaze_cam legacy EMA

        # v10: camera calibration for iris ring undistortion
        self._cam_calib: CameraCalib = camera_calib if camera_calib is not None else CameraCalib.identity()

        # Head-local kappa correction (set by set_head_local_kappa after Phase-2).
        # Applied in head-local frame before R_head composition so the correction
        # is pose-invariant (valid for any head orientation, not just calibration pose).
        self._kappa_yaw   = 0.0
        self._kappa_pitch = 0.0

        print("[Loading] Ready (v10: sphere-model + starburst + foreshortening).", flush=True)

    def set_head_local_kappa(self, kappa_yaw_deg: float, kappa_pitch_deg: float):
        """Set the head-local kappa correction angles (degrees).

        These are added to the sphere-model yaw/pitch (in head-local frame)
        before the R_head rotation is applied.  Because kappa is a property
        of the individual eye — not of screen position — correcting it in
        head-local space keeps the correction valid for any head orientation.
        """
        self._kappa_yaw   = float(kappa_yaw_deg)
        self._kappa_pitch = float(kappa_pitch_deg)
        print(f"[Kappa] head-local offsets: yaw={kappa_yaw_deg:+.2f}°  pitch={kappa_pitch_deg:+.2f}°")

    def reset_head_pose(self):
        self._R_head_ema = None

    # ── EAR (blink detection) ──────────────────────────────────────
    def _ear(self, lm):
        def _e6(o,i,t1,t2,b1,b2):
            pts = np.array([[lm[k].x,lm[k].y] for k in [o,i,t1,t2,b1,b2]])
            horiz = np.linalg.norm(pts[0]-pts[1])+1e-9
            return (np.linalg.norm(pts[2]-pts[4])+np.linalg.norm(pts[3]-pts[5]))/(2*horiz)
        return (_e6(EAR_L_OUTER,EAR_L_INNER,EAR_L_TOP1,EAR_L_TOP2,EAR_L_BOT1,EAR_L_BOT2)+
                _e6(EAR_R_OUTER,EAR_R_INNER,EAR_R_TOP1,EAR_R_TOP2,EAR_R_BOT1,EAR_R_BOT2))/2.0

    # ── SVD head-pose estimation + Rigid Depth Proxy ───────────────────
    def _estimate_head_pose(self, pts: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        # pts are already in isotropic pixel coordinates
        p33 = pts[33][:2]
        p263 = pts[263][:2]
        p168 = pts[168][:2]

        iod_px = float(np.linalg.norm(p33 - p263)) + 1e-9
        iod_mm = 65.0  # standard human inter-ocular distance in mm
        focal_length = float(w)

        Z_mm = focal_length * (iod_mm / iod_px)

        # 2. Stable Rotation Matrix (computed BEFORE tvec so we can use it to
        # correct Z_mm for IOD foreshortening — see below).
        plane = pts[FACE_PLANE_IDX].astype(np.float64)
        centroid = plane.mean(axis=0)
        _, _, Vt = np.linalg.svd(plane - centroid, full_matrices=False)
        z_ax = Vt[2].copy()
        if z_ax[2] < 0: z_ax = -z_ax  # Ensure it points IN (positive Z in MediaPipe)

        # X-axis is from left eye to right eye, orthogonalized to Z
        x_ax = pts[263] - pts[33]
        x_ax -= np.dot(x_ax, z_ax) * z_ax
        x_ax /= np.linalg.norm(x_ax) + 1e-9
        if x_ax[0] < 0: x_ax = -x_ax

        # Y-axis completes the orthonormal basis (pointing down)
        y_ax = np.cross(z_ax, x_ax)
        y_ax /= np.linalg.norm(y_ax) + 1e-9
        if y_ax[1] < 0:
            y_ax = -y_ax
            z_ax = np.cross(x_ax, y_ax)

        R_raw = np.column_stack([x_ax, y_ax, z_ax]).astype(np.float64)

        # IOD foreshortening correction: IOD is a horizontal measurement, so only
        # head yaw (horizontal rotation) shrinks the projected IOD in pixels.
        # head_yaw = atan2(R[0,2], R[2,2])  →  cos(yaw) = R[2,2]/hypot(R[0,2],R[2,2])
        # Pitch barely changes the horizontal IOD, so we correct yaw only.
        _xz = math.hypot(R_raw[0, 2], R_raw[2, 2])
        _cos_yaw = float(np.clip(R_raw[2, 2] / max(_xz, 1e-6), 0.3, 1.0))
        Z_mm *= _cos_yaw

        # Head center translation (approximated at nose bridge)
        Ox = (p168[0] - w/2.0) * Z_mm / focal_length
        Oy = (p168[1] - h/2.0) * Z_mm / focal_length
        tvec = np.array([Ox, Oy, Z_mm], dtype=np.float64)

        _EMA = 0.4
        if self._R_head_ema is None:
            self._R_head_ema = R_raw.copy()
        else:
            bl = _EMA*R_raw + (1-_EMA)*self._R_head_ema
            U,_,Vt2 = np.linalg.svd(bl)
            self._R_head_ema = U @ np.diag([1., 1., float(np.linalg.det(U@Vt2))]) @ Vt2

        return self._R_head_ema, tvec

    # ── Project socket points onto face plane (z correction) ───────
    @staticmethod
    def _project_z_to_face_plane(pts: np.ndarray, centroid: np.ndarray,
                                  z_axis: np.ndarray) -> np.ndarray:
        out = pts.copy()
        denom = max(float(z_axis[2]), 0.1)
        out[:, 2] = centroid[2] - (
            z_axis[0]*(out[:,0]-centroid[0]) + z_axis[1]*(out[:,1]-centroid[1])
        ) / denom
        return out

    # ── Main processing pipeline ──────────────────────────────────
    def process(self, frame: np.ndarray):
        small = cv2.resize(frame, (self.mp_w, self.mp_h), interpolation=cv2.INTER_LINEAR)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res   = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None, False, None

        lm = res.multi_face_landmarks[0].landmark
        # Convert ALL points to isotropic pixel space immediately! Z is scaled by width in MediaPipe.
        all_pts = np.array([[l.x * self.mp_w, l.y * self.mp_h, l.z * self.mp_w] for l in lm], np.float64)

        # Blink detection
        ear = self._ear(lm)
        self._ear_history.append(ear)
        thr = float(np.mean(self._ear_history))*self.blink_ratio if len(self._ear_history)>=30 else 0.18
        is_blinking = ear < thr

        # Head pose
        R_head, tvec = self._estimate_head_pose(all_pts, self.mp_w, self.mp_h)
        Z_mm = float(tvec[2])   # head depth (mm) — needed by 3-D sphere model below
        head_yaw   = float(np.degrees(np.arctan2( R_head[0,2], R_head[2,2])))
        head_pitch = float(np.degrees(np.arctan2(-R_head[1,2],
                                       np.sqrt(R_head[0,2]**2+R_head[2,2]**2))))
        head_roll  = float(np.degrees(np.arctan2( R_head[1,0], R_head[0,0])))

        # Face-plane normal (for z projection)
        plane_pts  = all_pts[FACE_PLANE_IDX].astype(np.float64)
        centroid   = plane_pts.mean(axis=0)
        _, _, Vt_p = np.linalg.svd(plane_pts - centroid, full_matrices=False)
        z_axis_fp  = R_head[:, 2]   # EMA-smoothed face normal

        # ── Iris centre detection (morphological mask + Starburst) ─
        l_outer = all_pts[L_EYE_OUTER, :2]; l_inner = all_pts[L_EYE_INNER, :2]
        l_top1  = all_pts[L_EYE_TOP1,  :2]; l_top2  = all_pts[L_EYE_TOP2,  :2]
        l_bot1  = all_pts[L_EYE_BOT1,  :2]; l_bot2  = all_pts[L_EYE_BOT2,  :2]
        l_mp    = all_pts[L_IRIS_CENTER,:2]

        r_outer = all_pts[R_EYE_OUTER, :2]; r_inner = all_pts[R_EYE_INNER, :2]
        r_top1  = all_pts[R_EYE_TOP1,  :2]; r_top2  = all_pts[R_EYE_TOP2,  :2]
        r_bot1  = all_pts[R_EYE_BOT1,  :2]; r_bot2  = all_pts[R_EYE_BOT2,  :2]
        r_mp    = all_pts[R_IRIS_CENTER,:2]

        # Average upper/lower eyelid points for eyelid position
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

        # Iris centre and radius EMA
        _ia = self._iris_ema_alpha
        if not self._iris_l_init:
            self._iris_l_ema[:] = [l_cx,l_cy,l_r]; self._iris_l_init = True
        else:
            self._iris_l_ema = _ia*np.array([l_cx,l_cy,l_r])+(1-_ia)*self._iris_l_ema
        l_cx, l_cy, l_r = float(self._iris_l_ema[0]), float(self._iris_l_ema[1]), float(self._iris_l_ema[2])

        if not self._iris_r_init:
            self._iris_r_ema[:] = [r_cx,r_cy,r_r]; self._iris_r_init = True
        else:
            self._iris_r_ema = _ia*np.array([r_cx,r_cy,r_r])+(1-_ia)*self._iris_r_ema
        r_cx, r_cy, r_r = float(self._iris_r_ema[0]), float(self._iris_r_ema[1]), float(self._iris_r_ema[2])

        # Timestamp for One Euro Filter rate estimation
        _now = time.monotonic()

        # ── Compute eye rotation angles via sphere model ───────────
        # Project socket 3D points onto the face plane for better accuracy
        sock_l_3d = self._project_z_to_face_plane(
            all_pts[L_SOCKET_IDX].astype(np.float64), centroid, z_axis_fp)
        sock_r_3d = self._project_z_to_face_plane(
            all_pts[R_SOCKET_IDX].astype(np.float64), centroid, z_axis_fp)

        sphere_l = iris_sphere_gaze(l_cx, l_cy, sock_l_3d, l_r, R_head,
                                    Z_mm, self.mp_w, self.mp_h)
        sphere_r = iris_sphere_gaze(r_cx, r_cy, sock_r_3d, r_r, R_head,
                                    Z_mm, self.mp_w, self.mp_h)

        # Arcsin fallback (when iris falls outside the sphere)
        def arcsin_fallback(iris_x, c_outer_x, c_inner_x, iris_y, top_y, bot_y):
            eye_w = abs(c_outer_x - c_inner_x) + 1e-9
            eye_h = abs(bot_y - top_y) + 1e-9
            dx_n  = (iris_x - (c_outer_x+c_inner_x)/2) / eye_w
            dy_n  = (iris_y - (top_y+bot_y)/2) / eye_h
            yaw_rad = math.asin(max(-0.97, min(0.97, dx_n*3.5)))
            pitch_rad = math.asin(max(-0.97, min(0.97, dy_n*3.0)))
            
            yaw = math.degrees(yaw_rad)
            pitch = math.degrees(pitch_rad)
            
            gx = math.sin(yaw_rad)
            gy = math.sin(pitch_rad)
            gz = math.sqrt(max(0, 1.0 - gx*gx - gy*gy))
            return yaw, pitch, np.array([gx, gy, gz], dtype=np.float64)

        _sa = self._sphere_ema  # still used for legacy gaze_cam EMA below

        if sphere_l is not None:
            s_yaw_l, s_pitch_l, gaze_cam_l, sdbg_l = sphere_l
            # One Euro Filter replaces the fixed-alpha EMA for sphere angles.
            # At fixation the filter is nearly silent; during saccades it lets
            # the full signal through — no manual alpha trade-off required.
            yaw_l, pitch_l = self._oef_l(s_yaw_l, s_pitch_l, t=_now)
            self._gaze_cam_l_ema = (_sa * gaze_cam_l
                                    + (1.0 - _sa) * self._gaze_cam_l_ema)
            gaze_cam_l = self._gaze_cam_l_ema
            sdbg_l['yaw'] = yaw_l; sdbg_l['pitch'] = pitch_l
        else:
            yaw_l, pitch_l, gaze_cam_l = arcsin_fallback(
                l_cx, float(l_outer[0]), float(l_inner[0]),
                l_cy, float(l_top_avg[1]), float(l_bot_avg[1]))
            sdbg_l = {'model': 'A', 'yaw': yaw_l, 'pitch': pitch_l}

        if sphere_r is not None:
            s_yaw_r, s_pitch_r, gaze_cam_r, sdbg_r = sphere_r
            yaw_r, pitch_r = self._oef_r(s_yaw_r, s_pitch_r, t=_now)
            self._gaze_cam_r_ema = (_sa * gaze_cam_r
                                    + (1.0 - _sa) * self._gaze_cam_r_ema)
            gaze_cam_r = self._gaze_cam_r_ema
            sdbg_r['yaw'] = yaw_r; sdbg_r['pitch'] = pitch_r
        else:
            yaw_r, pitch_r, gaze_cam_r = arcsin_fallback(
                r_cx, float(r_outer[0]), float(r_inner[0]),
                r_cy, float(r_top_avg[1]), float(r_bot_avg[1]))
            sdbg_r = {'model': 'A', 'yaw': yaw_r, 'pitch': pitch_r}

        # Vergence: binocular yaw difference (larger for near targets)
        vergence = yaw_l + yaw_r

        # ── v10: Iris ellipse foreshortening — blend into sphere angles ──
        # Uses iris ring semi-axes to independently measure rotation magnitude.
        # The sphere model provides the correct sign; foreshortening provides
        # a complementary magnitude estimate less sensitive to socket estimation
        # errors.  Yaw and pitch use separate alphas because eyelids reliably
        # occlude the iris top/bottom ring points, making ry ≈ R_iris regardless
        # of actual vertical gaze — foreshortening pitch is therefore always ≈ 0°.
        _fore_alpha_yaw   = getattr(config, 'FORE_YAW_BLEND_ALPHA',   0.30)
        _fore_alpha_pitch = getattr(config, 'FORE_PITCH_BLEND_ALPHA',  0.0)
        _fore_yaw_max   = getattr(config, 'FORE_YAW_MAX_DEG',   35.0)
        _fore_pitch_max = getattr(config, 'FORE_PITCH_MAX_DEG', 25.0)
        _undist_fn = self._cam_calib.undistort if self._cam_calib.available else None

        l_ring = all_pts[L_IRIS_RING]   # (5, 3)
        r_ring = all_pts[R_IRIS_RING]   # (5, 3)

        fore_l = iris_ellipse_foreshortening(
            l_ring, Z_mm, self.mp_w, self.mp_h, R_head, _undist_fn)
        fore_r = iris_ellipse_foreshortening(
            r_ring, Z_mm, self.mp_w, self.mp_h, R_head, _undist_fn)

        fore_yaw_l = fore_yaw_r = fore_pitch_l = fore_pitch_r = None

        if fore_l is not None and sphere_l is not None:
            _fm_y, _fm_p = fore_l
            # Sign from sphere model; fall back to positive when sphere angle ~0
            _sy = math.copysign(_fm_y, yaw_l)   if abs(yaw_l)   > 0.3 else _fm_y
            _sp = math.copysign(_fm_p, pitch_l) if abs(pitch_l) > 0.3 else _fm_p
            fore_yaw_l   = float(np.clip(_sy, -_fore_yaw_max,   _fore_yaw_max))
            fore_pitch_l = float(np.clip(_sp, -_fore_pitch_max, _fore_pitch_max))
            yaw_l   = (1.0 - _fore_alpha_yaw)   * yaw_l   + _fore_alpha_yaw   * fore_yaw_l
            pitch_l = (1.0 - _fore_alpha_pitch) * pitch_l + _fore_alpha_pitch * fore_pitch_l

        if fore_r is not None and sphere_r is not None:
            _fm_y, _fm_p = fore_r
            _sy = math.copysign(_fm_y, yaw_r)   if abs(yaw_r)   > 0.3 else _fm_y
            _sp = math.copysign(_fm_p, pitch_r) if abs(pitch_r) > 0.3 else _fm_p
            fore_yaw_r   = float(np.clip(_sy, -_fore_yaw_max,   _fore_yaw_max))
            fore_pitch_r = float(np.clip(_sp, -_fore_pitch_max, _fore_pitch_max))
            yaw_r   = (1.0 - _fore_alpha_yaw)   * yaw_r   + _fore_alpha_yaw   * fore_yaw_r
            pitch_r = (1.0 - _fore_alpha_pitch) * pitch_r + _fore_alpha_pitch * fore_pitch_r

        # ── vEAR-signed: non-patented vertical signal ─────────────────
        # Iris centre Y relative to eyelid midpoint, normalised by iris radius.
        # Provides vertical signal that sphere+foreshortening can't supply
        # (eyelids follow iris → absolute iris-Y barely moves across screen).
        #
        # Head-pose corrections applied here:
        # 1. Yaw foreshortening: STARBURST_IGNORE_VERTICAL_RAYS means iris_r
        #    tracks the horizontal semi-axis, which shrinks by cos(head_yaw).
        #    Dividing by cos(head_yaw) restores the true iris radius so the
        #    denominator doesn't falsely amplify vEAR when the head turns.
        # 2. Pitch depth offset: iris sits ~R_EYE_MM behind the eyelid plane.
        #    Head pitch projects this offset onto the image Y-axis, creating
        #    a false (iris_cy - midpoint_y) shift even with constant eye gaze.
        #    The bias in iris-radius units is (R_EYE_MM/R_IRIS_MM)*sin(pitch).
        _vear_alpha = getattr(config, 'VEAR_SIGNED_ALPHA', 0.0)
        _vear_scale = getattr(config, 'VEAR_SIGNED_SCALE', 80.0)
        _vear_rest  = getattr(config, 'VEAR_REST_OFFSET',  0.0)
        if _vear_alpha > 0:
            # Head-yaw foreshortening correction:
            # STARBURST_IGNORE_VERTICAL_RAYS means iris_r tracks the horizontal
            # semi-axis, which shrinks by cos(head_yaw) when the head turns.
            # Dividing by cos(head_yaw) restores the true iris radius so the
            # denominator doesn't falsely amplify vEAR when the head turns.
            # NOTE: head-pitch depth correction was removed — the sign depends on
            # the coordinate convention and incorrect sign was collapsing the vEAR
            # signal by ~80% at normal sitting posture.
            _cos_yaw = max(abs(math.cos(math.radians(head_yaw))), 0.25)
            l_r_hl = l_r / _cos_yaw
            r_r_hl = r_r / _cos_yaw
            vear_l = compute_vear_signed(l_cy,
                                         float(l_top1[1]), float(l_top2[1]),
                                         float(l_bot1[1]), float(l_bot2[1]),
                                         l_r_hl, rest_offset=_vear_rest)
            vear_r = compute_vear_signed(r_cy,
                                         float(r_top1[1]), float(r_top2[1]),
                                         float(r_bot1[1]), float(r_bot2[1]),
                                         r_r_hl, rest_offset=_vear_rest)
            vear_pitch_l = float(np.clip(vear_l * _vear_scale, -30.0, 30.0))
            vear_pitch_r = float(np.clip(vear_r * _vear_scale, -30.0, 30.0))
            pitch_l = (1.0 - _vear_alpha) * pitch_l + _vear_alpha * vear_pitch_l
            pitch_r = (1.0 - _vear_alpha) * pitch_r + _vear_alpha * vear_pitch_r

        # ── vEAR (kept for debug comparison; not used in gaze-direction pipeline) ──
        vear_v_l = compute_vear_pitch(l_cy,
                                       float(l_top1[1]), float(l_top2[1]),
                                       float(l_bot1[1]), float(l_bot2[1]))
        vear_v_r = compute_vear_pitch(r_cy,
                                       float(r_top1[1]), float(r_top2[1]),
                                       float(r_bot1[1]), float(r_bot2[1]))

        # ── ATWGF: Adaptive Trust-Weighted Gaze Fusion ────────────
        # Step 1: Absolute gaze angles in camera space (degrees) — unified units
        # gaze_cam is a camera-space unit vector that already encodes both
        # head rotation (via R_head) and eye rotation (iris sphere model).
        # Converting to degrees gives us the SAME unit as head_yaw/head_pitch.
        def cam_to_angles(gc):
            gc = gc / (np.linalg.norm(gc) + 1e-9)
            yaw   = math.degrees(math.atan2( gc[0], -gc[2]))
            pitch = math.degrees(math.atan2(-gc[1],  math.sqrt(gc[0]**2 + gc[2]**2)))
            return yaw, pitch

        gaze_yaw_l,   gaze_pitch_l   = cam_to_angles(gaze_cam_l)
        gaze_yaw_r,   gaze_pitch_r   = cam_to_angles(gaze_cam_r)
        gaze_yaw_abs  = (gaze_yaw_l   + gaze_yaw_r)   / 2.0   # deg
        gaze_pitch_abs= (gaze_pitch_l + gaze_pitch_r) / 2.0   # deg

        # Step 2: Eye-only relative rotation (head contribution subtracted)
        # Units: degrees — mathematically consistent subtraction
        eye_yaw_rel   = gaze_yaw_abs   - head_yaw    # deg  eye contribution to H
        eye_pitch_rel = gaze_pitch_abs - head_pitch  # deg  eye contribution to V

        # Step 3: Dynamic trust scores
        # Vertical trust: both EAR (blink detection) and eyelid droop penalty
        EAR_BLINK = getattr(config, 'EAR_BLINK_REFERENCE', 0.15)
        EAR_OPEN  = getattr(config, 'EAR_OPEN_REFERENCE',  0.28)
        ear_trust = float(np.clip((ear - EAR_BLINK) / max(EAR_OPEN - EAR_BLINK, 1e-6), 0.0, 1.0))
        block_avg = (dbg_l.get('block_top_frac', 0.0) + dbg_r.get('block_top_frac', 0.0)) / 2.0
        V_FLOOR = getattr(config, 'EYE_TRUST_V_FLOOR', 0.0)
        eye_trust_v = float(np.clip(ear_trust * (1.0 - block_avg) + V_FLOOR, 0.0, 1.0))
        # Horizontal trust: eyelid droop doesn't affect H, so give a floor
        H_FLOOR = getattr(config, 'EYE_TRUST_H_FLOOR', 0.3)
        eye_trust_h = float(np.clip(ear_trust + H_FLOOR, 0.0, 1.0))

        # Step 4: Trust-weighted fusion in degree space
        # Mathematical guarantee: trust=1 → gaze_abs; trust=0 → head_only
        fused_yaw   = head_yaw   + eye_trust_h * eye_yaw_rel   # deg
        fused_pitch = head_pitch + eye_trust_v * eye_pitch_rel  # deg

        # Step 5: Corrected vergence — proper binocular convergence angle
        # yaw_l - yaw_r > 0 for near targets, ≈ 0 for far/screen targets
        # This is the physiologically correct definition (version = sum, vergence = diff)
        vergence_proper = yaw_l - yaw_r   # deg  (head-local per-eye yaw from sphere model)

        # Step 6: head_size = inter-ocular distance in pixels (camera-distance proxy)
        # As user moves closer, IOD in pixels increases proportionally → scale signal
        head_size = float(np.linalg.norm(all_pts[L_EYE_OUTER, :2] - all_pts[R_EYE_OUTER, :2]))

        # Step 7: Normalised head translation (head lateral/vertical shift)
        # tvec = [Ox, Oy, Oz] in mm (from _estimate_head_pose).
        # ox_norm = Ox/Oz ≈ tan(horizontal_offset) ≈ horizontal_offset in radians.
        # Converting to degrees keeps units consistent with head_yaw/pitch.
        # Physical meaning: if user leans 5cm left at 60cm depth, ox_norm ≈ -4.8°.
        # This is the angular position of the head centre as seen from the camera,
        # which determines where the gaze ray hits the screen for a given gaze direction.
        ox_norm_deg = math.degrees(math.atan2(float(tvec[0]), max(float(tvec[2]), 1.0)))  # deg
        oy_norm_deg = math.degrees(math.atan2(float(tvec[1]), max(float(tvec[2]), 1.0)))  # deg

        # ── 12-D ATWGF Feature Vector ───────────────────────────────
        features = np.array([
            fused_yaw,          # [0]  deg  trust-weighted absolute horizontal gaze
            fused_pitch,        # [1]  deg  trust-weighted absolute vertical gaze
            head_yaw,           # [2]  deg  head horizontal (ML fallback when trust<1)
            head_pitch,         # [3]  deg  head vertical   (ML fallback when trust<1)
            eye_yaw_rel,        # [4]  deg  eye horizontal relative to head
            eye_pitch_rel,      # [5]  deg  eye vertical relative to head
            eye_trust_v,        # [6]  [0,1] vertical confidence score
            eye_trust_h,        # [7]  [0,1] horizontal confidence score
            vergence_proper,    # [8]  deg  binocular convergence (distance proxy)
            head_size,          # [9]  px   IOD (camera-distance scale proxy)
            ox_norm_deg,        # [10] deg  head horizontal translation (angular)
            oy_norm_deg,        # [11] deg  head vertical translation (angular)
        ], dtype=np.float64)

        # ── Metric eye-centre conversion (pixel → mm) ─────────────
        # focal_length is assumed = mp_w (as in _estimate_head_pose).
        # The IOD-based Z_mm converts pixel offsets from image centre to mm.
        fl = float(self.mp_w)   # assumed focal length in pixels
        Z_mm = float(tvec[2])   # head depth in mm

        def _px_to_mm(px_pos: np.ndarray) -> np.ndarray:
            """Convert a 2-D pixel landmark to a 3-D camera-space position (mm)."""
            return np.array([
                (px_pos[0] - self.mp_w / 2.0) * Z_mm / fl,
                (px_pos[1] - self.mp_h / 2.0) * Z_mm / fl,
                Z_mm,
            ], dtype=np.float64)

        # Eye centres: sphere model now returns C_eye_mm directly in camera-space mm.
        # Fallback to _px_to_mm only when arcsin_fallback was used (no C_eye_mm key).
        C_eye_l_mm = sdbg_l.get('C_eye_mm', _px_to_mm(l_mp))
        C_eye_r_mm = sdbg_r.get('C_eye_mm', _px_to_mm(r_mp))

        # ── Gaze direction: proper 3-D rotation composition via R_head ──
        #
        # Correct approach (replaces the broken scalar angle-addition):
        #   1. Reconstruct the eye-gaze unit vector in head-LOCAL space from
        #      the sphere-model angles (yaw/pitch are head-local by definition).
        #   2. Trust-weight the eye component toward head-forward [0,0,-1].
        #   3. Rotate head-local → camera space via R_head.
        #
        # This makes gaze tracking robust to any head rotation or translation
        # because R_head is re-estimated every frame from the face landmarks.
        # Simple scalar addition of camera-space head angles with head-local
        # eye angles (the previous approach) only works for small head turns
        # and breaks for roll or combined yaw+pitch because the axes decouple.

        # Head-local kappa correction: shift the averaged sphere-model angles
        # by the personal kappa offset BEFORE R_head composition.
        # This ensures the correction is pose-invariant (unlike screen-space TPS
        # which is only valid for the head pose used during calibration).
        #
        # Iris quality weighting: when one eye is occluded its iris_r drops to
        # near zero (starburst fails → returns raw MediaPipe estimate, which is
        # usually well below the expected physical size). Weight each eye by its
        # iris radius relative to the expected on-screen radius so a collapsed
        # iris (occluded eye) doesn't drag the average.
        _R_iris_mm  = getattr(config, 'R_IRIS_MM', 6.0)
        _expected_r = _R_iris_mm * float(self.mp_w) / max(Z_mm, 1.0)
        _EYE_Q_FLOOR = getattr(config, 'EYE_QUALITY_FLOOR', 0.15)
        _q_l = float(np.clip(l_r / max(_expected_r, 1.0), 0.0, 1.0))
        _q_r = float(np.clip(r_r / max(_expected_r, 1.0), 0.0, 1.0))
        # Only suppress an eye if its quality is below the floor threshold;
        # above the floor both eyes contribute proportionally.
        _w_l = max(_q_l, _EYE_Q_FLOOR)
        _w_r = max(_q_r, _EYE_Q_FLOOR)
        _w_sum = _w_l + _w_r
        _w_l /= _w_sum; _w_r /= _w_sum
        _sphere_yaw_avg   = _w_l * yaw_l   + _w_r * yaw_r   + self._kappa_yaw
        _sphere_pitch_avg = _w_l * pitch_l + _w_r * pitch_r + self._kappa_pitch

        # Head-yaw trust penalty: iris partially hidden when head turns >15°
        _YAW_START = getattr(config, 'HEAD_YAW_TRUST_START_DEG', 15.0)
        _YAW_END   = getattr(config, 'HEAD_YAW_TRUST_END_DEG',   40.0)
        _yaw_pen   = float(np.clip(
            (abs(head_yaw) - _YAW_START) / max(_YAW_END - _YAW_START, 1.0),
            0.0, 0.7))
        _eth_adj = eye_trust_h * (1.0 - _yaw_pen)
        _etv_adj = eye_trust_v * (1.0 - _yaw_pen)

        # Step 1: eye-gaze unit vector in head-local frame.
        # Convention (from iris_sphere_gaze): gaze_local = R_head.T @ gaze_cam,
        # with yaw = atan2(gaze_local[0], -gaze_local[2]) and
        #      pitch = atan2(gaze_local[1], sqrt(gaze_local[0]^2 + gaze_local[2]^2)).
        # Inverse: gaze_local = [sin(yr)*cos(pr), sin(pr), -cos(yr)*cos(pr)].
        _yr_loc = math.radians(_sphere_yaw_avg)
        _pr_loc = math.radians(_sphere_pitch_avg)
        _eye_local = np.array([
            math.sin(_yr_loc) * math.cos(_pr_loc),
            math.sin(_pr_loc),
            -math.cos(_yr_loc) * math.cos(_pr_loc),
        ], dtype=np.float64)

        # Step 2: trust-weighted blend toward head-forward [0,0,-1] in local frame.
        # trust=1 → full eye rotation; trust=0 → head looks straight ahead.
        _lx = _eth_adj * _eye_local[0]
        _ly = _etv_adj * _eye_local[1]
        _lz_sq = 1.0 - _lx * _lx - _ly * _ly
        _lz = -math.sqrt(max(0.0, _lz_sq))
        _gaze_local = np.array([_lx, _ly, _lz], dtype=np.float64)
        _nrm = np.linalg.norm(_gaze_local)
        if _nrm > 1e-9:
            _gaze_local /= _nrm

        # Step 3: rotate head-local → camera space via R_head.
        # gaze_cam = R_head @ gaze_local
        # This single matrix multiplication handles yaw, pitch, AND roll
        # simultaneously, so any head orientation is compensated automatically.
        gaze_dir_fused = R_head @ _gaze_local
        norm_fd = np.linalg.norm(gaze_dir_fused)
        if norm_fd < 1e-9:
            gaze_dir_fused = np.array([0., 0., -1.], dtype=np.float64)
        else:
            gaze_dir_fused /= norm_fd

        gaze_rays = GazeRays(
            left=GazeRay(origin=C_eye_l_mm, direction=gaze_dir_fused),
            right=GazeRay(origin=C_eye_r_mm, direction=gaze_dir_fused),
        )

        dbg = GazeDebugInfo(
            head_yaw=head_yaw, head_pitch=head_pitch, head_roll=head_roll,
            sphere_yaw_l=yaw_l, sphere_pitch_l=pitch_l,
            sphere_yaw_r=yaw_r, sphere_pitch_r=pitch_r,
            sphere_dbg_l=sdbg_l, sphere_dbg_r=sdbg_r,
            iris_dbg_l=dbg_l, iris_dbg_r=dbg_r,
            vear_v_l=vear_v_l, vear_v_r=vear_v_r,
            fore_yaw_l=fore_yaw_l, fore_pitch_l=fore_pitch_l,
            fore_yaw_r=fore_yaw_r, fore_pitch_r=fore_pitch_r,
            vergence=vergence_proper,
            iris_cx_l=l_cx, iris_cy_l=l_cy, iris_r_l=l_r,
            iris_cx_r=r_cx, iris_cy_r=r_cy, iris_r_r=r_r,
            ear=ear, is_blinking=is_blinking,
            landmarks=lm, R_head=R_head,
            eye_quality_l=_q_l, eye_quality_r=_q_r,
            eye_trust_v=eye_trust_v, eye_trust_h=eye_trust_h,
            fused_yaw=fused_yaw, fused_pitch=fused_pitch,
            gaze_rays=gaze_rays, Z_mm=Z_mm,
            C_eye_l_mm=C_eye_l_mm, C_eye_r_mm=C_eye_r_mm,
        )
        return features, is_blinking, dbg

