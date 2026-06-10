# =============================================================================
# file    : detect.py
# role    : Per-eye iris centre detection.
#
# pipeline (per eye):
#   1. Socket-anchored ROI (not eyelids — eyelids move with the iris)
#   2. Otsu threshold + erosion → dark-region mask
#   3. Plain morphological centroid → starburst seed
#   4. Starburst (36 radial rays) → boundary points
#   5. RANSAC-Kasa circle fit on boundary → robust iris (cx, cy, r)
#      RANSAC filters eyelid/reflection outliers before the algebraic fit
#   6. Axis-separated deviation guard:
#        X: soft pull toward MediaPipe if deviation > 2.2r
#        Y: hard-clamp only at > 7r (downward gaze moves iris far from MP)
#   7. Eyelid occlusion bias correction (circle-arc geometry, gain=0.6)
#
# v13 vs v12:
#   - RANSAC wrapper around Kasa (main new accuracy contribution)
#   - EYELID_CORRECTION_GAIN = 0.6 (was 1.0 in v12, which overcorrects)
#   - eye_h_half = 0.75 × eye_width (same as v12 WIP; was 0.55 in committed v12)
# =============================================================================
"""GazeTracker v15 — detect.py"""

import math

import cv2
import numpy as np

try:
    from . import config
except ImportError:
    import config


# ── Starburst ─────────────────────────────────────────────────────────

def _starburst(gray_roi: np.ndarray, cx: float, cy: float,
               r_min: int, r_max: int,
               n_rays: int = 36,
               grad_blur: int = 3,
               block_top_frac: float = 0.0) -> list:
    """Cast radial gradient rays; return boundary points as [(x,y), ...]."""
    h, w = gray_roi.shape[:2]
    blurred = cv2.GaussianBlur(gray_roi, (grad_blur, grad_blur), 0) if grad_blur > 1 else gray_roi
    angles  = np.linspace(0, 2 * math.pi, n_rays, endpoint=False)
    pts     = []

    for angle in angles:
        if config.STARBURST_IGNORE_VERTICAL_RAYS:
            deg = math.degrees(angle) % 360
            if (60 < deg < 120) or (240 < deg < 300):
                continue
        if block_top_frac > 0.0:
            deg  = math.degrees(angle) % 360
            diff = min(abs(deg - 270.0), 360.0 - abs(deg - 270.0))
            if diff < block_top_frac * 90.0:
                continue

        cos_a, sin_a = math.cos(angle), math.sin(angle)
        prev = None; best_r = r_min; best_grad = -1.0
        best_pt = (int(round(cx + r_min * cos_a)), int(round(cy + r_min * sin_a)))
        for r in range(r_min, min(r_max + 1, min(h, w) // 2)):
            sx = int(round(cx + r * cos_a))
            sy = int(round(cy + r * sin_a))
            if sx < 0 or sx >= w or sy < 0 or sy >= h:
                break
            lum = float(blurred[sy, sx])
            if prev is not None:
                grad = lum - prev
                if grad > best_grad:
                    best_grad = grad; best_r = r; best_pt = (sx, sy)
            prev = lum
        pts.append(best_pt)
    return pts


# ── Circle fitting ────────────────────────────────────────────────────

def _fit_kasa(pts) -> tuple | None:
    """Algebraic least-squares circle fit (Kasa). Returns (cx, cy, r) or None."""
    if len(pts) < 4:
        return None
    arr = np.asarray(pts, dtype=np.float64)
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
    return float(cx), float(cy), float(math.sqrt(r_sq))


def _fit_3pt(p0, p1, p2) -> tuple | None:
    """Exact circle through 3 points. Returns (cx, cy, r) or None."""
    ax, ay = float(p0[0]), float(p0[1])
    bx, by = float(p1[0]), float(p1[1])
    cx, cy = float(p2[0]), float(p2[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None
    ux = ((ax**2 + ay**2) * (by - cy) +
          (bx**2 + by**2) * (cy - ay) +
          (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) +
          (bx**2 + by**2) * (ax - cx) +
          (cx**2 + cy**2) * (bx - ax)) / d
    r = math.hypot(ax - ux, ay - uy)
    return ux, uy, r


def _ransac_kasa(pts, max_iter: int = None, inlier_ratio: float = None) -> tuple | None:
    """RANSAC wrapper: sample 3 boundary points → minimal circle → count inliers
    → Kasa fit on best inlier set.

    Filters eyelid and corneal-reflection outliers before the algebraic fit.
    Returns (cx, cy, r) or None.
    """
    if max_iter    is None: max_iter    = config.RANSAC_ITERATIONS
    if inlier_ratio is None: inlier_ratio = config.RANSAC_INLIER_RATIO

    pts = np.asarray(pts, dtype=np.float64)
    n   = len(pts)
    if n < 5:
        return _fit_kasa(pts.tolist())

    rng          = np.random.default_rng()
    best_inliers = []

    for _ in range(max_iter):
        idx    = rng.choice(n, 3, replace=False)
        circle = _fit_3pt(pts[idx[0]], pts[idx[1]], pts[idx[2]])
        if circle is None:
            continue
        cx0, cy0, r0 = circle
        if r0 < 1.0:
            continue
        eps    = inlier_ratio * r0
        dists  = np.sqrt((pts[:, 0] - cx0) ** 2 + (pts[:, 1] - cy0) ** 2)
        mask   = np.abs(dists - r0) < eps
        if mask.sum() > len(best_inliers):
            best_inliers = pts[mask].tolist()

    if len(best_inliers) < 5:
        return _fit_kasa(pts.tolist())
    return _fit_kasa(best_inliers)


# ── Ellipse fitting ───────────────────────────────────────────────────

def _fit_ellipse_ams(pts) -> tuple | None:
    """Fitzgibbon AMS ellipse fit. Returns (cx, cy, r_major, r_minor, angle_deg) or None."""
    if len(pts) < 6:
        return None
    arr = np.array(pts, dtype=np.float32)
    try:
        (cx, cy), (Ma, ma), angle = cv2.fitEllipseAMS(arr)
    except Exception:
        return None
    if Ma < 1.0 or ma < 1.0:
        return None
    return float(cx), float(cy), float(Ma / 2), float(ma / 2), float(angle)


# ── Eyelid bias correction ────────────────────────────────────────────

def _eyelid_bias_correction(iris_cy: float, iris_r: float,
                             upper_lid_y: float, ear: float) -> float:
    """Shift iris_cy upward to cancel downward centroid bias from lid occlusion.

    Derivation: circle-arc centroid of the visible segment.
    When the upper lid is at distance d below the iris top, the segment
    half-angle θ = arccos(d/R), and the bias is:
        bias = 2R·sin³θ / (3·(π − θ + sin θ cos θ))

    Scaled by EYELID_CORRECTION_GAIN (0.6 in v13 — geometric formula overpredicts
    because the Gaussian-biased detector partially absorbs the bias).
    """
    occl_min = config.EYELID_OCCL_RATIO_MIN
    gain     = config.EYELID_CORRECTION_GAIN

    d = upper_lid_y - (iris_cy - iris_r)   # lid intrusion depth into iris
    if iris_r < 1e-3 or d <= 0:
        return iris_cy                       # no occlusion
    occl_ratio = d / iris_r
    if occl_ratio < occl_min:
        return iris_cy                       # too occluded — don't correct
    cos_theta = max(-1.0, min(1.0, 1.0 - occl_ratio))
    theta     = math.acos(cos_theta)
    sin_theta = math.sin(theta)
    denom     = math.pi - theta + sin_theta * math.cos(theta)
    if abs(denom) < 1e-9:
        return iris_cy
    bias_px = gain * (2 * iris_r * sin_theta ** 3) / (3.0 * denom)
    return iris_cy - bias_px


# ── Public API ────────────────────────────────────────────────────────

def detect_iris(gray: np.ndarray,
                eye_outer, eye_inner,
                eye_top, eye_bot,
                mp_iris,
                starburst_rmin: int = 4,
                starburst_rmax: int = 24) -> tuple:
    """Detect iris centre in a grayscale frame.

    Args:
        gray       : full-frame grayscale image
        eye_outer  : (x, y) outer canthus pixel  [landmark 33/263]
        eye_inner  : (x, y) inner canthus pixel  [landmark 133/362]
        eye_top    : (x, y) upper eyelid pixel   [landmark 159/386]
        eye_bot    : (x, y) lower eyelid pixel   [landmark 145/374]
        mp_iris    : (x, y) MediaPipe iris centre [landmark 468/473]
        starburst_rmin/rmax : radial search range (pixels)

    Returns (iris_cx, iris_cy, iris_r, occl_ratio, debug_dict)
    where coords are in full-frame pixel space.
    """
    h_img, w_img = gray.shape[:2]

    x1 = max(0, int(min(eye_outer[0], eye_inner[0])))
    x2 = min(w_img, int(max(eye_outer[0], eye_inner[0])))
    eye_w_px = abs(float(eye_outer[0]) - float(eye_inner[0]))

    # ROI y-bounds anchored to socket midpoint (not eyelids).
    y_socket  = (float(eye_outer[1]) + float(eye_inner[1])) / 2.0
    eye_h_half = eye_w_px * 0.75
    y1 = max(0, int(y_socket - eye_h_half))
    y2 = min(h_img, int(y_socket + eye_h_half))

    if x2 <= x1 + 2 or y2 <= y1 + 2:
        cx = float(mp_iris[0]); cy = float(mp_iris[1])
        r  = eye_w_px * 0.2
        return cx, cy, max(r, 1.0), 0.0, {"roi": None}, None

    roi  = gray[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    # Dark-region mask
    _, bw  = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ks     = max(3, int(min(rw, rh) * 0.12) | 1)
    eroded = cv2.erode(bw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)))

    mp_cx_roi = float(mp_iris[0]) - x1
    mp_cy_roi = float(mp_iris[1]) - y1

    W_px = eroded.astype(np.float32)
    sum_W = float(np.sum(W_px))
    if sum_W > 1e-6:
        Y_idx, X_idx = np.indices((rh, rw))
        morph_x = float(np.sum(X_idx * W_px) / sum_W)
        morph_y = float(np.sum(Y_idx * W_px) / sum_W)
        # Blend morphological centroid with MediaPipe iris to reduce seed bias
        seed_x = 0.6 * morph_x + 0.4 * mp_cx_roi
        seed_y = 0.6 * morph_y + 0.4 * mp_cy_roi
    else:
        seed_x, seed_y = mp_cx_roi, mp_cy_roi

    # Eyelid droop → block upper starburst rays
    top_to_seed = max(0.0, seed_y + y1 - float(eye_top[1]))
    eye_h_img   = max(1.0, float(eye_bot[1]) - float(eye_top[1]))
    asym        = top_to_seed / eye_h_img
    if asym < config.EYELID_DROOP_THRESHOLD:
        droop_amt    = (config.EYELID_DROOP_THRESHOLD - asym) / config.EYELID_DROOP_THRESHOLD
        block_top    = float(np.clip(droop_amt * config.EYELID_DROOP_MAX_BLOCK, 0.0, 1.0))
    else:
        block_top = 0.0

    sb_rmax = max(starburst_rmin + 4, int(eye_w_px * 0.28))
    r_min   = max(starburst_rmin, 2)
    r_max   = min(sb_rmax, min(rw, rh) // 2)

    # Mask corneal specular reflections before starburst.
    # Bright highlights pull boundary points inward on one side, biasing the circle centre.
    specular_thresh = float(np.percentile(roi, 92))
    specular_mask   = roi > max(specular_thresh, 200)
    if specular_mask.sum() < rw * rh * 0.25:
        roi_sb = roi.copy()
        bg_val = int(np.median(roi[~specular_mask])) if (~specular_mask).any() else 128
        roi_sb[specular_mask] = bg_val
    else:
        roi_sb = roi

    boundary_pts = _starburst(roi_sb, seed_x, seed_y, r_min, r_max,
                               n_rays=config.STARBURST_RAYS,
                               grad_blur=config.STARBURST_BLUR_KERNEL,
                               block_top_frac=block_top)

    # Try ellipse fit first (v14: better centre for off-axis gaze)
    fit_e = _fit_ellipse_ams(boundary_pts)
    use_ellipse = (
        fit_e is not None
        and fit_e[2] > 1.0
        and (fit_e[3] / fit_e[2]) < config.ELLIPSE_ASPECT_THRESHOLD
        and 0 <= fit_e[0] < rw and 0 <= fit_e[1] < rh
    )

    fit_c = _ransac_kasa(boundary_pts)
    circle_ok = (fit_c is not None
                 and 0 <= fit_c[0] < rw and 0 <= fit_c[1] < rh
                 and r_min * 0.5 < fit_c[2] < eye_w_px * 0.40)

    if use_ellipse:
        iris_cx = float(x1 + fit_e[0])
        iris_cy = float(y1 + fit_e[1])
        iris_r  = math.sqrt(fit_e[2] * fit_e[3])   # equivalent radius √(a·b)
    elif circle_ok:
        iris_cx = float(x1 + fit_c[0])
        iris_cy = float(y1 + fit_c[1])
        iris_r  = fit_c[2]
    else:
        iris_cx = float(x1 + seed_x)
        iris_cy = float(y1 + seed_y)
        iris_r  = float(np.median([math.hypot(p[0] - seed_x, p[1] - seed_y)
                                    for p in boundary_pts]) if boundary_pts else eye_w_px * 0.2)

    # Axis-separated deviation guard
    mp_cx = float(mp_iris[0])
    mp_cy = float(mp_iris[1])
    dev_warn = iris_r * config.IRIS_DEV_WARN_RATIO
    dev_max  = iris_r * config.IRIS_DEV_MAX_RATIO
    dist_x   = abs(iris_cx - mp_cx)
    dist_y   = abs(iris_cy - mp_cy)
    if dist_x > dev_warn:
        t_x = min(1.0, dist_x / (dev_max + 1e-9))
        iris_cx = (1.0 - t_x) * iris_cx + t_x * mp_cx
    if dist_y > dev_max:
        iris_cy = mp_cy

    # Eyelid occlusion bias correction
    upper_lid_y = float(eye_top[1])
    d_occl      = upper_lid_y - (iris_cy - iris_r)
    occl_ratio  = max(0.0, d_occl / (iris_r + 1e-9))
    ear_val     = 0.3   # placeholder; caller may supply real EAR
    iris_cy     = _eyelid_bias_correction(iris_cy, iris_r, upper_lid_y, ear_val)

    dbg = {
        "roi":        roi.copy(),
        "roi_x1":     x1,
        "roi_y1":     y1,
        "boundary":   boundary_pts,
        "seed":       (x1 + seed_x, y1 + seed_y),
        "occl_ratio": occl_ratio,
        "fit_type":   "ellipse" if use_ellipse else ("circle" if circle_ok else "seed"),
        "fit_e":      fit_e if use_ellipse else None,
    }

    # F1: expose ellipse params (full-frame coords) for 3D unprojection in gaze.py
    # Only expose when the ellipse was actually used for centre detection and is not
    # near-circular (aspect < ELLIPSE_UNPROJECT_ASPECT_MIN handles latter in geometry.py).
    ellipse_params = None
    if use_ellipse and fit_e is not None:
        e_cx_full = float(x1 + fit_e[0])
        e_cy_full = float(y1 + fit_e[1])
        ellipse_params = (e_cx_full, e_cy_full,
                          float(fit_e[2]), float(fit_e[3]),
                          float(fit_e[4]))  # (cx, cy, semi_a, semi_b, angle_deg)

    return iris_cx, iris_cy, iris_r, occl_ratio, dbg, ellipse_params
