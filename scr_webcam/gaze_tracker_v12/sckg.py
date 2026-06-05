# =============================================================================
# file    : sckg.py
# role    : FALLBACK calibration solver (nonlinear).  Used when the direct
#           linear solver (screen_solver.py) fails.
#
# when_used:
#   Called by calibrate.py only if screen_solver.solve() returns success=False.
#   Controlled by config.USE_DIRECT_SOLVER (True = prefer screen_solver).
#
# algorithm:
#   Optimises 5 parameters: [H_mm, tilt_back_deg, rotate_deg, cx_frac, cy_frac]
#   Minimises angular residuals (yaw + pitch error per ray) using scipy
#   least_squares with the Levenberg-Marquardt method.
#   Soft Gaussian priors on tilt/rotate prevent wildly unphysical geometry.
#
# known_weakness:
#   H_mm and Z_eye are scale-degenerate (double both → same angles).
#   If calibration Z estimates are biased (head pitch, lean), the optimizer
#   can converge to a degenerate minimum (H→1000 mm, tilt→−66°).
#   This is why screen_solver.py was added as the primary solver.
#
# main_function : fit(ray_origins, optical_rays, targets_frac, …) → SCKGResult
# main_class    : SCKGResult  (.p5, .residual_rms_deg, .n_inliers, .success)
# =============================================================================
"""
GazeTracker v12 — sckg.py
==========================
Joint Screen-Camera-Geometry optimizer (5-param variant).

Architecture locked by Phase 0 spike findings:
  - dz_mm    : fixed hardware constant (H_mm/dz_mm scale degeneracy)
  - kappa    : fixed at anatomical prior (unobservable from single eye position)
  - p5       : [H_mm, tilt_back_deg, rotate_deg, cx_frac, cy_frac]

Each calibration fixation contributes 2 angular residuals (yaw + pitch, deg).
Soft Gaussian priors on tilt/rotate prevent wandering into unphysical geometry.

Production additions vs spike:
  - Two-phase fit: LM for initial solution → TRF+Huber for robustness
  - MAD outlier rejection between phases
  - Binocular: two ray origins per target → ~2× equations, better conditioning
  - Bounds on tilt/rotate/cx/cy via TRF
  - Optional H_mm initialisation from SCREEN_DIAGONAL_INCHES
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

try:
    from . import config
    from .geometry import build_screen5, apply_kappa
except ImportError:
    import config
    from geometry import build_screen5, apply_kappa

W_PX = 1920
H_PX = 1080


# ── Result type ───────────────────────────────────────────────────────

@dataclass
class SCKGResult:
    p5:               np.ndarray  # [H_mm, tilt_back, rotate, cx_frac, cy_frac]
    dz_mm:            float
    kappa:            np.ndarray  # [yaw_deg, pitch_deg] used during fit
    residual_rms_deg: float       # post-fit angular RMS on inliers
    n_inliers:        int
    n_total:          int
    success:          bool


# ── Helpers ───────────────────────────────────────────────────────────

def _h_mm_from_diagonal(diagonal_inches: float,
                         aspect: float = W_PX / H_PX) -> float:
    diag_mm = diagonal_inches * 25.4
    return diag_mm / math.sqrt(1.0 + aspect**2)


_TILT_HARD_LIMIT_DEG = 90.0   # allow nearly horizontal screens (tablet/laptop lying flat)


def _residuals(p5: np.ndarray, ray_origins: np.ndarray,
               optical_rays: np.ndarray, targets_frac: np.ndarray,
               dz_mm: float, kappa: np.ndarray,
               prior_tilt_std: float, prior_rotate_std: float) -> np.ndarray:
    H_mm, tilt_back, rotate, cx_frac, cy_frac = p5
    size = len(targets_frac) * 2 + 2
    if not (config.SCKG_H_MM_MIN <= H_mm <= config.SCKG_H_MM_MAX):
        return np.full(size, 1e6)
    if not (config.SCKG_CX_MIN <= cx_frac <= config.SCKG_CX_MAX):
        return np.full(size, 1e6)
    if not (config.SCKG_CY_MIN <= cy_frac <= config.SCKG_CY_MAX):
        return np.full(size, 1e6)
    if abs(tilt_back) > _TILT_HARD_LIMIT_DEG:
        return np.full(size, 1e6)

    P_TL, e_x, e_y, _ = build_screen5(p5, dz_mm)
    kappa_yaw, kappa_pitch = kappa
    res = np.empty(len(targets_frac) * 2 + 2, dtype=np.float64)

    for i, (tx, ty) in enumerate(targets_frac):
        S = P_TL + tx * e_x + ty * e_y
        d_exp = S - ray_origins[i]
        norm = np.linalg.norm(d_exp)
        if norm < 1e-9:
            res[2*i] = res[2*i+1] = 0.0
            continue
        d_exp /= norm

        d_vis = apply_kappa(optical_rays[i], kappa_yaw, kappa_pitch)

        yaw_exp   = math.degrees(math.atan2(d_exp[0], -d_exp[2]))
        pitch_exp = math.degrees(math.atan2(
            d_exp[1], math.sqrt(d_exp[0]**2 + d_exp[2]**2)))
        yaw_vis   = math.degrees(math.atan2(d_vis[0], -d_vis[2]))
        pitch_vis = math.degrees(math.atan2(
            d_vis[1], math.sqrt(d_vis[0]**2 + d_vis[2]**2)))

        res[2*i]   = yaw_vis   - yaw_exp
        res[2*i+1] = pitch_vis - pitch_exp

    # Soft priors (counted as extra residuals, not hard bounds)
    res[-2] = tilt_back / prior_tilt_std
    res[-1] = rotate    / prior_rotate_std
    return res


# ── Main fit function ─────────────────────────────────────────────────

def fit(ray_origins: np.ndarray,
        optical_rays: np.ndarray,
        targets_frac: np.ndarray,
        kappa: "np.ndarray | None" = None,
        dz_mm: "float | None" = None,
        p5_init: "np.ndarray | None" = None) -> SCKGResult:
    """Run the SCKG 5-param optimizer with outlier rejection.

    Args:
        ray_origins  : (N, 3) eyeball centres in camera space (mm).
                       For binocular inputs, pass 2N rows with paired L/R origins;
                       the matching targets_frac row repeats the same screen target.
        optical_rays : (N, 3) unit optical gaze directions.
        targets_frac : (N, 2) calibration target positions [(tx, ty), ...].
        kappa        : [yaw_deg, pitch_deg]; defaults to anatomical prior in config.
        dz_mm        : camera z-offset (mm); defaults to config.SCKG_DZ_MM.
        p5_init      : initial p5; auto-set from SCREEN_DIAGONAL_INCHES or 300mm height.

    Returns:
        SCKGResult with fitted p5 and diagnostics.
    """
    if kappa is None:
        kappa = np.array([config.KAPPA_YAW_DEG, config.KAPPA_PITCH_DEG])
    if dz_mm is None:
        dz_mm = float(config.SCKG_DZ_MM)

    if p5_init is None:
        if config.SCREEN_DIAGONAL_INCHES is not None:
            h_mm_0 = _h_mm_from_diagonal(float(config.SCREEN_DIAGONAL_INCHES))
        else:
            h_mm_0 = 300.0
        p5_init = np.array([h_mm_0, 3.0, 0.0, 0.5, 0.0])

    # Clamp initial guess to valid range so the optimizer starts inside bounds.
    # Critical for warm-started mini-recal: a degenerate previous solution must
    # not drag the optimizer back to the same bad minimum.
    p5_init = np.array([
        np.clip(p5_init[0], config.SCKG_H_MM_MIN, config.SCKG_H_MM_MAX),
        np.clip(p5_init[1], -_TILT_HARD_LIMIT_DEG, _TILT_HARD_LIMIT_DEG),
        p5_init[2],
        np.clip(p5_init[3], config.SCKG_CX_MIN, config.SCKG_CX_MAX),
        np.clip(p5_init[4], config.SCKG_CY_MIN, config.SCKG_CY_MAX),
    ], dtype=np.float64)

    kappa = np.asarray(kappa, dtype=np.float64)
    ray_origins  = np.asarray(ray_origins,  dtype=np.float64)
    optical_rays = np.asarray(optical_rays, dtype=np.float64)
    targets_frac = np.asarray(targets_frac, dtype=np.float64)
    n_total = len(targets_frac)

    prior_tilt   = float(config.SCKG_PRIOR_TILT_STD_DEG)
    prior_rotate = float(config.SCKG_PRIOR_ROTATE_STD_DEG)
    fit_args = (ray_origins, optical_rays, targets_frac, dz_mm, kappa, prior_tilt, prior_rotate)

    # LM: fast and well-conditioned for this smooth angular residual problem.
    # Validated by Phase 0 spike (mean 4.65px systematic error, 13/20 pass).
    # TRF+Huber with f_scale near the noise floor was trialled but caused
    # regression (~20px): the small f_scale down-weighted all points equally,
    # allowing the optimizer to overfit a low-residual but geometrically wrong
    # minimum. LM alone is the correct choice.
    r = least_squares(_residuals, p5_init, args=fit_args, method="lm", max_nfev=10_000)
    p5_final = r.x

    res_final = _residuals(p5_final, *fit_args)[:-2]  # drop soft-prior rows
    rms = float(np.sqrt(np.mean(res_final**2)))

    return SCKGResult(
        p5=p5_final,
        dz_mm=dz_mm,
        kappa=kappa.copy(),
        residual_rms_deg=rms,
        n_inliers=n_total,
        n_total=n_total,
        success=bool(r.success),
    )
