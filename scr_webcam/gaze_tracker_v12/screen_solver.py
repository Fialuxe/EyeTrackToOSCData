# =============================================================================
# file    : screen_solver.py
# role    : PRIMARY calibration solver.  Given N gaze rays + their screen
#           fractions, computes the screen plane in one linear algebra step.
#           No initial guess, no iterations, no optimizer.
#
# when_used:
#   Called by calibrate.py after the 9-point session collects all rays.
#   If it succeeds → ScreenPlane is built from its output.
#   If it fails (bad data / degenerate geometry) → falls back to sckg.py.
#
# algorithm:
#   For each ray (origin o_i, direction d_i) aimed at screen fraction (tx,ty):
#     The hit point S_i = P_TL + tx*e_x + ty*e_y must lie on the ray.
#     Constraint: (S_i − o_i) × d_i = 0   (cross-product = 0 if parallel)
#   This gives 3 linear equations per ray → 3N×9 system solved by lstsq.
#   Unknowns: the 9 numbers making up [P_TL, e_x, e_y].
#
# success_condition:
#   condition_number < 1e8   — system is well-determined
#   H_mm > 50, W_mm > 50    — screen has non-trivial size
#   screen_centre_Z < 0     — screen is on the correct side of the camera
#
# main_function : solve(ray_origins, optical_rays, targets_frac)
#                 → DirectSolverResult (.success, .P_TL, .e_x, .e_y, .H_mm …)
#
# why_this_replaces_sckg:
#   SCKG jointly optimises H_mm ↔ Z_mm which are scale-degenerate.
#   This solver never inverts Z: screen geometry falls out directly from
#   where the rays intersect a plane, so Z bias cannot tilt the screen.
# =============================================================================
"""
GazeTracker v12 — screen_solver.py
=====================================
Direct linear ray-plane solver for screen calibration.

Cross-product formulation: for each gaze ray (o_i, d_i) with known screen
fraction (tx_i, ty_i), S_i = P_TL + tx_i*e_x + ty_i*e_y must lie on the
ray, so (S_i - o_i) × d_i = 0 — linear in 9 unknowns [P_TL, e_x, e_y].

No optimizer, no initial guess, no priors. One lstsq call.

Why this replaces SCKG
----------------------
SCKG jointly optimises H_mm together with screen orientation.  H_mm is
observable only if Z_mm (eye depth) is accurate, but fuse_depth has a
residual head-pitch bias that creates a Z gradient across the screen
(top targets appear ~15% closer than bottom targets).  The optimizer
exploits the angular ambiguity H_mm ↔ Z_mm and converges to a degenerate
minimum (H→1000 mm, tilt→-66°) when the Z gradient is large enough.

This solver does not invert Z at all: screen orientation and size fall
out directly from where binocular gaze rays intersect the plane.  The Z
bias shifts the absolute position of the plane by a few mm but cannot tilt
it.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class DirectSolverResult:
    P_TL:             np.ndarray  # top-left corner in camera space (mm)
    e_x:              np.ndarray  # right-edge vector (mm), |e_x| = W_mm
    e_y:              np.ndarray  # down-edge vector (mm), |e_y| = H_mm
    H_mm:             float
    W_mm:             float
    tilt_deg:         float       # angle between e_y and camera-down [0,1,0] (deg)
    residual_rms:     float       # RMS of cross-product residuals
    condition_number: float       # condition number of A (< 1e6 is healthy)
    n_rays:           int
    success:          bool


def solve(ray_origins:  np.ndarray,
          optical_rays: np.ndarray,
          targets_frac: np.ndarray) -> DirectSolverResult:
    """Solve for screen plane geometry from calibration rays.

    Args:
        ray_origins  : (N, 3) eyeball centres in camera space (mm)
        optical_rays : (N, 3) gaze directions (need not be unit)
        targets_frac : (N, 2) screen fractions [(tx, ty), ...]
                       tx=0 left edge, tx=1 right; ty=0 top, ty=1 bottom

    Returns:
        DirectSolverResult — check .success before using.
    """
    o_arr = np.asarray(ray_origins,  dtype=np.float64)
    d_arr = np.asarray(optical_rays, dtype=np.float64)
    t_arr = np.asarray(targets_frac, dtype=np.float64)

    # Normalise directions
    norms = np.linalg.norm(d_arr, axis=1, keepdims=True)
    d_arr = d_arr / np.maximum(norms, 1e-9)

    N = len(t_arr)

    # Build 3N×9 system  A @ q = b
    # q = [P_TL[0..2], e_x[0..2], e_y[0..2]]
    # Each ray contributes 3 equations from (S_i - o_i) × d_i = 0
    # (all 3 components; redundant but harmless — lstsq handles it)
    A = np.zeros((3 * N, 9), dtype=np.float64)
    b = np.zeros(3 * N,      dtype=np.float64)

    for i in range(N):
        o  = o_arr[i]
        d  = d_arr[i]
        tx = t_arr[i, 0]
        ty = t_arr[i, 1]
        r0, r1, r2 = 3*i, 3*i+1, 3*i+2

        # Row 0: v[1]*d[2] - v[2]*d[1] = 0
        A[r0, 1] =  d[2];      A[r0, 2] = -d[1]
        A[r0, 4] =  tx * d[2]; A[r0, 5] = -tx * d[1]
        A[r0, 7] =  ty * d[2]; A[r0, 8] = -ty * d[1]
        b[r0] = o[1]*d[2] - o[2]*d[1]

        # Row 1: v[2]*d[0] - v[0]*d[2] = 0
        A[r1, 0] = -d[2];      A[r1, 2] =  d[0]
        A[r1, 3] = -tx * d[2]; A[r1, 5] =  tx * d[0]
        A[r1, 6] = -ty * d[2]; A[r1, 8] =  ty * d[0]
        b[r1] = o[2]*d[0] - o[0]*d[2]

        # Row 2: v[0]*d[1] - v[1]*d[0] = 0
        A[r2, 0] =  d[1];      A[r2, 1] = -d[0]
        A[r2, 3] =  tx * d[1]; A[r2, 4] = -tx * d[0]
        A[r2, 6] =  ty * d[1]; A[r2, 7] = -ty * d[0]
        b[r2] = o[0]*d[1] - o[1]*d[0]

    q, _, _, sv = np.linalg.lstsq(A, b, rcond=None)
    cond = float(sv[0] / max(float(sv[-1]), 1e-12))

    P_TL = q[0:3].copy()
    e_x  = q[3:6].copy()
    e_y  = q[6:9].copy()
    H_mm = float(np.linalg.norm(e_y))
    W_mm = float(np.linalg.norm(e_x))

    # Sign-fix: screen normal cross(e_x, e_y) must point toward user (+Z).
    # The cross-product equations are sign-symmetric; check and flip e_x if needed.
    if H_mm > 1e-3 and W_mm > 1e-3:
        n_check = np.cross(e_x / W_mm, e_y / H_mm)
        if n_check[2] < 0:
            e_x = -e_x

    # Tilt: angle between down-edge e_y and camera-down axis [0,1,0]
    tilt_deg = 90.0
    if H_mm > 1e-3:
        cos_t = float(np.clip(np.dot(e_y / H_mm, [0., 1., 0.]), -1., 1.))
        tilt_deg = math.degrees(math.acos(cos_t))

    rms = float(np.sqrt(np.mean((A @ q - b) ** 2)))
    scr_ctr_z = float((P_TL + 0.5 * e_x + 0.5 * e_y)[2])
    ok  = (cond < 1e8) and (H_mm > 50.0) and (W_mm > 50.0) and (scr_ctr_z < 0.0)

    scr_ctr = P_TL + 0.5 * e_x + 0.5 * e_y
    print(f"[DirectSolver] N={N}  "
          f"H={H_mm:.0f}mm ({H_mm/25.4:.1f}\")  W={W_mm:.0f}mm  "
          f"tilt={tilt_deg:.1f} deg  cond={cond:.1e}  rms={rms:.4f}")
    print(f"[DirectSolver] screen_centre=[{scr_ctr[0]:.0f}, {scr_ctr[1]:.0f}, {scr_ctr[2]:.0f}]mm  "
          f"P_TL=[{P_TL[0]:.0f}, {P_TL[1]:.0f}, {P_TL[2]:.0f}]mm  "
          f"{'OK' if ok else 'FAIL ('+('W<50' if W_mm<=50 else 'H<50' if H_mm<=50 else 'scr_Z>=0' if scr_ctr_z>=0 else 'cond>1e8')+')'}")

    return DirectSolverResult(
        P_TL=P_TL, e_x=e_x, e_y=e_y,
        H_mm=H_mm, W_mm=W_mm,
        tilt_deg=tilt_deg,
        residual_rms=rms,
        condition_number=cond,
        n_rays=N,
        success=ok,
    )
