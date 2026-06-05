# =============================================================================
# file    : config.py
# role    : Central configuration — ALL tuneable constants live here.
#           Every other module imports this file; nothing is hard-coded
#           elsewhere.  Edit a value here → it takes effect everywhere.
#
# sections:
#   Anatomical & Geometric : eye/face size assumptions (R_EYE_MM, IOD_MM …)
#   SCKG Optimizer         : bounds for the fallback nonlinear solver
#   Kappa                  : anatomical offset between optical and visual axis
#   Drift Monitor          : thresholds that trigger auto-recalibration
#   Iris Detection         : starburst and eyelid occlusion knobs
#   Blink Detection        : EAR thresholds
#   ATWGF Trust Fusion     : how much to trust eye vs head for each gaze axis
#   One Euro Filter        : smoothing parameters for sphere model / screen
#   Calibration            : grid layout and capture timing
#   OSC Output             : IP / port for VRChat / VTube Studio
#   Solver selection       : USE_DIRECT_SOLVER — True = screen_solver.py (fast,
#                            linear), False = sckg.py (nonlinear, fallback)
#
# common_edits:
#   - Change camera source / resolution  → args in main.py, not here
#   - Change OSC destination             → OSC_IP / OSC_PORT
#   - Tune blink sensitivity             → EAR_BLINK_REFERENCE
#   - Tune calibration point count/time  → CURSOR_CALIB_* / CALIB_GRID_POINTS
#   - Disable drift auto-recal           → run with --no_drift flag in main.py
# =============================================================================
"""GazeTracker v12 — Configuration"""

import math

# ── Anatomical & Geometric ────────────────────────────────────────────
R_EYE_MM       = 12.0    # eyeball radius (mm) — sphere model
R_IRIS_MM      = 6.0     # iris radius (mm) — foreshortening + depth fusion
IOD_MM         = 90.0    # outer-canthus IOD (landmarks 33/263), mm
FACE_HEIGHT_MM = 175.0   # forehead-to-chin height (mm) — face-height depth source

# ── SCKG Joint Optimizer ──────────────────────────────────────────────
SCKG_PRIOR_TILT_STD_DEG   = 30.0    # soft prior σ on tilt_back (deg); widened to allow tablet/laptop flat-screen geometries
SCKG_PRIOR_ROTATE_STD_DEG = 8.0     # soft prior σ on rotate (deg)
SCKG_DZ_MM                = 8.0     # default camera z-offset (mm); external webcam
SCKG_H_MM_MIN             = 180.0   # optimizer hard lower bound on H_mm (≈11" height)
SCKG_H_MM_MAX             = 1000.0  # optimizer hard upper bound on H_mm
SCREEN_DIAGONAL_INCHES    = None    # if set, H_mm derived from diagonal + 16:9; None = estimate

# Camera fractional position bounds (cx_frac = horizontal, cy_frac = vertical)
SCKG_CX_MIN = 0.0;   SCKG_CX_MAX = 1.0
SCKG_CY_MIN = -2.00; SCKG_CY_MAX = 1.15  # widened: camera can be up to 200% of H above screen top

# ── Kappa (fixed anatomical offset, optical → visual axis) ────────────
KAPPA_YAW_DEG   = 3.0    # nasal offset (deg)
KAPPA_PITCH_DEG = 1.0    # upward offset (deg)

# ── Drift Monitor ─────────────────────────────────────────────────────
DRIFT_SOFT_PX      = 120.0   # rolling residual → trigger CONVERGING state
DRIFT_HARD_PX      = 300.0   # rolling residual → request mini-recalibration
CONVERGE_WAIT_SECS = 3.0     # seconds in CONVERGING before returning to CALIBRATED

# ── Outlier rejection ─────────────────────────────────────────────────
OUTLIER_MAD_K = 2.5   # drop calibration rays with residual > median + K*MAD

# ── Iris Detection ────────────────────────────────────────────────────
IRIS_DEV_WARN_RATIO            = 2.2
IRIS_DEV_MAX_RATIO             = 7.0
STARBURST_RAYS                 = 36
STARBURST_BLUR_KERNEL          = 3
STARBURST_IGNORE_VERTICAL_RAYS = False

# ── Eyelid Droop Detection ────────────────────────────────────────────
EYELID_DROOP_THRESHOLD = 0.30
EYELID_DROOP_MAX_BLOCK = 1.0

# ── Eyelid Occlusion Centroid Correction (Method C) ──────────────────
# When the upper lid partially occludes the iris, the detected iris centre
# is biased downward. The correction is derived analytically from circle-arc
# geometry (see _eyelid_bias_correction in estimate.py for derivation).
#
# EYELID_OCCL_RATIO_MIN : d/R below this → iris too occluded to trust;
#   treated as blink (correction skipped). Use 0.15 as blink boundary.
# EYELID_CORRECTION_GAIN : empirical scalar on the geometric prediction.
#   The formula assumes a uniform-area centroid; the actual detector uses a
#   Gaussian-weighted centroid biased toward the MP iris landmark (σ≈7px,
#   R≈15px), so geometric bias is partially absorbed → true gain < 1.0.
#   Start at 1.0 and reduce if pitch over-corrects; tune by logging
#   (occl_ratio, bias_px, sphere_pitch) over a vertical sweep.
EYELID_OCCL_RATIO_MIN  = 0.15
EYELID_CORRECTION_GAIN = 1.0

# ── Blink Detection ───────────────────────────────────────────────────
EAR_BLINK_REFERENCE = 0.15
EAR_OPEN_REFERENCE  = 0.28
BLINK_HOLD_MS       = 150

# ── ATWGF Trust Fusion ────────────────────────────────────────────────
EYE_TRUST_H_FLOOR        = 0.30
EYE_TRUST_V_FLOOR        = 1.0
EYE_QUALITY_FLOOR        = 0.15
HEAD_YAW_TRUST_START_DEG = 15.0
HEAD_YAW_TRUST_END_DEG   = 40.0

# ── Iris Ellipse Foreshortening ───────────────────────────────────────
FORE_MIN_RATIO         = 0.08
FORE_YAW_MAX_DEG     = 35.0
FORE_YAW_BLEND_ALPHA = 0.30

# ── One Euro Filter — sphere model angles ────────────────────────────
OEF_MINCUTOFF_HZ = 1.2
OEF_BETA         = 0.07
OEF_DCUTOFF_HZ   = 1.0

# ── One Euro Filter — screen coordinates ──────────────────────────────
OEF_SCREEN_MINCUTOFF = 1.5
OEF_SCREEN_BETA      = 0.007
OEF_SCREEN_DCUTOFF   = 1.0

# ── Calibration ───────────────────────────────────────────────────────
CALIB_GRID_POINTS           = 9     # 3×3 grid of cursor-follow targets
CALIB_MIN_FRAMES_PER_POINT  = 15
CALIB_MARGIN                = 0.05
CURSOR_CALIB_MOVE_SECS      = 0.7
CURSOR_CALIB_WAIT_SECS      = 0.4
CURSOR_CALIB_CAPTURE_SECS   = 1.5
CURSOR_CALIB_FLASH_SECS     = 0.35
CURSOR_CALIB_MIN_FRAMES     = 12

# Quality gate: reject sessions where eyes barely moved (head tracking instead).
# Eye-relative pitch span < 10° means the iris barely moved across the 9 targets,
# which causes the screen solver to receive near-parallel rays → predictions fail.
CALIB_MIN_PITCH_SPAN_DEG    =  8.0
CALIB_MIN_YAW_SPAN_DEG      =  4.0

# ── OSC Output ────────────────────────────────────────────────────────
OSC_IP   = "127.0.0.1"
OSC_PORT = 9000

# ── Camera Calibration ────────────────────────────────────────────────
CAMERA_CALIB_PATH = None

# ── Physical Screen Model ─────────────────────────────────────────────
# Set SCREEN_DIAGONAL_INCH to your monitor's diagonal to enable purely
# geometric screen placement (no affine solver or ray-plane fit needed).
# Camera is assumed at top-center of the screen.
#
# Example for a 27" 16:9 monitor with built-in webcam:
#   SCREEN_DIAGONAL_INCH = 27.0
#   CAMERA_BEZEL_MM      = 15.0   # camera-to-top-of-active-area (mm)
#   CAMERA_DEPTH_MM      = 8.0    # camera sensor protrudes in front of screen plane
SCREEN_DIAGONAL_INCH = None    # None = use calibration-based solver (old behaviour)
SCREEN_ASPECT_W      = 16      # aspect ratio width component
SCREEN_ASPECT_H      = 9       # aspect ratio height component
CAMERA_BEZEL_MM      = 15.0    # vertical dist camera → top screen edge (mm)
CAMERA_DEPTH_MM      = 8.0     # how far camera is in front of screen surface (mm)

# ── Solver selection ──────────────────────────────────────────────────
# True  → use direct linear solver (screen_solver.py) — recommended
# False → use legacy SCKG nonlinear optimizer (sckg.py)
USE_DIRECT_SOLVER = True
