# =============================================================================
# file    : config.py
# role    : Central constants — edit here, takes effect everywhere.
#
# v13 changes vs v12:
#   - EYELID_CORRECTION_GAIN dropped to 0.6 (v12's 1.0 overcorrects because
#     the geometric formula assumes uniform area; the detector is Gaussian-biased)
#   - NOSE_TIP_SELLION_MM added for 4th depth source
#   - SCKG params removed (no nonlinear solver in v13)
#   - Screen constants promoted to top-level (were buried in v12 config)
# =============================================================================
"""GazeTracker v14 — Configuration"""

import math

# ── Anatomical & Geometric ────────────────────────────────────────────
R_EYE_MM           = 12.0    # eyeball radius (mm)
R_IRIS_MM          = 6.0     # iris radius (mm)
IOD_MM             = 90.0    # outer-canthus IOD (landmarks 33/263), mm
FACE_HEIGHT_MM     = 175.0   # forehead (lm 10) to chin (lm 152), mm
NOSE_TIP_SELLION_MM = 25.0   # nose tip (lm 4) to sellion (lm 168), mm

# ── Kappa (optical → visual axis offset) ─────────────────────────────
KAPPA_YAW_DEG   = 3.0
KAPPA_PITCH_DEG = 1.0

# ── Outlier rejection ─────────────────────────────────────────────────
OUTLIER_MAD_K = 2.5

# ── Iris detection ────────────────────────────────────────────────────
STARBURST_RAYS                 = 36
STARBURST_BLUR_KERNEL          = 3
STARBURST_IGNORE_VERTICAL_RAYS = False   # keep vertical — critical for pitch
EYELID_DROOP_THRESHOLD         = 0.30
EYELID_DROOP_MAX_BLOCK         = 1.0

# Eyelid occlusion bias correction.
# 0.6 instead of v12's 1.0 — the Gaussian-weighted detector partially absorbs
# the geometric bias, so the full formula overcorrects by ~40%.
EYELID_OCCL_RATIO_MIN  = 0.15
EYELID_CORRECTION_GAIN = 0.6

# RANSAC circle fit (applied to starburst boundary points before Kasa)
RANSAC_ITERATIONS   = 20
RANSAC_INLIER_RATIO = 0.15   # |dist_from_circle - r| < ratio * r → inlier

# Iris deviation guard (axis-separated; horizontal only pulls, vertical hard-clamps)
IRIS_DEV_WARN_RATIO = 2.2   # X: soft pull threshold (× iris_r)
IRIS_DEV_MAX_RATIO  = 7.0   # Y: hard-clamp threshold (× iris_r)

# ── Blink detection ───────────────────────────────────────────────────
EAR_BLINK_REFERENCE = 0.15
EAR_OPEN_REFERENCE  = 0.28
BLINK_HOLD_MS       = 150

# ── One Euro Filter — sphere model angles ────────────────────────────
OEF_MINCUTOFF_HZ = 1.2
OEF_BETA         = 0.07
OEF_DCUTOFF_HZ   = 1.0

# ── One Euro Filter — screen coordinates ──────────────────────────────
OEF_SCREEN_MINCUTOFF = 1.5
OEF_SCREEN_BETA      = 0.007
OEF_SCREEN_DCUTOFF   = 1.0

# ── OSC output ────────────────────────────────────────────────────────
OSC_IP   = "127.0.0.1"
OSC_PORT = 9000

# ── Physical screen model ─────────────────────────────────────────────
# These are defaults written to ~/.gaze_v14/screen.json on first --setup run.
# Edit that file (or re-run --setup) to change for your monitor.
SCREEN_DIAGONAL_INCH = 24.0
SCREEN_ASPECT_W      = 16
SCREEN_ASPECT_H      = 9
CAMERA_BEZEL_MM      = 15.0   # camera lens → top edge of active screen area
CAMERA_DEPTH_MM      = 8.0    # camera protrudes this far in front of screen surface

# ── Calibration ───────────────────────────────────────────────────────
# v14 uses 5-point kappa calibration (TL, TR, Centre, BL, BR).
CALIB_CAPTURE_SECS  = 1.5    # seconds to collect samples per fixation point
CALIB_MOVE_SECS     = 0.7    # movement animation duration
CALIB_FLASH_SECS    = 0.3    # flash at the end of each capture
CALIB_MARGIN        = 0.05   # fractional margin from screen edge
CALIB_MIN_FRAMES    = 12     # minimum frames per fixation point

# ── Phase 1b: ellipse fit ─────────────────────────────────────────────
ELLIPSE_ASPECT_THRESHOLD = 0.85  # aspect < this → use ellipse centre

# ── Phase 2c: drift warning ───────────────────────────────────────────
DRIFT_WARN_VARIANCE = 0.0005  # 3 s gaze variance below this → show warning
