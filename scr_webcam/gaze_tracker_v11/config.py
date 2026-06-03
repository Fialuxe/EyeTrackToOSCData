"""
Gaze Tracker v11 — Configuration
==================================
v11 changes vs v10:
  - Removed TPS/GazeMapper constants (mapper abolished)
  - Screen plane fitted geometrically via fit_from_gaze_rays (least-squares)
  - Per-eye independent gaze rays enable proper binocular_intersect
"""

import math

# ── Anatomical & Geometric ────────────────────────────────────────────
R_EYE_TO_IRIS_RATIO   = 1.98
C_EYE_DEPTH_RATIO     = 0.65
VEAR_BASE_RATIO       = 0.45

# ── Signal Processing & Smoothing ────────────────────────────────────
MAX_JUMP_DIAG_RATIO       = 0.15
DEFAULT_EMA_ALPHA_SLOW    = 0.2
DEFAULT_EMA_ALPHA_FAST    = 0.9
DEFAULT_EMA_VEL_THRESHOLD_PX = 40.0

# ── Iris Detection ────────────────────────────────────────────────────
IRIS_MAX_AREA_RATIO_ROI   = 0.50
IRIS_DEV_WARN_RATIO       = 2.2
IRIS_DEV_MAX_RATIO        = 3.5
STARBURST_RAYS            = 36
STARBURST_BLUR_KERNEL     = 3
STARBURST_IGNORE_VERTICAL_RAYS = True

# ── Eyelid Droop Detection ────────────────────────────────────────────
EYELID_DROOP_THRESHOLD    = 0.30
EYELID_DROOP_MAX_BLOCK    = 1.0

# ── Blink Hold ────────────────────────────────────────────────────────
BLINK_HOLD_MS             = 150

# ── ATWGF Trust Fusion ────────────────────────────────────────────────
EAR_BLINK_REFERENCE       = 0.15
EAR_OPEN_REFERENCE        = 0.28
EYE_TRUST_H_FLOOR         = 0.30
EYE_TRUST_V_FLOOR         = 1.0

# ── Geometric Calibration ─────────────────────────────────────────────
MAX_VERGENCE_DIST_MM      = 40.0
CALIB_MIN_FRAMES_PER_CORNER = 15
CALIB_MARGIN              = 0.05
CALIB_EXTRA_CENTER        = True

# ── Outlier guard ─────────────────────────────────────────────────────
OUTLIER_MAD_K             = 2.5

# ── vEAR (deprecated, kept for debug) ────────────────────────────────
VEAR_TO_DEG_SCALE         = 0.8

# ── v10: Iris Ellipse Foreshortening ─────────────────────────────────
R_IRIS_MM              = 6.0
FORE_MIN_RATIO         = 0.08
FORE_YAW_MAX_DEG       = 35.0
FORE_PITCH_MAX_DEG     = 25.0
FORE_YAW_BLEND_ALPHA   = 0.30
FORE_PITCH_BLEND_ALPHA = 0.0

# ── vEAR-signed (non-patented vertical signal) ────────────────────────
VEAR_SIGNED_ALPHA  = 0.0
VEAR_SIGNED_SCALE  = 80.0
VEAR_REST_OFFSET   = 0.0

# ── Camera Calibration ────────────────────────────────────────────────
CAMERA_CALIB_PATH   = None

# ── Eyeball geometry (mm) ────────────────────────────────────────────
R_EYE_MM = 12.0

# ── Per-eye iris quality weighting ───────────────────────────────────
EYE_QUALITY_FLOOR  = 0.15

# ── Head-yaw trust penalty ────────────────────────────────────────────
HEAD_YAW_TRUST_START_DEG  = 15.0
HEAD_YAW_TRUST_END_DEG    = 40.0

# ── One Euro Filter — sphere model angles ────────────────────────────
OEF_MINCUTOFF_HZ   = 1.2
OEF_BETA           = 0.07
OEF_DCUTOFF_HZ     = 1.0

# ── One Euro Filter — final screen coordinates ────────────────────────
OEF_SCREEN_MINCUTOFF = 1.5
OEF_SCREEN_BETA      = 0.007
OEF_SCREEN_DCUTOFF   = 1.0

# ── Cursor-follow calibration ─────────────────────────────────────────
CURSOR_CALIB_MOVE_SECS    = 0.7
CURSOR_CALIB_WAIT_SECS    = 0.4
CURSOR_CALIB_CAPTURE_SECS = 1.5
CURSOR_CALIB_FLASH_SECS   = 0.35
CURSOR_CALIB_MIN_FRAMES   = 12
