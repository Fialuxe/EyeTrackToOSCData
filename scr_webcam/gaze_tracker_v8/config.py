"""
Gaze Tracker v8 — Configuration
=================================
Tunable parameters.  v8 adds geometric calibration constants on top of
the v7 signal-processing constants.
"""

import math

# ── Anatomical & Geometric ────────────────────────────────────────────
R_EYE_TO_IRIS_RATIO   = 1.98   # eyeball radius / iris radius
C_EYE_DEPTH_RATIO     = 0.65   # eyeball-centre depth relative to socket width
VEAR_BASE_RATIO       = 0.45   # vEAR baseline (iris above vertical centre)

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

# ── v8: Geometric Calibration ─────────────────────────────────────────
# Maximum binocular vergence distance (mm) to accept a sample.
# Samples with larger binocular ray separation are considered too noisy.
MAX_VERGENCE_DIST_MM      = 40.0

# Minimum number of valid frames per calibration corner.
CALIB_MIN_FRAMES_PER_CORNER = 15

# Screen margin for calibration targets (fraction of screen width/height).
CALIB_MARGIN              = 0.05

# Whether to capture an extra central calibration point.
CALIB_EXTRA_CENTER        = True

# ── v8: Outlier guard for tracking ───────────────────────────────────
OUTLIER_MAD_K             = 2.5   # kept for ReliabilityEstimator compat
