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

# ── vEAR vertical gaze (JP2021081788-inspired) ────────────────────────
# Converts vear_v units (percentage deviation × 100) to gaze degrees.
# vear_v = (VEAR_BASE_RATIO - gamma) × 100; gamma = d_top/(d_top+d_bot).
# Looking UP → gamma < VEAR_BASE_RATIO → vear_v > 0
# Pitch convention (positive = DOWN) → eye_pitch = -vear_v × SCALE
VEAR_TO_DEG_SCALE         = 0.8   # deg / vear_v unit  (tune if needed)

# ── Eyeball geometry (mm) ────────────────────────────────────────────
# Used by the 3D sphere-ray intersection model in iris_sphere_gaze.
R_EYE_MM = 12.0   # anatomical eyeball radius (mm); human average ≈ 11.5–12.5 mm

# ── Head-yaw trust penalty ────────────────────────────────────────────
# When the head turns away from centre the iris becomes partially hidden,
# reducing sphere-model reliability.  eye_trust is multiplied by
# (1 - penalty) where penalty ramps from 0→0.7 over this yaw range.
HEAD_YAW_TRUST_START_DEG  = 15.0  # no penalty below this angle
HEAD_YAW_TRUST_END_DEG    = 40.0  # full penalty (0.7) at or above this angle

# ── One Euro Filter — sphere model angles (degrees) ──────────────────
# Replaces the fixed-alpha EMA for per-eye yaw/pitch smoothing.
# mincutoff: cutoff (Hz) when gaze is stationary — lower → more jitter suppression
# beta:      speed coefficient (Hz per deg/s) — higher → less lag on fast saccades
# dcutoff:   derivative smoother cutoff (Hz) — leave at 1.0 unless overriding
OEF_MINCUTOFF_HZ   = 1.2   # cutoff (Hz) at rest — lower = smoother fixation
OEF_BETA           = 0.07  # cutoff increase per deg/s — raise for faster saccade response
OEF_DCUTOFF_HZ     = 1.0   # derivative smoother — low keeps noise from raising cutoff

# ── One Euro Filter — final screen coordinates (pixels) ───────────────
# beta units here are Hz per (px/s); a 3000 px/s saccade raises cutoff
# by 0.007 × 3000 = 21 Hz, keeping the cursor responsive.
OEF_SCREEN_MINCUTOFF = 1.5
OEF_SCREEN_BETA      = 0.007
OEF_SCREEN_DCUTOFF   = 1.0

# ── Cursor-follow calibration ─────────────────────────────────────────
CURSOR_CALIB_MOVE_SECS    = 0.7   # time to animate dot to next position
CURSOR_CALIB_WAIT_SECS    = 0.4   # settle time before capture starts
CURSOR_CALIB_CAPTURE_SECS = 1.5   # capture duration per target
CURSOR_CALIB_FLASH_SECS   = 0.35  # success flash duration
CURSOR_CALIB_MIN_FRAMES   = 12    # minimum valid frames to accept a point
