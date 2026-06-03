"""
Gaze Tracker v10 — Configuration
==================================
Tunable parameters.  v10 adds iris ellipse foreshortening constants and
camera calibration path on top of the v8/v9 signal-processing constants.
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
# Vertical trust floor: EAR is computed in non-isotropic normalized image
# coordinates (1280px wide / 720px tall).  For a 16:9 webcam the measured EAR
# is systematically lower than the isotropic value, causing ear_trust to be
# 0.2-0.4 even for a fully open eye → 3-5× pitch compression.
# Blink frames are already excluded by the blink-hold filter, so applying
# ear_trust a second time in the gaze blend is redundant and harmful.
# Set EYE_TRUST_V_FLOOR=1.0 to use eyelid-droop-only vertical trust.
EYE_TRUST_V_FLOOR         = 1.0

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

# ── vEAR vertical gaze (JP2021081788-inspired) — DEPRECATED in v10 ────
# Kept for debug/comparison; no longer used in the gaze-direction pipeline.
# Replaced by iris ellipse foreshortening (see below).
VEAR_TO_DEG_SCALE         = 0.8   # deg / vear_v unit

# ── v10: Iris Ellipse Foreshortening ─────────────────────────────────
# Replaces vEAR.  MediaPipe iris ring (landmarks 468-477) semi-axes are
# compared to the expected iris radius in pixels (R_IRIS_MM * fl / Z_mm).
# The ratio = cos(rotation_angle), so arccos gives the rotation magnitude.
#
# R_IRIS_MM:       anatomical iris radius (mm); human average ≈ 5.5–6.5 mm
# FORE_MIN_RATIO:  minimum ratio before arccos (prevents domain errors);
#                  arccos(0.05) ≈ 87° — effectively caps at this angle
# FORE_YAW_MAX_DEG:       hard clamp on foreshortening yaw output
# FORE_PITCH_MAX_DEG:     hard clamp on foreshortening pitch output
# FORE_YAW_BLEND_ALPHA:   horizontal blend weight (foreshortening vs sphere)
# FORE_PITCH_BLEND_ALPHA: vertical blend weight — set to 0 because eyelid
#                         occlusion makes ry unreliable for pitch estimation
R_IRIS_MM              = 6.0    # anatomical iris radius (mm)
FORE_MIN_RATIO         = 0.08   # minimum rx/r_ref or ry/r_ref before arccos
FORE_YAW_MAX_DEG       = 35.0   # hard clamp on per-eye yaw estimate (deg)
FORE_PITCH_MAX_DEG     = 25.0   # hard clamp on per-eye pitch estimate (deg)
# Horizontal foreshortening (rx) is reliable — eyelids don't occlude the left/right
# iris ring points, so arccos(rx/R_iris) tracks horizontal rotation well.
# Vertical foreshortening (ry) is NOT reliable — eyelids continuously occlude the
# top/bottom iris ring points, making ry appear large (≈ R_iris) regardless of
# actual pitch → fore_pitch ≈ 0° → blending crushes sphere pitch by (1-alpha).
FORE_YAW_BLEND_ALPHA   = 0.30   # horizontal: foreshortening weight vs sphere
FORE_PITCH_BLEND_ALPHA = 0.0    # vertical: sphere only (foreshortening unreliable)

# ── v10: vEAR-signed vertical signal (non-patented alternative) ──────
# Iris centre position relative to eyelid midpoint, normalised by iris
# radius.  Provides the vertical signal that is lost when
# FORE_PITCH_BLEND_ALPHA=0.  Structurally distinct from JP2021081788:
# denominator is an independent iris-size measurement, not the sum of the
# same eyelid distances used in the numerator.
#
# VEAR_SIGNED_ALPHA: blend weight (0 = sphere only, 1 = vEAR-signed only)
# VEAR_SIGNED_SCALE: converts iris-radius units → degrees; needs empirical
#                    tuning — start at 80, lower if over-shoots, raise if
#                    vertical range is still too narrow.
# VEAR_REST_OFFSET:  rest-position offset in iris-radius units; set to 0 and
#                    let kappa-phase absorb any systematic vertical bias.
VEAR_SIGNED_ALPHA  = 0.0    # 0 = disabled (vEAR range ≈ 0 due to eyelid tracking)
VEAR_SIGNED_SCALE  = 80.0   # deg / iris-radius unit (tune empirically)
VEAR_REST_OFFSET   = 0.0    # rest offset (iris radii; 0 = let kappa absorb)

# ── v10: Camera Calibration ───────────────────────────────────────────
# Path to the saved camera calibration file (NumPy .npz).
# Set to None to skip undistortion (identity fallback).
CAMERA_CALIB_PATH   = None   # e.g. "camera_calib.npz"

# ── Eyeball geometry (mm) ────────────────────────────────────────────
# Used by the 3D sphere-ray intersection model in iris_sphere_gaze.
R_EYE_MM = 12.0   # anatomical eyeball radius (mm); human average ≈ 11.5–12.5 mm

# ── v10: Per-eye iris quality weighting ──────────────────────────────
# When one eye is occluded the starburst iris detector returns a much
# smaller radius than expected (physical: R_IRIS_MM * fl / Z_mm).
# EYE_QUALITY_FLOOR: minimum weight given to any eye, even if iris_r
# collapses to near zero — prevents total reliance on a single eye
# while still strongly down-weighting the occluded one.
EYE_QUALITY_FLOOR  = 0.15   # minimum per-eye weight (occluded eye → 15%)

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
