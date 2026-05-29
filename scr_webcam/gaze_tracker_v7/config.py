"""
Gaze Tracker v7 - Configuration and Tunable Parameters

This file contains all the "magic numbers", anatomical constants, and
filter parameters used across the gaze tracking pipeline.
By consolidating them here, researchers can easily tune the system
for different environments or user anatomies without modifying the core logic.
"""

import math

# ──────────────────────────────────────────────────────────────────────
# Anatomical & Geometric Constants
# ──────────────────────────────────────────────────────────────────────
# The ratio of the eyeball's physical radius to the visible iris radius.
# Human average: Eyeball radius ≈ 11.7mm, Iris radius ≈ 5.9mm (11.7 / 5.9 ≈ 1.98)
R_EYE_TO_IRIS_RATIO = 1.98

# How far back the eyeball centre sits relative to the eye socket width (corner-to-corner).
# This depth offset pushes the sphere centre behind the face plane.
C_EYE_DEPTH_RATIO = 0.65

# The base ratio for vEAR (Vertical Eye Aspect Ratio) when looking straight ahead.
# Typically, the iris sits slightly above the vertical centre of the palpebral fissure.
VEAR_BASE_RATIO = 0.45


# ──────────────────────────────────────────────────────────────────────
# Signal Processing & Smoothing
# ──────────────────────────────────────────────────────────────────────
# Maximum allowed jump ratio between frames (relative to screen diagonal).
# E.g., 0.15 means a jump > 15% of the screen diagonal in a single frame is ignored as noise (e.g. blink).
MAX_JUMP_DIAG_RATIO = 0.15

# Default 1Euro / EMA smoothing parameters (can be overridden by CLI args)
DEFAULT_EMA_ALPHA_SLOW = 0.2
DEFAULT_EMA_ALPHA_FAST = 0.9
DEFAULT_EMA_VEL_THRESHOLD_PX = 40.0


# ──────────────────────────────────────────────────────────────────────
# Calibration & Machine Learning
# ──────────────────────────────────────────────────────────────────────
# Median Absolute Deviation (MAD) multiplier for rejecting outliers during calibration.
# 2.5 represents roughly 2.5 standard deviations.
OUTLIER_MAD_K = 2.5

# Alpha parameters to test during cross-validated Ridge regression (RidgeCV)
CALIB_RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]


# ──────────────────────────────────────────────────────────────────────
# Iris Detection (Morphology & Starburst)
# ──────────────────────────────────────────────────────────────────────
# Maximum area of the iris connected component relative to the bounding box ROI.
# Increased to 0.50 to handle close-up camera angles where the iris appears very large.
IRIS_MAX_AREA_RATIO_ROI = 0.50

# ──────────────────────────────────────────────────────────────────────
# MediaPipe Blending Guard (Deviation limit)
# ──────────────────────────────────────────────────────────────────────
# If Starburst deviation from MediaPipe exceeds DEV_WARN * iris_radius, it starts blending back.
# If it exceeds DEV_MAX * iris_radius, it completely falls back to MediaPipe.
IRIS_DEV_WARN_RATIO = 2.2
IRIS_DEV_MAX_RATIO = 3.5

# Starburst specific parameters
STARBURST_RAYS = 36
STARBURST_BLUR_KERNEL = 3
# If True, Starburst will ignore vertical rays (±30 deg from vertical) to avoid eyelashes.
STARBURST_IGNORE_VERTICAL_RAYS = True


# ──────────────────────────────────────────────────────────────────────
# Eyelid Droop Detection (Downward Gaze Correction)
# ──────────────────────────────────────────────────────────────────────
# When the iris centre is in the top DROOP_THRESHOLD fraction of the eye opening
# (i.e., the iris has risen toward the upper eyelid, or the eyelid has drooped),
# Starburst rays toward the upper eyelid are progressively masked.
# This prevents upper-eyelid shadow from dragging the iris centre upward.
# NOTE: This is used purely as an image-processing trigger. The gaze angle itself
# is still computed entirely by the 3D Sphere Model — NOT from any eyelid distance ratio.
EYELID_DROOP_THRESHOLD = 0.30   # asymmetry_ratio < this triggers masking
EYELID_DROOP_MAX_BLOCK = 1.0    # max fraction of the 90° arc blocked (1.0 = full 90°)


# ──────────────────────────────────────────────────────────────────────
# Blink Hold
# ──────────────────────────────────────────────────────────────────────
# After a blink is detected, freeze the gaze position for this many milliseconds.
# This prevents the brief downward iris motion during a blink from being
# misinterpreted as intentional downward gaze.
BLINK_HOLD_MS = 150


# ──────────────────────────────────────────────────────────────────────
# ATWGF: Adaptive Trust-Weighted Gaze Fusion Parameters
# ──────────────────────────────────────────────────────────────────────
# EAR (Eye Aspect Ratio) reference values for computing eye_trust_v.
# EAR is the ratio of vertical eye opening to horizontal width.
# These values are computed over the normalised landmark coordinates.
EAR_BLINK_REFERENCE = 0.15   # EAR ≤ this → trust = 0 (eyes closed / blinking)
EAR_OPEN_REFERENCE  = 0.28   # EAR ≥ this → trust = 1 (eyes fully open)

# Horizontal trust has a floor (eyelid droop does not affect horizontal gaze,
# so horizontal remains more reliable than vertical when eyes are half-open).
EYE_TRUST_H_FLOOR = 0.30
