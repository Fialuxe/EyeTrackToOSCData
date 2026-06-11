# =============================================================================
# file    : config.py
# role    : Central constants — edit here, takes effect everywhere.
#
# v15 changes vs v14:
#   - OCR_GAIN: Ocular Counter-Rolling VOR gain (F5)
#   - CORNEA_N, CORNEAL_REFRACTION_ENABLED: single-surface refraction (F3)
#   - ELLIPSE_UNPROJECT_ASPECT_MIN: fallback threshold for F1 conic unprojection
#   - APPEARANCE_ENABLED, APPEARANCE_CROP_SIZE: hybrid CNN (F6)
#   - Config dir changed to ~/.gaze_v15/
# =============================================================================
"""GazeTracker v15 — Configuration"""

import math

# ── Anatomical & Geometric ────────────────────────────────────────────
R_EYE_MM           = 12.0    # eyeball radius (mm)
R_IRIS_MM          = 6.0     # iris radius (mm)
IOD_MM             = 90.0    # outer-canthus IOD (landmarks 33/263), mm — overridden by calibration
FACE_HEIGHT_MM     = 175.0   # forehead (lm 10) to chin (lm 152), mm
NOSE_TIP_SELLION_MM = 25.0   # nose tip (lm 4) to sellion (lm 168), mm

# ── Kappa (optical → visual axis offset) ─────────────────────────────
KAPPA_YAW_DEG   = 3.0
KAPPA_PITCH_DEG = 1.0

# ── F5: Ocular Counter-Rolling ────────────────────────────────────────
# VOR gain: eye rolls opposite to head roll by this fraction.
# Otkhmezuri+ CVPR 2023 empirical value.
OCR_GAIN = 0.08

# ── F3: Corneal refraction correction ────────────────────────────────
# Aqueous humor refractive index (Dierkes 2019 / standard optics).
CORNEA_N                   = 1.3375
CORNEAL_REFRACTION_ENABLED = True

# ── F1: Iris ellipse 3D unprojection ─────────────────────────────────
# Aspect ratio threshold: if semi_b / semi_a > this, iris is near-circular
# and conic unprojection is numerically unstable → fall back to sphere-ray.
ELLIPSE_UNPROJECT_ASPECT_MIN = 0.90

# ── F6: Hybrid 3D appearance component ───────────────────────────────
APPEARANCE_ENABLED  = True    # master switch; F6 activates only if this is
                              # True AND ~/.gaze_v15/appearance.onnx exists
APPEARANCE_CROP_SIZE = 48     # normalized eye crop size (px)

# ── Outlier rejection ─────────────────────────────────────────────────
OUTLIER_MAD_K = 2.5

# ── Iris detection ────────────────────────────────────────────────────
STARBURST_RAYS                 = 64
STARBURST_BLUR_KERNEL          = 3
STARBURST_IGNORE_VERTICAL_RAYS = False   # keep vertical — critical for pitch
EYELID_DROOP_THRESHOLD         = 0.30
EYELID_DROOP_MAX_BLOCK         = 1.0

# Eyelid occlusion bias correction.
EYELID_OCCL_RATIO_MIN  = 0.15
EYELID_CORRECTION_GAIN = 0.6

# RANSAC circle fit
RANSAC_ITERATIONS   = 60
RANSAC_INLIER_RATIO = 0.15

# Iris deviation guard
IRIS_DEV_WARN_RATIO = 2.2
IRIS_DEV_MAX_RATIO  = 7.0

# ── Blink detection ───────────────────────────────────────────────────
EAR_BLINK_REFERENCE = 0.15
EAR_OPEN_REFERENCE  = 0.28
BLINK_HOLD_MS       = 150
# v16: after the eye reopens, keep holding the last gaze briefly while the
# iris detection re-stabilises (eyelid still partially covers the iris).
BLINK_REOPEN_SUPPRESS_MS = 120

# ── F8: Saccade gating (v16) ──────────────────────────────────────────
# Two-state machine on screen-space gaze velocity (screen fractions / sec).
# Fixation: heavy smoothing (OEF_SCREEN_MINCUTOFF). Saccade: responsive cutoff.
# Hysteresis (ON > OFF) prevents chatter at the boundary.
SACCADE_VEL_ON_FRAC   = 0.45   # enter saccade above this velocity
SACCADE_VEL_OFF_FRAC  = 0.18   # return to fixation below this velocity
SACCADE_MINCUTOFF_HZ  = 4.5    # mincutoff while in saccade state

# ── One Euro Filter — sphere model angles ────────────────────────────
OEF_MINCUTOFF_HZ = 1.2
OEF_BETA         = 0.07
OEF_DCUTOFF_HZ   = 1.0

# ── One Euro Filter — screen coordinates ──────────────────────────────
OEF_SCREEN_MINCUTOFF = 1.5
OEF_SCREEN_BETA      = 0.02
OEF_SCREEN_DCUTOFF   = 1.0

# ── OSC output ────────────────────────────────────────────────────────
OSC_IP   = "127.0.0.1"
OSC_PORT = 9000

# ── Physical screen model ─────────────────────────────────────────────
SCREEN_DIAGONAL_INCH = 24.0
SCREEN_ASPECT_W      = 16
SCREEN_ASPECT_H      = 9
CAMERA_BEZEL_MM      = 15.0
CAMERA_DEPTH_MM      = 8.0

# ── Calibration ───────────────────────────────────────────────────────
CALIB_CAPTURE_SECS  = 1.5
CALIB_MOVE_SECS     = 0.7
CALIB_FLASH_SECS    = 0.3
CALIB_MARGIN        = 0.05
CALIB_MIN_FRAMES    = 12

# ── Ellipse fit ───────────────────────────────────────────────────────
ELLIPSE_ASPECT_THRESHOLD = 0.85  # aspect < this → use ellipse centre for detection

# ── Drift warning ─────────────────────────────────────────────────────
DRIFT_WARN_VARIANCE = 0.0005
