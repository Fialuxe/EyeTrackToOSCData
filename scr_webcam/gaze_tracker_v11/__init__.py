"""
gaze_tracker_v11 — Webcam-based gaze tracking package
======================================================
v11 changes from v10:
  1. screen.py — fit_from_gaze_rays replaces Z=0 homography + TPS GazeMapper.
     Screen plane solved directly from calibration ray-pixel correspondences
     via least squares; mapping is pose-invariant (no Z=0 assumption).
  2. estimate.py — per-eye independent gaze rays (gaze_dir_l, gaze_dir_r)
     enable proper binocular triangulation in binocular_intersect and
     provide divergent rays for fit_from_gaze_rays.
  3. calibrate.py — stores mean gaze ray per frame in CornerSample.rays;
     calls fit_from_gaze_rays after all targets collected.
  4. kappa_calib.py — ScreenCorrector removed; run_kappa_phase returns
     (kappa_yaw_deg, kappa_pitch_deg) only (no screen-space affine correction).
  5. main.py — GazeMapper fully removed; tracking loop uses
     screen.ray_to_screen_clamped directly.

Pipeline stages:
  1. capture    (main.py)          — async camera frame acquisition
  2. estimate   (estimate.py)      — frame → GazeRays (per-eye metric rays)
  3. undistort  (camera_calib.py)  — optional lens-distortion removal
  4. calibrate  (calibrate.py)     — ray-pixel pairs → ScreenPlane (lstsq)
  5. smooth     (smooth.py)        — output stabilisation + reliability score
  6. render     (render.py)        — debug / calibration UI drawing
"""
