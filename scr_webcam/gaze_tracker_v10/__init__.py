"""
gaze_tracker_v10 — Webcam-based gaze tracking package
======================================================
v10 changes from v9:
  1. camera_calib.py — OpenCV checkerboard camera calibration with
     save/load and undistortPoints wrapper; undistortion applied to
     iris ring landmarks before foreshortening computation.
  2. estimate.py — iris ellipse foreshortening replaces vEAR
     (avoids JP2021081788 patent risk); per-eye yaw/pitch magnitudes
     derived from iris ring semi-axes, signs from sphere model,
     blended with configurable FORE_BLEND_ALPHA.
  3. calibrate.py — Tobii-like burst animation added to cursor
     calibration: shrinking outer ring during capture phase,
     multi-ring ripple expansion on point success.

Pipeline stages:
  1. capture    (main.py)          — async camera frame acquisition
  2. estimate   (estimate.py)      — frame → GazeRays (metric eye rays)
  3. undistort  (camera_calib.py)  — optional lens-distortion removal
  4. calibrate  (calibrate.py)     — binocular fixation capture → ScreenPlane
  5. smooth     (smooth.py)        — output stabilisation + reliability score
  6. render     (render.py)        — debug / calibration UI drawing
"""
