"""
gaze_tracker_v9 — Webcam-based gaze tracking package
=====================================================
v9 changes from v8:
  Q1: ScreenPlane.fit() uses proximity-based corner selection (any N targets).
  Q3: Calibration uses binocular_intersect for true 3-D fixation points;
      ScreenPlane homography is fitted in plane-UV space so tracking uses
      proper 3-D screen-plane intersection instead of Z=0 projection.

Pipeline stages:
  1. capture  (main.py)      — async camera frame acquisition
  2. estimate (estimate.py)  — frame → GazeRays (metric eye rays)
  3. calibrate(calibrate.py) — binocular fixation capture → ScreenPlane
  4. smooth   (smooth.py)    — output stabilisation + reliability score
  5. render   (render.py)    — debug / calibration UI drawing
"""
