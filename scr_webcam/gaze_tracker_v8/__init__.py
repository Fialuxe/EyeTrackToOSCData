"""
gaze_tracker_v7 — Webcam-based gaze tracking package
=====================================================
Refactored from webcam_gaze_tracking_ver6.py into a modular pipeline.

Pipeline stages:
  1. capture  (main.py)      — async camera frame acquisition
  2. estimate (estimate.py)  — frame → 14-D feature vector
  3. calibrate(calibrate.py) — feature vector → screen coordinates
  4. smooth   (smooth.py)    — output stabilisation + reliability score
  5. render   (render.py)    — debug / calibration UI drawing

14-D feature vector layout:
  [0,1]   sphere_yaw_l,  sphere_pitch_l  — left-eye sphere-model angles (deg)
  [2,3]   sphere_yaw_r,  sphere_pitch_r  — right-eye sphere-model angles
  [4,5]   vergence, vEAR_v               — binocular vergence / vertical vEAR
  [6,7]   head_yaw_deg, head_pitch_deg   — head orientation (deg)
  [8]     head_roll_deg                  — head roll
  [9]     head_size                      — inter-eye distance (depth proxy)
  [10]    head_x                         — face horizontal position
  [11]    iris_r_l                       — left iris radius
  [12,13] iris_cx_l, iris_cy_l           — left iris centre (head-local coords)
"""
