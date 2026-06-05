# Phase 0 Spike Findings — GazeTracker v12

## What was tested

Two synthetic validation experiments:

### 1. SCKG Joint Optimization (spike_sckg.py → spike_sckg_5param.py)

Scene: 1920×1080 screen at ~630mm, eye at [0, -50, 620]mm, 0.3° angular noise, 9-point cal grid.

**Structural findings:**
- `kappa_pitch` is in the Jacobian null space (sv = 0.0000) — unobservable from a single eye position. Joint kappa+geometry estimation fails.
- `H_mm` and `dz_mm` form a scale degeneracy (sv = 0.0000 in the 6-param system). "Big screen far away" is angularly identical to "small screen close."
- After fixing both (5-param system), H_mm, cx_frac, cy_frac recover well; tilt_back and rotate have ~0.6°/0.5° noise from 0.3° input noise.

**Evaluation metric (corrected):** systematic gaze error on 25 noiseless test targets, NOT calibration residual (noise floor ≈ 11px at 0.3° angular noise, far above any "1px" criterion).

**Results (5-param, σ=8° soft priors on tilt/rotate, 9-point cal grid):**
- Mean systematic error: 4.65px, std: 1.54px, max: 7.47px
- 13/20 noise seeds < 5px threshold

**Production mitigations not in spike:**
- Binocular (two ray origins per fixation, ~64mm baseline) improves tilt/rotate conditioning
- Drift monitor catches bad calibrations and triggers re-cal

### 2. Kappa EKF (spike_kappa_ekf.py)

Linear Kalman filter (H = I), Q = diag(0.01, 0.01), R = diag(0.25, 0.25).
- Pre-drift RMS (fixations 30–34): 0.1524° → **PASS** (threshold 0.3°)
- Post-drift RMS (fixations 50+): 0.1389° → **PASS** (threshold 0.3°)

## Architecture decisions locked

| Parameter | Approach | Rationale |
|-----------|----------|-----------|
| `dz_mm` | Fixed hardware constant in config | Scale degeneracy with H_mm — unestimable |
| `H_mm` | Estimated OR derived from `SCREEN_DIAGONAL_INCHES` user input | Primary scale parameter |
| `kappa_yaw`, `kappa_pitch` | Fixed at prior, EKF-refined online | Jacobian null-space at boot time |
| `tilt_back`, `rotate` | Estimated with σ=8° soft prior | Real screens tilt 3–5°; stronger prior biases |
| `cx_frac`, `cy_frac` | Estimated with bounds [0,1] / [-0.15,1.15] | Always observable, well-conditioned |

## Constants derived from Phase 0

These appear in `config.py`:
- `SCKG_PRIOR_TILT_STD_DEG = 8.0`
- `SCKG_PRIOR_ROTATE_STD_DEG = 8.0`
- `SCKG_DZ_MM = 8.0` (default for external webcam; adjust per hardware)
- `KAPPA_Q_DEG2 = 0.01`
- `KAPPA_R_DEG2 = 0.25`
