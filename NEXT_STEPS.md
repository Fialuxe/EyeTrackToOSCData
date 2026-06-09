# v15 Development — Next Steps

**Last updated:** 2026-06-10  
**Branch:** `features/water_lfia`

---

## Current Status

v15 geometric pipeline is complete and evaluated. All sign bugs fixed.

### Eval results (MPIIGaze, zero-shot, no calibration)

| Config | Mean error |
|---|---|
| v14 baseline | 20.36° |
| v15 geometric (F1+F3+F5) | **16.63°** (−18%) |

Every subject improved. No regressions.

### What's implemented in `scr_webcam/gaze_tracker_v15/`

| Feature | File | Status |
|---|---|---|
| F1: Iris ellipse 3D unprojection (Świrski 2013) | geometry.py | ✅ Done |
| F3: Corneal refraction correction (Dierkes 2019) | geometry.py | ✅ Done |
| F4: IOD simultaneous estimation in calibration | calibrate.py | ✅ Done |
| F5: Ocular counter-rolling aware kappa | geometry.py | ✅ Done |
| F6: Hybrid CNN residual (appearance.py) | appearance.py | ✅ Implemented, needs training |
| eval_gaze.py v15 mode + ablation flags | eval_gaze.py | ✅ Done |
| train_appearance.py (MPIIFaceGaze loader) | train_appearance.py | ✅ Done |

---

## What to do next

### 1. Per-feature ablation (priority: medium)
Identify how much F1, F3, F5 each contribute individually.
Run these three in parallel (~20 min each):

```bash
python eval_gaze.py --mode mpii --version v15 --no_f3 --no_f5 \
  --dataset C:/Users/mtaku/datasets/MPIIGaze/MPIIGaze --width 1280 --height 720 --no_plot

python eval_gaze.py --mode mpii --version v15 --no_f1 --no_f5 \
  --dataset C:/Users/mtaku/datasets/MPIIGaze/MPIIGaze --width 1280 --height 720 --no_plot

python eval_gaze.py --mode mpii --version v15 --no_f1 --no_f3 \
  --dataset C:/Users/mtaku/datasets/MPIIGaze/MPIIGaze --width 1280 --height 720 --no_plot
```

Results go to `mpii_eval_v15_*_original.csv`.

### 2. Calibrated LOO eval (priority: high — this is the UIST number)
The zero-shot 16.63° will be much lower with calibration.
The LOO eval uses per-subject calibration from within the dataset.
Check `eval_gaze.py --mode loo --version v15` — may need to wire up v15 in the LOO path.

### 3. CNN training — F6 (priority: low, optional)
You have MPIIGaze `Data/Normalized/p00/day01.mat` etc. but `train_appearance.py`
currently expects MPIIFaceGaze (`.label` + `.jpg` crops format).
Two options:
  a. Download MPIIFaceGaze separately (~1.6 GB, ETH registration required)
  b. Add a `.mat` loader to `train_appearance.py` for the data you already have

Once trained, copy `models/appearance_v15.onnx` to `~/.gaze_v15/appearance.onnx`
and F6 activates automatically at runtime.

### 4. Unit tests (priority: low)
`tests/test_geometry_v15.py` — covers ellipse unprojection, corneal refraction, OCR round-trip.
Not written yet.

### 5. Live demo validation
`python -m scr_webcam.gaze_tracker_v15 --calibrate`
Run the v15 tracker live and check gaze drift visually after calibration.

---

## Key bugs that were fixed this session (do not re-introduce)

1. **F1 sign**: `iris_gaze_from_ellipse` was returning `-best_n` instead of `best_n`.
   The iris normal toward camera IS the gaze direction (v14 sign convention: gaze has negative z).
   Fixed in `scr_webcam/gaze_tracker_v15/geometry.py` line ~204.

2. **F3 sign**: `apply_corneal_refraction` used `cos(-delta), sin(-delta)`,
   rotating gaze AWAY from optical axis. Fixed to `cos(delta), sin(delta)`.
   Fixed in `scr_webcam/gaze_tracker_v15/geometry.py` line ~104.

3. **F6 training**: `train_appearance.py` was using `geos = [yaw/90, pitch/90]` (same as target),
   making the optimal model a passthrough. Fixed to `geos = [0, 0]`.
   `appearance.py` `predict()` now computes delta as `model_output_degrees - geometric_estimate`.

---

## Eval CSV files in repo root

- `mpii_eval_v14_original.csv` — v14 baseline (20.36°)
- `mpii_eval_v15_full_original.csv` — v15 fixed geometric (16.63°)
- `mpii_eval_v15_no_f1_no_f3_no_f5_original.csv` — v15 port check (20.27° ≈ v14)
