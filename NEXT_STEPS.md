# v16 Development — Status & Next Steps

**Last updated:** 2026-06-11
**Branch:** `master`

---

## ⚠️ Measurement baseline changed (read first)

All v14/v15 numbers in old docs (16.63°, 20.36°, …) were measured on a
different machine (`C:/Users/mtaku`). On THIS machine MediaPipe detects ~1.8×
more faces (123k vs 69k successes on MPIIGaze), so **cross-machine numbers are
not comparable**. The baseline used below: **v15-as-committed = 14.78°**
zero-shot on the full MPIIGaze original set, this PC.

Dataset: `C:/Users/takum/datasets/MPIIGaze` (downloaded 2026-06-11, public,
non-commercial research use only).

---

## v16 results (2026-06-11, this PC, full MPIIGaze)

### Ablation (zero-shot, leave-one-feature-out, fixed-F1 code)

| Config | Mean error | Marginal contribution |
|---|---|---|
| full (F1+F3+F5) | 14.74° | — |
| no_f1 | 14.74° | **F1: 0.00°** |
| no_f3 | 17.48° | **F3: −2.74°** |
| no_f5 | 14.76° | **F5: 0.02°** |

### Per-subject calibrated (`eval_gaze.py --calib_n`, the operating mode)

| Config | offset model (K=10) | affine model (K=10) | affine (K=30) |
|---|---|---|---|
| full  | 11.47° | **11.05°** | **10.31°** |
| no_f3 | 11.92° | 11.09° | — |

(weighted over samples; unweighted-over-subject means ~0.3-0.7° lower)

### What this means

1. **F1 and F5 contribute nothing measurable** at webcam resolution.
2. **F3 is NOT corneal refraction physics — it is a global gain hack.**
   The physically correct direction (rotating gaze AWAY from the optical
   axis, α·n per Dierkes 2019) makes things much WORSE (12k-subset test:
   current 19.07° / inverted 29.59° / off 23.40° zero-shot). The pipeline
   systematically OVERESTIMATES gaze angles; F3's α/n shrink (≈×0.75)
   happens to cancel that. Under per-subject gain calibration F3 becomes
   irrelevant (11.05° vs 11.09°).
3. **The gain bias is why live calibration railed kappa to ±12°** (both
   the user's saved v15 calibration AND a fresh 2026-06-11 attempt): a
   constant kappa offset cannot absorb a gain error, and the v15
   gaze_local-storage fix had (correctly) removed r_eye's accidental role
   as a gain knob, leaving NO gain DOF in the fit.
   → **v16 adds explicit per-eye angular gains (g_yaw, g_pitch) to the
   joint calibration** (6-var L-BFGS-B, bounds 0.5–1.6, kappa.json v4).

---

## Bugs found & fixed in v16 (2026-06-11)

1. **F1 was numerically dead**: the viewing cone was built in PIXEL
   coordinates, so for ~10 px irises the eigenvalues collapsed
   (6469 vs −2e−12, below machine noise) and the recovered normal was
   garbage → rejected → sphere fallback nearly always. Also the normal
   extraction used raw eigenvectors; the correct Safaee-Rad solution is
   n = ±g·e1 ± h·e3. Fixed (normalized coords + proper formula,
   roundtrip error 0.00° in tests). MPII zero-shot unchanged (14.78→14.82,
   ellipse quality is the limiter) but F1 is now mathematically sound.
2. **Live tracking crashed within seconds**: `gaze.py` `_compute_gaze_ray`
   returned 2 values on the iris-radius sanity path, 3 elsewhere
   (`ValueError: not enough values to unpack`). The MPII eval never hit
   this path, so it shipped unnoticed.
3. **F6 could never activate**: `APPEARANCE_ENABLED=False` default and
   nothing set it True on model load. Now it's a master switch
   (default True) and the model activates iff the ONNX file exists.
4. **F6, when force-deployed, silently REPLACES the geometric pipeline**
   (yaw_corr = yaw + (model − yaw) = model). Trained on MPIIGaze normalized
   crops it is out-of-domain for live webcam input and corrupted both live
   pointing and a calibration session (LOO on that session: 23° mean even
   after affine fitting). → model parked at `~/.gaze_v15/appearance.onnx.disabled`,
   do NOT deploy for live use until LOSO-validated.
5. **kappa.json bound-stuck calibration** (kappa_pitch −12.0 both eyes,
   r_eye 14.0, iod 75.0 — every variable railed) was saved by v15 — root
   cause = missing gain DOF (see above). v16 rejects bound-railed fits with
   a warning and falls back to defaults. Old file backed up at
   `~/.gaze_v15/kappa_v15_boundbug.json.bak`.

---

## What's new in v16 (`scr_webcam/gaze_tracker_v15/`)

| Feature | Where |
|---|---|
| Angular gain calibration (g_yaw, g_pitch per eye), kappa.json v4 | calibrate.py, gaze.py, main.py |
| Kappa/gain bound-railing guard (reject + warn) | calibrate.py `_estimate_params_joint` |
| OCR-consistent calibration residual (uses roll_deg like the tracker) | calibrate.py |
| Blink hold + post-reopen suppression + OEF derivative reset | main.py, filter.py |
| F8 saccade gating (`SaccadeGatedFilter2D`, hysteresis) | filter.py, main.py, config.py |
| OSC confidence (real eye-quality, 0.0 during blink/hold) | main.py |
| Calibration JSONL session log → `eval_gaze.py --mode loo` | calibrate.py `_write_calib_log` |
| Per-subject calibrated MPII eval (`--calib_n/--calib_model/--calib_from`) + prediction dumps `mpii_pred_*.csv` | eval_gaze.py |
| MPIIGaze `.mat` loader + GPU training + `--max_samples` | train_appearance.py |
| Unit tests (38): F1 roundtrip/sign, F3 Snell, F5 OCR, screen/depth, joint-fit gain & bound regression, F8 state machine, blink reset, JSONL schema | tests/ |

Run tests: `python -m pytest tests/ -q`

---

## What to do next

### 1. Live validation with gain calibration (needs a human)
```
python -m scr_webcam.gaze_tracker_v15 --calibrate --preview
```
Expect: `[Calib] Eye L: ... gain=(0.7x, 0.8x)`-ish values, NO bound warnings.
Then check pointing accuracy visually, and run LOO on the new session log:
`python eval_gaze.py --mode loo` (uses latest `logs/calib_*.jsonl`).

### 2. Decide F3's fate
Keep enabled for zero-shot benchmark comparability, but it is a gain proxy,
not refraction. For papers: do not cite it as Dierkes-style correction; with
gain calibration in place it can likely be removed entirely (re-run ablation
after gain-calibrated live numbers exist).

### 3. Accuracy frontier (calibrated ~10–11° is detection-noise dominated)
- F7 temporal bundle adjustment (eye-center estimation over a sliding window)
- Better iris ellipse quality (the reason F1 contributes 0)
- F6 properly: leave-one-subject-out training → citable hybrid number;
  domain adaptation before any live deployment

### 4. Housekeeping
- CSVs in repo root: `mpii_eval_*` (errors), `mpii_pred_*` (per-sample
  predictions; enables `--calib_from` without re-running the pipeline),
  `*_oldF1_thisPC.csv` = pre-F1-fix baseline.
- `models/appearance_v15.{pth,onnx}` = trained F6 (MPIIGaze-contaminated,
  wiring-check only).
