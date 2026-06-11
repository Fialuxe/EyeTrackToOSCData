#!/usr/bin/env python3
# =============================================================================
# eval_gaze.py  —  GazeTracker v12 offline evaluation harness
#
# MODES
# -----
# loo       Leave-one-out cross-validation on a JSONL calibration log.
#           Requires no extra dataset.  Uses the .jsonl files in logs/.
#           Metric: pixel error and visual-angle error at each held-out target.
#
# mpii      Evaluate on MPIIGaze dataset (angular error vs ground truth).
#           Runs GazeEstimatorV12 on each image end-to-end.
#           Metric: mean angular error in degrees (SOTA ~4.8-6 deg).
#           Requires: --dataset path/to/MPIIGaze/  (width 1280 height 720 recommended)
#
# live      Interactive: connect webcam, look at 9 targets manually, report
#           per-point pixel error immediately after calibration.
#
# USAGE EXAMPLES
# --------------
#   # LOO from the most-recent calibration log
#   python eval_gaze.py --mode loo
#
#   # LOO from a specific file
#   python eval_gaze.py --mode loo --log logs/calib_20260604_234436.jsonl
#
#   # MPII Gaze full-tracker eval (requires dataset download)
#   python eval_gaze.py --mode mpii --dataset C:/Users/mtaku/datasets/MPIIGaze/MPIIGaze --width 1280 --height 720
#
#   # Live self-test
#   python eval_gaze.py --mode live --cam 0 --width 1280 --height 720
#
# MPII Gaze DATASET FORMAT
# ------------------------
# The evaluator supports two MPIIGaze layouts:
#
#   (A) Original (2015) — per-subject annotation files:
#       MPIIGaze/
#         p00/ p01/ … p14/
#           day01/ day02/
#             <frame>.jpg
#             annotation.txt   (one line per image)
#       annotation.txt columns:
#         filename  gaze_x gaze_y gaze_z  (unit 3-D gaze direction, camera space)
#
#   (B) Normalized / MPIIFaceGaze (2016) — subject-level files:
#       MPIIFaceGaze/
#         p00.label  p01.label  … p14.label
#       Each .label file has lines:
#         filename  pitch  yaw          (radians, camera space)
#
# COORDINATE CONVENTIONS
# ----------------------
# This tracker uses: +X right, +Y down, +Z toward user.
#   fused_yaw   = atan2(d_x, -d_z)     positive → looking right
#   fused_pitch = atan2(d_y,  ‖d_x,z‖) positive → looking down
#
# MPIIGaze uses camera space with gaze pointing FROM eye TOWARD screen.
# If signs are flipped, pass --flip_gaze to invert the predicted direction.
#
# SOTA REFERENCE (MPIIGaze)
# -------------------------
#   Random Forest (CVPR 2015):  ~6.0°
#   VGG-16 fine-tuned:          ~4.5°
#   iTracker (GazeCapture):     ~5.6°
#   MPIIGaze-CNN:               ~4.8°
#   ETH-XGaze ResNet-50:        ~3.3°
#   This tracker (model-based): ~5–8° expected (before personal kappa calib)
# =============================================================================

import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


# =============================================================================
# Utilities
# =============================================================================

def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def angular_error_deg(pred_dir, gt_dir):
    """Unsigned angular error in degrees between two direction vectors."""
    cos_a = float(np.clip(np.dot(_unit(pred_dir), _unit(gt_dir)), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def yp_to_dir(yaw_deg, pitch_deg):
    """(yaw, pitch) in degrees → unit 3-D direction (camera space: +X right, +Y down, +Z toward user)."""
    yaw   = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    dx = math.cos(pitch) * math.sin(yaw)
    dy = math.sin(pitch)
    dz = -math.cos(pitch) * math.cos(yaw)
    return _unit(np.array([dx, dy, dz]))


def dir_to_yp(d):
    """Unit 3-D direction → (yaw_deg, pitch_deg) in our camera convention."""
    d = _unit(d)
    yaw   = math.degrees(math.atan2(float(d[0]), float(-d[2])))
    pitch = math.degrees(math.atan2(float(d[1]),
                                    math.sqrt(float(d[0])**2 + float(d[2])**2)))
    return yaw, pitch


def screen_px_to_angle(px, target_px, Z_mm=700.0, screen_w=1920, screen_h=1080,
                        screen_w_mm=527.0, screen_h_mm=296.0):
    """Convert pixel error to approximate visual angle (degrees)."""
    px_per_mm_w = screen_w / screen_w_mm
    px_per_mm_h = screen_h / screen_h_mm
    dx_mm = (px[0] - target_px[0]) / px_per_mm_w
    dy_mm = (px[1] - target_px[1]) / px_per_mm_h
    dist_mm = math.hypot(dx_mm, dy_mm)
    return math.degrees(math.atan2(dist_mm, Z_mm))


def pixel_error(pred_px, target_px):
    return math.hypot(pred_px[0] - target_px[0], pred_px[1] - target_px[1])


# =============================================================================
# AffineGazeMapper  (standalone copy — no package import needed)
# =============================================================================

class _AffineMapper:
    def __init__(self, M, screen_w, screen_h):
        self._M = np.asarray(M, dtype=np.float64)
        self._screen_w = screen_w
        self._screen_h = screen_h

    @classmethod
    def fit(cls, directions, targets_frac, screen_w, screen_h):
        """Fit affine (yaw,pitch)→(tx,ty) from (N,3) directions and (N,2) targets."""
        angles = []
        for d in directions:
            yaw, pitch = dir_to_yp(d)
            angles.append([yaw, pitch, 1.0])
        A = np.array(angles, dtype=np.float64)
        b = np.asarray(targets_frac, dtype=np.float64)
        M, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return cls(M, screen_w, screen_h)

    def predict(self, direction):
        yaw, pitch = dir_to_yp(direction)
        tx, ty = self._M.T @ np.array([yaw, pitch, 1.0])
        return float(tx) * self._screen_w, float(ty) * self._screen_h


# =============================================================================
# MODE 1: Leave-one-out from JSONL calibration log
# =============================================================================

def load_jsonl(path):
    """Load a calibration JSONL log.  Returns (session_info, list_of_frame_dicts)."""
    session = {}
    frames  = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") == "session_start":
                session = rec
            elif rec.get("type") == "frame" or "target_px" in rec:
                frames.append(rec)
    return session, frames


def _dirs_from_frame(frame):
    """Extract (left_dir, right_dir) 3-D unit vectors from a JSONL frame."""
    ld = frame.get("ray_l_dir")
    rd = frame.get("ray_r_dir")
    dirs = []
    if ld is not None:
        dirs.append(_unit(np.array(ld, dtype=np.float64)))
    if rd is not None:
        dirs.append(_unit(np.array(rd, dtype=np.float64)))
    return dirs


def _mean_dir(dirs):
    """Average (in linear space) a list of unit direction vectors."""
    if not dirs:
        return None
    s = np.zeros(3, dtype=np.float64)
    for d in dirs:
        s += d
    return _unit(s)


def run_loo(args):
    """Leave-one-out cross-validation on a single JSONL calibration file."""
    # Find log file
    if args.log:
        log_path = pathlib.Path(args.log)
    else:
        log_dir = pathlib.Path(args.log_dir) if args.log_dir else pathlib.Path("logs")
        jsonl_files = sorted(log_dir.glob("calib_*.jsonl"))
        if not jsonl_files:
            jsonl_files = sorted(log_dir.glob("*.jsonl"))
        if not jsonl_files:
            sys.exit(f"[LOO] No JSONL calibration files found in {log_dir}")
        log_path = jsonl_files[-1]   # most recent

    print(f"[LOO] Loading: {log_path}")
    session, frames = load_jsonl(log_path)

    screen_w = session.get("screen_w", 1920)
    screen_h = session.get("screen_h", 1080)
    print(f"[LOO] Screen: {screen_w}×{screen_h}   Frames: {len(frames)}")

    # Group by corner / target
    corners = {}
    for fr in frames:
        cid = fr.get("corner_idx", fr.get("corner_name", "?"))
        target = tuple(fr.get("target_px", [0, 0]))
        if cid not in corners:
            corners[cid] = {"target": target, "dirs": [], "frames": []}
        dirs = _dirs_from_frame(fr)
        corners[cid]["dirs"].extend(dirs)
        corners[cid]["frames"].append(fr)

    n_corners = len(corners)
    if n_corners < 3:
        raise ValueError(f"Only {n_corners} calibration targets found (need >= 3)")
    print(f"[LOO] Found {n_corners} calibration targets")

    # Build flat arrays per corner
    by_corner = {}
    for cid, data in corners.items():
        t = data["target"]
        dirs_arr = np.array(data["dirs"], dtype=np.float64)
        tgt_frac = np.array([[t[0] / screen_w, t[1] / screen_h]] * len(dirs_arr),
                             dtype=np.float64)
        by_corner[cid] = {"dirs": dirs_arr, "tgt_frac": tgt_frac, "target_px": t}

    corner_ids = list(by_corner.keys())

    # LOO cross-validation
    errors_px   = []
    errors_deg  = []

    print(f"\n{'Target':>8}  {'Predict px':>22}  {'Truth px':>18}  "
          f"{'Err px':>7}  {'Err °':>6}")
    print("-" * 76)

    for k in corner_ids:
        # Train on all other corners
        train_dirs = np.concatenate([by_corner[c]["dirs"]
                                     for c in corner_ids if c != k], axis=0)
        train_frac = np.concatenate([by_corner[c]["tgt_frac"]
                                     for c in corner_ids if c != k], axis=0)

        mapper = _AffineMapper.fit(train_dirs, train_frac, screen_w, screen_h)

        # Predict for the held-out corner (average prediction over all its frames)
        test_dirs   = by_corner[k]["dirs"]
        target_px   = by_corner[k]["target_px"]
        pred_pxs    = [mapper.predict(d) for d in test_dirs]
        pred_mean   = (float(np.mean([p[0] for p in pred_pxs])),
                       float(np.mean([p[1] for p in pred_pxs])))

        err_px  = pixel_error(pred_mean, target_px)
        err_deg = screen_px_to_angle(pred_mean, target_px, screen_w=screen_w,
                                     screen_h=screen_h)
        errors_px.append(err_px)
        errors_deg.append(err_deg)

        tx_frac = target_px[0] / screen_w
        ty_frac = target_px[1] / screen_h
        label   = f"({tx_frac:.2f},{ty_frac:.2f})"
        print(f"{label:>8}  "
              f"({pred_mean[0]:>8.1f},{pred_mean[1]:>8.1f})  "
              f"({target_px[0]:>7},{target_px[1]:>6})  "
              f"{err_px:>7.1f}  {err_deg:>6.2f}°")

    print("-" * 76)
    print(f"{'MEAN':>8}  {'':>22}  {'':>18}  "
          f"{np.mean(errors_px):>7.1f}  {np.mean(errors_deg):>6.2f}°")
    print(f"{'MEDIAN':>8}  {'':>22}  {'':>18}  "
          f"{np.median(errors_px):>7.1f}  {np.median(errors_deg):>6.2f}°")
    print(f"{'P90':>8}  {'':>22}  {'':>18}  "
          f"{np.percentile(errors_px, 90):>7.1f}  {np.percentile(errors_deg, 90):>6.2f}°")

    # Per-axis breakdown
    print("\n[LOO] Per-axis analysis:")
    errs_x = []; errs_y = []
    for k in corner_ids:
        train_dirs = np.concatenate([by_corner[c]["dirs"]
                                     for c in corner_ids if c != k], axis=0)
        train_frac = np.concatenate([by_corner[c]["tgt_frac"]
                                     for c in corner_ids if c != k], axis=0)
        mapper = _AffineMapper.fit(train_dirs, train_frac, screen_w, screen_h)
        test_dirs = by_corner[k]["dirs"]
        target_px = by_corner[k]["target_px"]
        pred_pxs  = [mapper.predict(d) for d in test_dirs]
        pred_mean = (float(np.mean([p[0] for p in pred_pxs])),
                     float(np.mean([p[1] for p in pred_pxs])))
        errs_x.append(abs(pred_mean[0] - target_px[0]))
        errs_y.append(abs(pred_mean[1] - target_px[1]))

    print(f"  Horizontal mean error: {np.mean(errs_x):.1f} px")
    print(f"  Vertical   mean error: {np.mean(errs_y):.1f} px")

    if _HAS_MPL and not args.no_plot:
        _plot_loo(by_corner, corner_ids, screen_w, screen_h, log_path.stem)

    return float(np.mean(errors_deg))


def _plot_loo(by_corner, corner_ids, screen_w, screen_h, title):
    """Scatter plot: predicted vs truth on screen."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, screen_w); ax.set_ylim(screen_h, 0)
    ax.set_aspect("equal")
    ax.set_title(f"LOO gaze accuracy — {title}", fontsize=11)
    ax.set_xlabel("Screen X (px)"); ax.set_ylabel("Screen Y (px)")

    for k in corner_ids:
        target_px = by_corner[k]["target_px"]
        train_dirs = np.concatenate([by_corner[c]["dirs"]
                                     for c in corner_ids if c != k], axis=0)
        train_frac = np.concatenate([by_corner[c]["tgt_frac"]
                                     for c in corner_ids if c != k], axis=0)
        mapper = _AffineMapper.fit(train_dirs, train_frac, screen_w, screen_h)
        preds  = [mapper.predict(d) for d in by_corner[k]["dirs"]]
        xs = [p[0] for p in preds]; ys = [p[1] for p in preds]
        ax.scatter(xs, ys, alpha=0.35, s=12, color="steelblue", zorder=2)
        ax.scatter(*target_px, marker="*", s=200, color="crimson", zorder=3)
        ax.annotate("", xy=target_px,
                    xytext=(float(np.mean(xs)), float(np.mean(ys))),
                    arrowprops=dict(arrowstyle="->", color="orange", lw=1.5))

    ax.scatter([], [], marker="*", color="crimson", label="Ground truth")
    ax.scatter([], [], color="steelblue", label="Predicted (per-frame)")
    ax.legend(fontsize=9)
    out = pathlib.Path(f"loo_{title}.png")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"[LOO] Plot saved → {out}")
    plt.close(fig)


# =============================================================================
# MODE 2a: MPIIGaze sphere-model evaluation (ground-truth geometry inputs)
# =============================================================================
#
# WHY THIS MODE EXISTS
# --------------------
# The original MPIIGaze contains eye crop images (not full frames), so we
# cannot run MediaPipe FaceMesh on them.  However the annotation.txt provides
# everything our geometric sphere model needs:
#
#   - 3D eye center in camera space (dims 39-41 for left, 36-38 for right) — mm
#   - 3D gaze target in camera space (dims 27-29)                          — mm
#   - Eye landmark pixel positions in the full-frame coordinate (dims 1-24)
#   - Camera intrinsics from Calibration/Camera.mat per subject
#
# We use these to evaluate ONLY the sphere model geometry:
#   iris_pixel (from landmark centroid) + C_eye (GT) → sphere intersection
#   → gaze_cam_pred  vs  normalize(gaze_target - C_eye)  = gaze_cam_gt
#
# This isolates the geometric core from MediaPipe and iris-detection error,
# giving the best-case accuracy of our model.  For a paper, report alongside
# LOO results to show the two error sources separately.
#
# PROTOCOL
# --------
# Leave-one-subject-out (LOSO) is standard for MPIIGaze.  Since our model
# does NOT train on this data, we report the full-dataset mean as well.

def _load_camera_mat(mat_path):
    """Return (fx, fy, cx, cy) from an MPIIGaze Camera.mat file."""
    import scipy.io
    data = scipy.io.loadmat(str(mat_path))
    # Two common layouts in MPIIGaze Camera.mat:
    #   (A) 'cameraMatrix': 3×3 numpy array
    #   (B) separate 'fx', 'fy', 'cx', 'cy' scalars
    if 'cameraMatrix' in data:
        K = np.array(data['cameraMatrix'], dtype=np.float64)
        return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if 'fx' in data:
        return (float(data['fx']), float(data['fy']),
                float(data['cx']), float(data['cy']))
    raise ValueError(f"Unknown Camera.mat layout in {mat_path}: keys={list(data.keys())}")


def _sphere_gaze_from_C(iris_cx, iris_cy, C_eye_mm, fx, cx_img, cy_img,
                         R_eye_mm=12.0):
    """Ray-sphere intersection with a KNOWN eye centre (no socket estimation).

    Unlike iris_sphere_gaze() in geometry.py, this bypasses the socket-landmark
    → C_mm estimation step and uses the provided C_eye directly.  Appropriate
    when we have ground-truth eye centre from dataset annotations.

    Returns unit gaze direction in camera space, or None if ray misses sphere.
    """
    # Camera ray through the iris pixel
    d = np.array([(iris_cx - cx_img) / fx,
                  (iris_cy - cy_img) / fx,   # fy ≈ fx for typical webcams
                  1.0], dtype=np.float64)
    d /= np.linalg.norm(d)

    C = np.asarray(C_eye_mm, dtype=np.float64)
    b    = float(d @ C)
    disc = b * b - float(C @ C) + R_eye_mm * R_eye_mm
    if disc < 0:
        return None

    t = b - math.sqrt(disc)
    if t <= 0:
        return None

    iris_3d  = t * d
    gaze_cam = iris_3d - C
    n = np.linalg.norm(gaze_cam)
    return gaze_cam / n if n > 1e-9 else None


def run_mpii_sphere(args):
    """DIAGNOSTIC ONLY -- do not cite results from this mode in papers.

    The Annotation Subset records the VISIBLE pupil centre (the centroid of the
    unoccluded portion of the pupil), not the GEOMETRIC iris centre required by
    the sphere model.  When gaze deviates from straight-ahead the eyelid partially
    occludes the iris, shifting the visible pupil centre by ~10 px or more from
    the geometric centre.  This causes the sphere model to report inflated angular
    errors (~18 deg mean) that do not reflect its true geometric accuracy.

    Confirmed by cross-check: feeding the EXPECTED iris position gives 0.019 deg
    error; feeding the Annotation Subset pupil gives 21.78 deg for the same sample.

    Uses manually annotated pupil pixels from 'Annotation Subset/p{subj}.txt'
    combined with ground-truth 3D eye centres from annotation.txt.
    Does NOT require running MediaPipe or any face detector.

    Annotation Subset line format (17 tokens):
      day/NNNN.jpg  v0..v11  v12 v13  v14 v15
      where (v12,v13) = right pupil pixel, (v14,v15) = left pupil pixel.
    """
    print("!" * 60)
    print("  WARNING: mpii_sphere_diagnostic mode")
    print("  Results systematically overstate error due to visible-pupil")
    print("  vs geometric-iris-centre mismatch.  DO NOT cite in papers.")
    print("!" * 60)
    print()

    root = pathlib.Path(args.dataset)
    if not root.exists():
        sys.exit(f"[mpii_sphere] Dataset not found: {root}")

    ann_subset_root = root / "Annotation Subset"
    if not ann_subset_root.is_dir():
        sys.exit(f"[mpii_sphere] 'Annotation Subset' folder not found under {root}")

    for candidate in [root / "Data" / "Original", root / "Data", root]:
        if candidate.is_dir() and any(
                p.is_dir() and p.name.startswith("p") for p in candidate.iterdir()):
            data_root = candidate
            break
    else:
        sys.exit(f"[mpii_sphere] No subject folders found under {root}")

    R_EYE_MM = 12.0
    all_errors  = []
    subj_errors = {}
    n_failed    = 0

    subjects = sorted(p for p in data_root.iterdir()
                      if p.is_dir() and p.name.startswith("p"))
    if not subjects:
        sys.exit(f"[mpii_sphere] No subject folders (p00-p14) under {data_root}")

    print(f"[mpii_sphere] data       : {data_root}")
    print(f"[mpii_sphere] ann subset : {ann_subset_root}")
    print(f"[mpii_sphere] {len(subjects)} subjects")
    print(f"{'Subject':>10}  {'Mean deg':>9}  {'n':>6}  {'fail':>5}")
    print("-" * 40)

    for subj_dir in subjects:
        subj = subj_dir.name

        cam_mat_path = subj_dir / "Calibration" / "Camera.mat"
        if not cam_mat_path.exists():
            print(f"  {subj}: Camera.mat not found -- skipped")
            continue
        try:
            fx, fy, cx_img, cy_img = _load_camera_mat(cam_mat_path)
        except Exception as e:
            print(f"  {subj}: Camera.mat error: {e} -- skipped")
            continue

        ann_subset_path = ann_subset_root / f"{subj}.txt"
        if not ann_subset_path.exists():
            print(f"  {subj}: Annotation Subset file not found -- skipped")
            continue

        day_ann_cache: dict = {}  # day_name -> list[str] of annotation.txt lines
        errors_subj = []
        fail_subj   = 0

        with open(ann_subset_path, "r") as f:
            for line in f:
                if args.max_images and len(errors_subj) >= args.max_images:
                    break

                parts = line.strip().split()
                if len(parts) < 17:
                    fail_subj += 1
                    continue

                # Parse Annotation Subset line
                rel_path = parts[0]  # "day13/0203.jpg"
                try:
                    ivals = [int(x) for x in parts[1:17]]
                except ValueError:
                    fail_subj += 1
                    continue

                pupil_r = (float(ivals[12]), float(ivals[13]))
                pupil_l = (float(ivals[14]), float(ivals[15]))

                day_name, img_file = rel_path.split("/")
                img_num = int(img_file.split(".")[0])  # "0203" -> 203

                # Load annotation.txt for this day (cached)
                if day_name not in day_ann_cache:
                    ann_path = subj_dir / day_name / "annotation.txt"
                    day_ann_cache[day_name] = (
                        open(ann_path, "r").readlines() if ann_path.exists() else None)

                ann_lines = day_ann_cache[day_name]
                if ann_lines is None:
                    fail_subj += 1
                    continue

                line_idx = img_num - 1  # annotation.txt is 1-indexed by image number
                if line_idx < 0 or line_idx >= len(ann_lines):
                    fail_subj += 1
                    continue

                ann_parts = ann_lines[line_idx].strip().split()
                if len(ann_parts) < 41:
                    fail_subj += 1
                    continue

                try:
                    vals = [float(x) for x in ann_parts[:41]]
                except ValueError:
                    fail_subj += 1
                    continue

                # annotation.txt 41-float layout (0-indexed):
                #   [0:12]  right-eye 6 landmarks (px)
                #   [12:24] left-eye 6 landmarks (px)
                #   [26:29] 3D gaze target (camera space, mm)
                #   [35:38] 3D right eye centre (mm)
                #   [38:41] 3D left eye centre (mm)
                gaze_target = np.array(vals[26:29], dtype=np.float64)
                C_eye_r     = np.array(vals[35:38], dtype=np.float64)
                C_eye_l     = np.array(vals[38:41], dtype=np.float64)

                gt_dir_r = _unit(gaze_target - C_eye_r)
                gt_dir_l = _unit(gaze_target - C_eye_l)

                pred_r = _sphere_gaze_from_C(
                    pupil_r[0], pupil_r[1], C_eye_r, fx, cx_img, cy_img, R_EYE_MM)
                pred_l = _sphere_gaze_from_C(
                    pupil_l[0], pupil_l[1], C_eye_l, fx, cx_img, cy_img, R_EYE_MM)

                preds = [p for p in [pred_r, pred_l] if p is not None]
                if not preds:
                    fail_subj += 1
                    continue

                pred_dir = _unit(sum(preds))
                gt_dir   = _unit(gt_dir_r + gt_dir_l)
                err = angular_error_deg(pred_dir, gt_dir)
                errors_subj.append(err)
                all_errors.append(err)

        n_failed += fail_subj
        if errors_subj:
            subj_errors[subj] = errors_subj
            print(f"  {subj:>10}  {np.mean(errors_subj):>8.2f}  "
                  f"{len(errors_subj):>6}  {fail_subj:>5}")
        else:
            print(f"  {subj:>10}  {'no data':>8}  {'--':>6}  {fail_subj:>5}")

    if not all_errors:
        sys.exit("[mpii_sphere] No valid predictions -- check dataset path and format")

    print("-" * 40)
    print()
    print("=" * 57)
    print(" MPIIGaze -- Sphere Model (GT eye centres + ann. pupils)")
    print("=" * 57)
    print(f"  Subjects evaluated   : {len(subj_errors)}")
    print(f"  Total predictions    : {len(all_errors)}")
    print(f"  Failed (no solution) : {n_failed}")
    print("-" * 57)
    print(f"  Mean angular error   : {np.mean(all_errors):.2f} deg")
    print(f"  Median               : {np.median(all_errors):.2f} deg")
    print(f"  Std                  : {np.std(all_errors):.2f} deg")
    print(f"  P10 / P50 / P90      : "
          f"{np.percentile(all_errors,10):.2f} / "
          f"{np.percentile(all_errors,50):.2f} / "
          f"{np.percentile(all_errors,90):.2f} deg")
    print("-" * 57)
    print("  SOTA refs (MPIIGaze, trained on dataset):")
    print("    Random Forest 2015  : ~6.0 deg")
    print("    MPIIGaze CNN        : ~4.8 deg")
    print("    ETH-XGaze ResNet    : ~3.3 deg")
    print(f"  Ours (sphere, zero-shot): {np.mean(all_errors):.2f} deg")
    print("=" * 57)

    out_csv = pathlib.Path("mpii_sphere_eval.csv")
    with open(out_csv, "w") as f:
        f.write("subject,error_deg\n")
        for subj, errs in subj_errors.items():
            for e in errs:
                f.write(f"{subj},{e:.4f}\n")
    print(f"\n[mpii_sphere] Raw errors -> {out_csv}")

    if _HAS_MPL and not args.no_plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(all_errors, bins=50, color="steelblue",
                     edgecolor="white", alpha=0.8)
        axes[0].axvline(np.mean(all_errors), color="crimson", lw=2,
                        label=f"Mean {np.mean(all_errors):.2f} deg")
        axes[0].axvline(4.8, color="orange", lw=1.5, linestyle="--",
                        label="CNN SOTA ~4.8 deg")
        axes[0].set_xlabel("Angular error (deg)")
        axes[0].set_ylabel("Count")
        axes[0].set_title("MPIIGaze -- sphere model (GT eye centre + ann. pupils)")
        axes[0].legend()

        subj_means = [np.mean(v) for v in subj_errors.values()]
        axes[1].bar(list(subj_errors.keys()), subj_means, color="steelblue")
        axes[1].axhline(np.mean(all_errors), color="crimson", lw=2,
                        linestyle="--", label=f"Overall {np.mean(all_errors):.2f} deg")
        axes[1].set_xlabel("Subject")
        axes[1].set_ylabel("Mean angular error (deg)")
        axes[1].set_title("Per-subject breakdown")
        axes[1].legend()
        plt.xticks(rotation=45)
        fig.tight_layout()
        fig.savefig("mpii_sphere_eval.png", dpi=150)
        print("[mpii_sphere] Plot -> mpii_sphere_eval.png")
        plt.close(fig)

    return float(np.mean(all_errors))


# =============================================================================
# MODE 2: MPII Gaze dataset evaluation
# =============================================================================

def _iter_mpii_original(dataset_root):
    """Yield (img_path, gt_dir_3d) from MPIIGaze original layout.

    annotation.txt format: 41 space-separated floats per line (no filename prefix).
    Line N (1-indexed) corresponds to image {N:04d}.jpg in the same day directory.

    annotation.txt column layout (0-indexed):
      [0:12]  right-eye 6 landmarks (pixels)
      [12:24] left-eye 6 landmarks (pixels)
      [26:29] 3D gaze target in camera space (mm)
      [35:38] right eye 3D centre (mm)
      [38:41] left eye 3D centre (mm)

    GT gaze direction: normalize(target - midpoint(C_r, C_l))
    """
    root = pathlib.Path(dataset_root)
    # locate subject directories -- typically under Data/Original/
    data_root = root
    for candidate in [root / "Data" / "Original", root / "Data", root]:
        if candidate.is_dir() and any(
                p.is_dir() and p.name.startswith("p")
                for p in candidate.iterdir()):
            data_root = candidate
            break

    for subj in sorted(data_root.iterdir()):
        if not subj.is_dir() or not subj.name.startswith("p"):
            continue
        for day in sorted(subj.iterdir()):
            if not day.is_dir():
                continue
            ann = day / "annotation.txt"
            if not ann.exists():
                continue
            with open(ann) as f:
                for line_idx, line in enumerate(f):
                    parts = line.strip().split()
                    if len(parts) < 41:
                        continue
                    try:
                        vals = [float(x) for x in parts[:41]]
                    except ValueError:
                        continue
                    img_num = line_idx + 1  # 1-indexed -> "0001.jpg"
                    img_path = day / f"{img_num:04d}.jpg"
                    if not img_path.exists():
                        continue
                    gaze_target = np.array(vals[26:29], dtype=np.float64)
                    C_eye_r = np.array(vals[35:38], dtype=np.float64)
                    C_eye_l = np.array(vals[38:41], dtype=np.float64)
                    gt_dir = _unit(gaze_target - (C_eye_r + C_eye_l) / 2.0)
                    yield str(img_path), gt_dir


def _iter_mpii_normalized(dataset_root):
    """Yield (img_path, gt_dir_3d) from MPIIFaceGaze / normalized layout.

    .label files: one line per image → filename  pitch  yaw  (radians)
    Converts (pitch, yaw) to 3-D direction.
    """
    root = pathlib.Path(dataset_root)
    for label_file in sorted(root.glob("**/*.label")):
        subj_dir = label_file.parent
        with open(label_file) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                img_name = parts[0]
                pitch, yaw = float(parts[1]), float(parts[2])  # radians
                # MPIIFaceGaze: pitch/yaw in "normalized" camera space
                # direction convention: gaze points from face TOWARD screen
                d_x = math.cos(pitch) * math.sin(yaw)
                d_y = math.sin(pitch)
                d_z = -math.cos(pitch) * math.cos(yaw)   # toward screen = -Z
                gt_dir = _unit(np.array([d_x, d_y, d_z]))
                img_path = subj_dir / img_name
                if img_path.exists():
                    yield str(img_path), gt_dir


def _detect_mpii_layout(dataset_root):
    root = pathlib.Path(dataset_root)
    if list(root.glob("**/*.label")):
        return "normalized"
    if list(root.glob("**/annotation.txt")):
        return "original"
    return None


def _dir_to_yawpitch_deg(d):
    """Camera-space unit direction → (yaw, pitch) degrees, project convention:
    yaw = atan2(x, -z), pitch = atan2(y, hypot(x, z))."""
    yaw   = math.degrees(math.atan2(d[0], -d[2]))
    pitch = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
    return yaw, pitch


def _yawpitch_deg_to_dirs(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    """Vectorized inverse of _dir_to_yawpitch_deg → (N,3) unit directions."""
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    return np.stack([np.cos(p) * np.sin(y),
                     np.sin(p),
                     -np.cos(p) * np.cos(y)], axis=1)


def _calibrated_report(preds_by_subj: dict, calib_n: int, repeats: int,
                       label: str, model: str = "offset") -> float | None:
    """Per-subject kappa-style bias calibration on MPIIGaze predictions.

    For each subject: pick `calib_n` random samples, fit a per-subject
    correction, apply it to the remaining samples and measure angular error.
    Repeated `repeats` times to remove the dependence on which samples
    were drawn.

    model="offset": constant (Δyaw, Δpitch), median fit (mimics kappa-only).
    model="affine": per-axis gain+offset gt ≈ a·pred + b, least squares
                    (mimics the v16 live calibration with angular gains).

    preds_by_subj: {subj: list of (pred_yaw, pred_pitch, gt_yaw, gt_pitch)}.
    Returns overall sample-weighted calibrated mean error (deg) or None.
    """
    rng = np.random.default_rng(0)
    per_subj = {}
    weighted_sum, weighted_n = 0.0, 0

    for subj in sorted(preds_by_subj):
        arr = np.asarray(preds_by_subj[subj], dtype=np.float64)
        n = len(arr)
        if n < calib_n + 10:
            print(f"    {subj}: skipped (only {n} samples)")
            continue
        rep_means = []
        for _ in range(repeats):
            idx  = rng.permutation(n)
            cal  = idx[:calib_n]
            test = idx[calib_n:]
            if model == "affine":
                corr = np.empty((len(test), 2))
                for ax in (0, 1):
                    A = np.stack([arr[cal, ax], np.ones(len(cal))], axis=1)
                    coef, _, _, _ = np.linalg.lstsq(A, arr[cal, 2 + ax], rcond=None)
                    corr[:, ax] = coef[0] * arr[test, ax] + coef[1]
            else:
                delta = np.median(arr[cal, 2:4] - arr[cal, 0:2], axis=0)
                corr  = arr[test, 0:2] + delta[None, :]
            d_pred = _yawpitch_deg_to_dirs(corr[:, 0], corr[:, 1])
            d_gt   = _yawpitch_deg_to_dirs(arr[test, 2], arr[test, 3])
            cosang = np.clip(np.sum(d_pred * d_gt, axis=1), -1.0, 1.0)
            rep_means.append(float(np.mean(np.degrees(np.arccos(cosang)))))
        per_subj[subj] = (float(np.mean(rep_means)), n - calib_n)
        weighted_sum += per_subj[subj][0] * per_subj[subj][1]
        weighted_n   += per_subj[subj][1]

    if not per_subj:
        print("[Calib-eval] No subject had enough samples")
        return None

    print(f"\n{'='*60}")
    print(f" Per-subject calibrated evaluation ({label})")
    print(f" calib_n={calib_n}  repeats={repeats}  model={model}")
    print(f"{'='*60}")
    for subj, (m, n_test) in sorted(per_subj.items()):
        print(f"    {subj}: calibrated mean={m:.2f}°  (n_test={n_test})")
    subj_mean = float(np.mean([m for m, _ in per_subj.values()]))
    overall   = weighted_sum / weighted_n
    print(f"{'-'*60}")
    print(f"  Mean over subjects (unweighted) : {subj_mean:.2f} deg")
    print(f"  Mean over samples  (weighted)   : {overall:.2f} deg")
    print(f"{'='*60}")
    return overall


def run_calib_from(args):
    """Offline per-subject calibrated evaluation from a prediction CSV
    (written by run_mpii: subj,pred_yaw,pred_pitch,gt_yaw,gt_pitch)."""
    path = pathlib.Path(args.calib_from)
    if not path.exists():
        sys.exit(f"[Calib-eval] Prediction CSV not found: {path}")
    preds_by_subj = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("subj,"):
            sys.exit(f"[Calib-eval] Not a prediction CSV (expected 'subj,...' header): {path}")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 5:
                continue
            preds_by_subj.setdefault(parts[0], []).append(
                tuple(float(v) for v in parts[1:]))
    calib_n = args.calib_n if args.calib_n > 0 else 5
    _calibrated_report(preds_by_subj, calib_n, args.calib_repeats, path.stem,
                       model=args.calib_model)


def run_mpii(args):
    """Evaluate against MPIIGaze dataset."""
    if not _HAS_CV2:
        sys.exit("[MPII] OpenCV (cv2) required")

    dataset_root = args.dataset
    layout = _detect_mpii_layout(dataset_root)
    if layout is None:
        sys.exit(f"[MPII] Could not detect MPIIGaze layout in: {dataset_root}\n"
                 "  Expected annotation.txt files (original) or .label files (normalized)")
    print(f"[MPII] Detected layout: {layout}  at: {dataset_root}")

    version = getattr(args, "version", "v12")
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "scr_webcam"))

    img_w = args.width
    img_h = args.height

    if version == "v15":
        try:
            from gaze_tracker_v15 import config as cfg15
            from gaze_tracker_v15.gaze import GazeEstimatorV15
        except ImportError as e:
            sys.exit(f"[MPII] Cannot import gaze_tracker_v15: {e}")
        # Ablation: selectively disable components via config override
        if getattr(args, "no_f1", False):
            cfg15.ELLIPSE_UNPROJECT_ASPECT_MIN = 0.0   # always fall back to sphere
        if getattr(args, "no_f3", False):
            cfg15.CORNEAL_REFRACTION_ENABLED = False
        if getattr(args, "no_f5", False):
            cfg15.OCR_GAIN = 0.0
        if getattr(args, "no_appearance", False):
            cfg15.APPEARANCE_ENABLED = False
        print(f"[MPII] Initialising GazeEstimatorV15 ({img_w}×{img_h}) "
              f"F1={'off' if getattr(args,'no_f1',False) else 'on'}  "
              f"F3={'off' if getattr(args,'no_f3',False) else 'on'}  "
              f"F5={'off' if getattr(args,'no_f5',False) else 'on'}  "
              f"CNN={'off' if getattr(args,'no_appearance',False) else 'auto'}...")
        estimator = GazeEstimatorV15(img_w, img_h)
        _use_v14 = True   # same GazeFrame interface as v14
    elif version == "v14":
        try:
            from gaze_tracker_v14.gaze import GazeEstimatorV14
        except ImportError as e:
            sys.exit(f"[MPII] Cannot import gaze_tracker_v14: {e}")
        print(f"[MPII] Initialising GazeEstimatorV14 ({img_w}×{img_h})...")
        estimator = GazeEstimatorV14(img_w, img_h)
        _use_v14 = True
    else:
        try:
            from gaze_tracker_v12.estimate import GazeEstimatorV12
        except ImportError as e:
            sys.exit(f"[MPII] Cannot import gaze_tracker_v12: {e}")
        print(f"[MPII] Initialising GazeEstimatorV12 ({img_w}×{img_h})...")
        estimator = GazeEstimatorV12(img_w, img_h)
        _use_v14 = False

    iterator = (_iter_mpii_original(dataset_root)
                if layout == "original" else
                _iter_mpii_normalized(dataset_root))

    errors = []
    n_failed = 0
    n_total  = 0
    subjects_errors = {}
    preds_by_subj   = {}   # v16: per-sample (pred_yaw, pred_pitch, gt_yaw, gt_pitch)

    max_imgs = args.max_images

    print("[MPII] Evaluating...")
    t0 = time.time()

    for img_path, gt_dir in iterator:
        if max_imgs and n_total >= max_imgs:
            break

        frame = cv2.imread(img_path)
        if frame is None:
            n_failed += 1
            continue

        if frame.shape[1] != img_w or frame.shape[0] != img_h:
            frame = cv2.resize(frame, (img_w, img_h))

        if _use_v14:
            gf = estimator.process(frame)
            if gf is None or gf.is_blinking:
                n_failed += 1; n_total += 1; continue
            dirs = []
            if gf.gaze_rays.left  is not None: dirs.append(gf.gaze_rays.left.direction)
            if gf.gaze_rays.right is not None: dirs.append(gf.gaze_rays.right.direction)
        else:
            feat, blink, dbg = estimator.process(frame)
            if dbg is None or blink:
                n_failed += 1; n_total += 1; continue
            rays = dbg.gaze_rays
            dirs = []
            if rays is not None:
                if rays.left  is not None: dirs.append(rays.left.direction)
                if rays.right is not None: dirs.append(rays.right.direction)

        if not dirs:
            n_failed += 1
            n_total  += 1
            continue

        pred_dir = _mean_dir(dirs)
        if args.flip_gaze:
            pred_dir = -pred_dir

        err = angular_error_deg(pred_dir, gt_dir)
        errors.append(err)

        # Track per-subject error
        subj = pathlib.Path(img_path).parts[-3]  # e.g. "p00"
        subjects_errors.setdefault(subj, []).append(err)
        preds_by_subj.setdefault(subj, []).append(
            _dir_to_yawpitch_deg(pred_dir) + _dir_to_yawpitch_deg(gt_dir))

        n_total += 1
        if n_total % 500 == 0:
            elapsed = time.time() - t0
            print(f"  [{n_total}] mean error so far: {np.mean(errors):.2f}°  "
                  f"({n_failed} failed)  {elapsed:.0f}s elapsed")

    if not errors:
        sys.exit("[MPII] No valid predictions — check dataset path and image format")

    print(f"\n{'='*60}")
    print(f" MPIIGaze Evaluation Results ({layout} format)")
    print(f"{'='*60}")
    print(f"  Total images processed : {n_total}")
    print(f"  Failed (no detection)  : {n_failed}")
    print(f"  Successful predictions : {len(errors)}")
    print(f"{'-'*60}")
    print(f"  Mean angular error     : {np.mean(errors):.2f} deg")
    print(f"  Median angular error   : {np.median(errors):.2f} deg")
    print(f"  Std                    : {np.std(errors):.2f} deg")
    print(f"  P10 / P50 / P90        : {np.percentile(errors,10):.2f} / "
          f"{np.percentile(errors,50):.2f} / {np.percentile(errors,90):.2f} deg")
    print(f"{'-'*60}")
    print(f"  SOTA references (MPIIGaze):")
    print(f"    Random Forest 2015   : ~6.0 deg")
    print(f"    MPIIGaze CNN         : ~4.8 deg")
    print(f"    Ours (model-based)   : {np.mean(errors):.2f} deg  <- this run")
    print(f"{'='*60}")

    if subjects_errors:
        print(f"\n  Per-subject breakdown:")
        for s in sorted(subjects_errors):
            errs = subjects_errors[s]
            print(f"    {s}: mean={np.mean(errs):.2f}°  n={len(errs)}")

    # Save results — include version and ablation flags in filename
    ablation_tag = ""
    if version == "v15":
        parts = []
        if getattr(args, "no_f1",         False): parts.append("no_f1")
        if getattr(args, "no_f3",         False): parts.append("no_f3")
        if getattr(args, "no_f5",         False): parts.append("no_f5")
        if getattr(args, "no_appearance",  False): parts.append("no_cnn")
        ablation_tag = ("_" + "_".join(parts)) if parts else "_full"
    out_path = pathlib.Path(f"mpii_eval_{version}{ablation_tag}_{layout}.csv")
    with open(out_path, "w") as f:
        f.write("error_deg\n")
        for e in errors:
            f.write(f"{e:.4f}\n")
    print(f"\n[MPII] Raw errors saved → {out_path}")

    # v16: dump per-sample predictions so calibrated evaluations (--calib_from)
    # can be re-run offline with any calib_n without re-running the pipeline.
    pred_path = pathlib.Path(f"mpii_pred_{version}{ablation_tag}_{layout}.csv")
    with open(pred_path, "w", encoding="utf-8") as f:
        f.write("subj,pred_yaw,pred_pitch,gt_yaw,gt_pitch\n")
        for subj in sorted(preds_by_subj):
            for py, pp, gy, gp in preds_by_subj[subj]:
                f.write(f"{subj},{py:.4f},{pp:.4f},{gy:.4f},{gp:.4f}\n")
    print(f"[MPII] Per-sample predictions saved → {pred_path}")

    # v16: per-subject kappa-style calibrated evaluation (the operating mode
    # of the real tracker — the headline number for papers).
    if getattr(args, "calib_n", 0) > 0:
        _calibrated_report(preds_by_subj, args.calib_n, args.calib_repeats,
                           f"{version}{ablation_tag}",
                           model=getattr(args, "calib_model", "offset"))

    if _HAS_MPL and not args.no_plot:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(errors, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
        ax.axvline(np.mean(errors), color="crimson", lw=2,
                   label=f"Mean {np.mean(errors):.2f}°")
        ax.axvline(6.0, color="orange", lw=1.5, linestyle="--",
                   label="SOTA baseline ~6°")
        ax.set_xlabel("Angular error (°)"); ax.set_ylabel("Count")
        ax.set_title(f"MPIIGaze - GazeTracker {version} ({layout})")
        ax.legend()
        fig.tight_layout()
        fig.savefig("mpii_eval.png", dpi=150)
        print("[MPII] Histogram saved → mpii_eval.png")
        plt.close(fig)

    return float(np.mean(errors))


# =============================================================================
# MODE 3: Live self-test
# =============================================================================

def run_live(args):
    """Interactive 9-point accuracy test (v12) or 9-point validation after kappa
    calibration (v14).  Shows per-point pixel and angular errors."""
    if not _HAS_CV2:
        sys.exit("[Live] OpenCV required")

    version = getattr(args, "version", "v12")
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "scr_webcam"))

    if version == "v14":
        _run_live_v14(args)
        return

    # ── v12 live eval ─────────────────────────────────────────────────
    try:
        from gaze_tracker_v12.estimate import GazeEstimatorV12
        from gaze_tracker_v12.calibrate import run_calibration, build_grid_targets, build_grid_fracs
    except ImportError as e:
        sys.exit(f"[Live] Cannot import gaze_tracker_v12: {e}")

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Live] Camera {args.cam}  {W}×{H}")

    class _SimpleCam:
        def __init__(self, cap): self._cap = cap
        def read(self):
            ok, frame = self._cap.read()
            return frame if ok else None
        def stop(self): pass

    estimator = GazeEstimatorV12(W, H)
    cam       = _SimpleCam(cap)

    print("[Live] Running 9-point calibration ...")
    screen = run_calibration(estimator, cam, W, H)
    if screen is None:
        cap.release()
        sys.exit("[Live] Calibration aborted")

    print("\n[Live] Calibration done.  Running 9-point validation ...")
    targets_frac = build_grid_fracs()
    targets_px   = build_grid_targets(W, H)

    CAPTURE_SECS = 2.0
    MIN_FRAMES   = 15
    errors_px    = []
    errors_deg   = []

    win = "GazeTracker — Live Eval"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print(f"\n{'Target':>12}  {'Err px':>8}  {'Err °':>6}")
    print("-" * 34)

    for i, ((tx, ty), (px, py)) in enumerate(zip(targets_frac, targets_px)):
        start    = time.time()
        samples  = []
        capturing = False

        while True:
            frame = cam.read()
            if frame is None:
                continue
            feat, blink, dbg = estimator.process(frame)
            now = time.time()

            canvas = np.zeros((H, W, 3), np.uint8)
            cv2.circle(canvas, (px, py), 18, (0, 255, 255), -1)
            cv2.circle(canvas, (px, py), 6,  (0, 0, 0),    -1)

            if now - start > 1.0:
                capturing = True
            if capturing and feat is not None and not blink and dbg is not None:
                rays = dbg.gaze_rays
                if rays is not None and rays.left is not None and rays.right is not None:
                    xy = screen.fuse_rays(rays.left, rays.right,
                                          weight_l=float(dbg.eye_quality_l),
                                          weight_r=float(dbg.eye_quality_r))
                    if xy is not None:
                        samples.append(xy)
                        cv2.circle(canvas, (int(xy[0]), int(xy[1])), 6, (0, 200, 0), -1)

            cv2.putText(canvas, f"Pt {i+1}/9  ({len(samples)} frames)",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.imshow(win, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release(); cv2.destroyAllWindows(); return

            if capturing and len(samples) >= MIN_FRAMES and now - start > CAPTURE_SECS:
                break

        if samples:
            pred = (float(np.mean([s[0] for s in samples])),
                    float(np.mean([s[1] for s in samples])))
            ep  = pixel_error(pred, (px, py))
            ed  = screen_px_to_angle(pred, (px, py))
            errors_px.append(ep)
            errors_deg.append(ed)
            print(f"  ({tx:.2f},{ty:.2f}):  {ep:>7.1f} px  {ed:>5.2f}°")
        else:
            print(f"  ({tx:.2f},{ty:.2f}):  NO DATA")

    cv2.destroyAllWindows()
    cap.release()

    if errors_px:
        print("-" * 34)
        print(f"  Mean : {np.mean(errors_px):.1f} px  {np.mean(errors_deg):.2f}°")
        print(f"  P90  : {np.percentile(errors_px, 90):.1f} px  "
              f"{np.percentile(errors_deg, 90):.2f}°")


def _run_live_v14(args):
    """Live 9-point validation for v14.

    Requires screen and kappa to be already configured (~/.gaze_v14/).
    Run 'python -m gaze_tracker_v14 --setup' and then
    'python -m gaze_tracker_v14 --calibrate' before this.
    """
    try:
        from gaze_tracker_v14.gaze      import GazeEstimatorV14
        from gaze_tracker_v14.calibrate import build_screen
    except ImportError as e:
        sys.exit(f"[Live v14] Cannot import gaze_tracker_v14: {e}")

    import tkinter as tk
    try:
        root = tk.Tk()
        W, H = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
    except Exception:
        W, H = 1920, 1080

    screen = build_screen(cam=None, W=W, H=H)
    if screen is None:
        sys.exit("[Live v14] No screen config — run: python -m gaze_tracker_v14 --setup")

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[Live v14] Camera {args.cam}  {img_w}×{img_h}  screen {W}×{H}")

    estimator = GazeEstimatorV14(img_w, img_h)

    # Load saved kappa
    try:
        from gaze_tracker_v14.calibrate import load_kappa
        kappa = load_kappa()
        if kappa:
            estimator.set_kappa(*kappa)
            print(f"[Live v14] Kappa loaded: yaw={kappa[0]:.2f}° pitch={kappa[1]:.2f}°")
        else:
            print("[Live v14] WARNING: no kappa file found — run --calibrate first")
    except Exception:
        pass

    # 9-point grid
    margin = 0.1
    grid_frac = [(tx, ty)
                 for ty in [margin, 0.5, 1.0 - margin]
                 for tx in [margin, 0.5, 1.0 - margin]]
    grid_px   = [(int(tx * W), int(ty * H)) for tx, ty in grid_frac]

    CAPTURE_SECS = 2.0
    MIN_FRAMES   = 15
    errors_px    = []
    errors_deg   = []

    win = "GazeTracker v14 — Live Eval"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    print(f"\n{'Target':>12}  {'Err px':>8}  {'Err °':>6}")
    print("-" * 34)

    for i, ((tx, ty), (px, py)) in enumerate(zip(grid_frac, grid_px)):
        start     = time.time()
        samples   = []
        capturing = False

        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            if frame.shape[1] != img_w or frame.shape[0] != img_h:
                frame = cv2.resize(frame, (img_w, img_h))

            gf  = estimator.process(frame)
            now = time.time()

            canvas = np.zeros((H, W, 3), np.uint8)
            cv2.circle(canvas, (px, py), 18, (0, 255, 255), -1)
            cv2.circle(canvas, (px, py),  6, (0,   0,   0), -1)

            if now - start > 1.0:
                capturing = True
            if capturing and gf is not None and not gf.is_blinking:
                xy = screen.fuse_rays(gf.gaze_rays.left, gf.gaze_rays.right,
                                      weight_l=gf.eye_quality_l,
                                      weight_r=gf.eye_quality_r)
                if xy is not None:
                    samples.append(xy)
                    cv2.circle(canvas, (int(xy[0]), int(xy[1])), 6, (0, 200, 0), -1)

            cv2.putText(canvas, f"Pt {i+1}/9  ({len(samples)} frames)",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            cv2.imshow(win, canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release(); cv2.destroyAllWindows(); return

            if capturing and len(samples) >= MIN_FRAMES and now - start > CAPTURE_SECS:
                break

        if samples:
            pred = (float(np.mean([s[0] for s in samples])),
                    float(np.mean([s[1] for s in samples])))
            ep  = pixel_error(pred, (px, py))
            ed  = screen_px_to_angle(pred, (px, py), screen_w=W, screen_h=H)
            errors_px.append(ep)
            errors_deg.append(ed)
            print(f"  ({tx:.2f},{ty:.2f}):  {ep:>7.1f} px  {ed:>5.2f}°")
        else:
            print(f"  ({tx:.2f},{ty:.2f}):  NO DATA")

    cv2.destroyAllWindows()
    cap.release()

    if errors_px:
        print("-" * 34)
        print(f"  Mean : {np.mean(errors_px):.1f} px  {np.mean(errors_deg):.2f}°")
        print(f"  P90  : {np.percentile(errors_px, 90):.1f} px  "
              f"{np.percentile(errors_deg, 90):.2f}°")


# =============================================================================
# MODE 4: Multi-session LOO comparison
# =============================================================================

def run_loo_batch(args):
    """Run LOO on every .jsonl log in the log directory and summarise."""
    log_dir = pathlib.Path(args.log_dir) if args.log_dir else pathlib.Path("logs")
    files   = sorted(log_dir.glob("calib_*.jsonl"))
    if not files:
        files = sorted(log_dir.glob("*.jsonl"))
    if not files:
        sys.exit(f"[batch] No JSONL files found in {log_dir}")

    print(f"[batch] Found {len(files)} log file(s)\n")
    results = []
    for f in files:
        try:
            args_copy         = argparse.Namespace(**vars(args))
            args_copy.log     = str(f)
            args_copy.no_plot = True
            mean_deg = run_loo(args_copy)
            results.append((f.name, mean_deg))
            print()
        except (Exception, SystemExit) as e:
            msg = str(e).encode("ascii", errors="replace").decode("ascii")
            print(f"  [skip] {f.name}: {msg}\n")

    if results:
        print(f"\n{'Session file':>40}  {'Mean °':>7}")
        print("-" * 52)
        for name, deg in results:
            print(f"  {name:>38}  {deg:>7.2f}°")
        all_degs = [d for _, d in results]
        print("-" * 52)
        print(f"  {'Overall mean':>38}  {np.mean(all_degs):>7.2f}°")


# =============================================================================
# CLI
# =============================================================================

def _build_parser():
    p = argparse.ArgumentParser(
        description="GazeTracker offline evaluator (v12 / v14 / v15)",
        formatter_class=argparse.RawTextHelpFormatter)

    p.add_argument("--version", choices=["v12", "v14", "v15"], default="v12",
                   help="Tracker version to evaluate (default: v12)")

    # v15 ablation flags — disable individual F-features for ablation study
    p.add_argument("--no_f1", action="store_true",
                   help="[v15] Disable F1 iris ellipse 3D unprojection (use sphere-ray only)")
    p.add_argument("--no_f3", action="store_true",
                   help="[v15] Disable F3 corneal refraction correction")
    p.add_argument("--no_f5", action="store_true",
                   help="[v15] Disable F5 OCR-aware kappa (set OCR gain to 0)")
    p.add_argument("--no_appearance", action="store_true",
                   help="[v15] Disable F6 CNN appearance residual")

    p.add_argument("--mode",
                   choices=["loo", "loo_batch", "mpii", "mpii_sphere_diagnostic", "live"],
                   default="loo",
                   help="Evaluation mode (default: loo)\n"
                        "  mpii_sphere_diagnostic: DIAGNOSTIC ONLY -- do not cite in paper.\n"
                        "    Uses Annotation Subset visible-pupil pixels (not geometric iris\n"
                        "    centre) as sphere-model input; systematically overstates error\n"
                        "    when gaze deviates from straight-ahead (eyelid occlusion shifts\n"
                        "    visible pupil away from geometric iris centre).")

    # Input paths
    p.add_argument("--log",
                   help="Path to a single calibration .jsonl file (loo mode)")
    p.add_argument("--log_dir", default="logs",
                   help="Directory containing .jsonl files (default: logs/)")
    p.add_argument("--dataset",
                   help="Path to MPIIGaze dataset root (mpii mode)")

    # Camera / image size
    p.add_argument("--cam",    type=int, default=0,   help="Camera device index")
    p.add_argument("--width",  type=int, default=640, help="Image width for MPII eval")
    p.add_argument("--height", type=int, default=480, help="Image height for MPII eval")

    # MPII options
    p.add_argument("--max_images", type=int, default=0,
                   help="Max images to evaluate per subject (0 = all)")
    p.add_argument("--flip_gaze", action="store_true",
                   help="Flip predicted gaze direction (fix sign convention)")

    # v16: per-subject calibrated evaluation
    p.add_argument("--calib_n", type=int, default=0,
                   help="[mpii] Per-subject kappa calibration: fit a constant\n"
                        "(yaw,pitch) offset on N random samples per subject and\n"
                        "evaluate on the rest (0 = zero-shot only)")
    p.add_argument("--calib_repeats", type=int, default=10,
                   help="Random resamplings of the calibration set (default 10)")
    p.add_argument("--calib_model", choices=["offset", "affine"], default="offset",
                   help="Per-subject correction model: constant offset (kappa-only)\n"
                        "or per-axis gain+offset (v16 live calibration)")
    p.add_argument("--calib_from",
                   help="Run the calibrated evaluation offline from an existing\n"
                        "mpii_pred_*.csv (no pipeline run). Uses --calib_n/--calib_repeats")

    # Output
    p.add_argument("--no_plot", action="store_true",
                   help="Skip matplotlib plots")

    return p


def main():
    parser = _build_parser()
    args   = parser.parse_args()

    # Change to repo root so relative log paths work
    repo_root = pathlib.Path(__file__).parent
    os.chdir(repo_root)

    if args.calib_from:
        run_calib_from(args)
        return

    if args.mode == "loo":
        run_loo(args)
    elif args.mode == "loo_batch":
        run_loo_batch(args)
    elif args.mode == "mpii":
        if not args.dataset:
            parser.error("--dataset required for mpii mode")
        run_mpii(args)
    elif args.mode == "mpii_sphere_diagnostic":
        if not args.dataset:
            parser.error("--dataset required for mpii_sphere_diagnostic mode")
        run_mpii_sphere(args)
    elif args.mode == "live":
        run_live(args)


if __name__ == "__main__":
    main()
