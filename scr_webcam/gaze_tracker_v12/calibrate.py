# =============================================================================
# file    : calibrate.py
# role    : Calibration session.  Shows cursor targets on screen, collects
#           gaze rays from the estimator, runs the solver, returns ScreenPlane.
#
# flow:
#   1. wait_for_face()         — hold still for 2 s so head pose settles
#   2. for each of 9 targets   — _capture_target() shows dot, collects frames
#   3. build_grid_fracs()      — 3×3 grid at 5% margin
#   4. screen_solver.solve()   — linear solver (preferred)
#      └ if fails → sckg.fit() — nonlinear fallback
#   5. return ScreenPlane      — used by main.py for all subsequent tracking
#
# what_is_collected_per_target:
#   left / right GazeRay    — binocular ray pair (2× equations for solver)
#   iris_cy_l/r             — detected iris pixel y (for diagnostics)
#   mp_cy_l/r               — MediaPipe iris landmark y (for comparison)
#   sp_pitch_l/r            — sphere-model pitch angle (for diagnostics)
#
# diagnostic_output:
#   After collection prints per-target: yaw, pitch, Z_mm, iris_cy, mp_cy,
#   sphere_pitch — useful for diagnosing vertical sensitivity issues.
#
# mini_recalibration:
#   run_mini_recalibration() — 3-point (TL, centre, BR) version.
#   Called automatically by main.py when drift hits HARD threshold.
#
# main_functions:
#   run_calibration(est, cam, W, H)        → ScreenPlane or None (aborted)
#   run_mini_recalibration(est, cam, …)    → updated ScreenPlane
# =============================================================================
"""
GazeTracker v12 — calibrate.py
================================
9-point cursor-follow calibration session that produces SCKG optimizer input.

Differences from v11:
  - Collects binocular ray pairs (L + R per target) for better SCKG conditioning
  - Calls sckg.fit() to obtain ScreenPlane (not fit_from_gaze_rays)
  - 9-point 3×3 grid at 5% margins
  - Captures CALIB_MIN_FRAMES_PER_POINT stable frames per target
"""

import cv2
import json
import logging
import numpy as np
import pathlib
import time
import math

try:
    from . import config
    from .screen import ScreenPlane, AffineGazeMapper
    from .geometry import GazeRay
    from .screen_solver import solve as direct_solve
except ImportError:
    import config
    from screen import ScreenPlane, AffineGazeMapper
    from geometry import GazeRay
    from screen_solver import solve as direct_solve


# ── Calibration JSONL export (for eval_gaze.py LOO evaluation) ───────

def _save_calib_jsonl(all_samples_raw: list, screen_w: int, screen_h: int) -> None:
    """Write a compact JSONL file that eval_gaze.py can use for LOO evaluation.

    Format: one JSON object per frame containing ray directions and target
    fraction.  All calibration sessions are saved to logs/calib_*.jsonl so
    eval_gaze.py --mode loo picks up the most recent one automatically.
    """
    import time as _time
    log_dir = pathlib.Path(__file__).parent.parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)

    ts    = _time.strftime("%Y%m%d_%H%M%S")
    path  = log_dir / f"calib_v12_{ts}.jsonl"

    with open(path, "w", encoding="utf-8") as f:
        session_rec = {
            "type": "session_start",
            "screen_w": screen_w,
            "screen_h": screen_h,
            "_ts": _time.time(),
        }
        f.write(json.dumps(session_rec) + "\n")

        # Build a mapping from (tx, ty) fraction to a stable corner index
        seen_targets: dict = {}
        for s in all_samples_raw:
            key = (round(s["tx"], 4), round(s["ty"], 4))
            if key not in seen_targets:
                seen_targets[key] = len(seen_targets)

        for s in all_samples_raw:
            key    = (round(s["tx"], 4), round(s["ty"], 4))
            l_ray  = s.get("left")
            r_ray  = s.get("right")
            rec = {
                "type": "frame",
                "corner_idx": seen_targets[key],
                "target_px": [int(s["tx"] * screen_w), int(s["ty"] * screen_h)],
                "tx": s["tx"],
                "ty": s["ty"],
                "ray_l_dir": l_ray.direction.tolist() if l_ray is not None else None,
                "ray_r_dir": r_ray.direction.tolist() if r_ray is not None else None,
                "ray_l_origin": l_ray.origin.tolist() if l_ray is not None else None,
                "ray_r_origin": r_ray.origin.tolist() if r_ray is not None else None,
                "sp_pitch_l": s.get("sp_pitch_l"),
                "sp_pitch_r": s.get("sp_pitch_r"),
                "iris_cy_l": s.get("iris_cy_l"),
                "iris_cy_r": s.get("iris_cy_r"),
                "_ts": _time.time(),
            }
            f.write(json.dumps(rec) + "\n")

    print(f"[Calibrate] Saved calibration data → {path}")


# ── 9-point target grid ───────────────────────────────────────────────

def build_grid_targets(W: int, H: int,
                        margin: float = None) -> list[tuple[int, int]]:
    """Return 9 calibration target positions (px) in a 3×3 grid.

    Order: row-major (TL → TC → TR → ML → MC → MR → BL → BC → BR).
    """
    if margin is None:
        margin = config.CALIB_MARGIN
    xs = [int(W * margin), W // 2, int(W * (1 - margin))]
    ys = [int(H * margin), H // 2, int(H * (1 - margin))]
    return [(x, y) for y in ys for x in xs]


def build_grid_fracs(margin: float = None) -> np.ndarray:
    """Return 9 calibration targets as (tx, ty) fractions."""
    if margin is None:
        margin = config.CALIB_MARGIN
    xs = [margin, 0.5, 1.0 - margin]
    ys = [margin, 0.5, 1.0 - margin]
    return np.array([(x, y) for y in ys for x in xs], dtype=np.float64)


# ── Face stability gate ───────────────────────────────────────────────

def wait_for_face(est, cam, W: int, H: int, win_name: str,
                   dur: float = 2.0) -> bool:
    """Block until a face is detected and stable for `dur` seconds.

    Returns True if successful, False if 'q' pressed.
    """
    fd_start = None
    while True:
        frame = cam.read()
        if frame is None:
            continue
        feat, blink, _ = est.process(frame)
        face_ok = feat is not None and not blink
        canvas = np.zeros((H, W, 3), np.uint8)
        now = time.time()
        if face_ok:
            if fd_start is None:
                fd_start = now
            el = now - fd_start
            if el >= dur:
                return True
            msg = f"Hold still... {el:.1f}/{dur:.0f}s"
        else:
            fd_start = None
            msg = "Face not detected — look at camera"

        cv2.putText(canvas, msg, (W//2 - 200, H//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return False
    return True


# ── Per-target capture ────────────────────────────────────────────────

def _capture_target(est, cam, W: int, H: int, win_name: str,
                     tx_frac: float, ty_frac: float) -> "list[dict] | None":
    """Show a single calibration target and collect stable gaze samples.

    Returns a list of sample dicts (each has left/right GazeRay) or None.
    """
    tgt_x = int(tx_frac * W)
    tgt_y = int(ty_frac * H)

    move_secs    = config.CURSOR_CALIB_MOVE_SECS
    wait_secs    = config.CURSOR_CALIB_WAIT_SECS
    capture_secs = config.CURSOR_CALIB_CAPTURE_SECS
    flash_secs   = config.CURSOR_CALIB_FLASH_SECS
    min_frames   = config.CURSOR_CALIB_MIN_FRAMES

    start = time.time()
    samples = []

    # iris-to-socket offset histories — used to show live eye-movement quality.
    # Offset = iris_cy_img - sock_py, where sock_py is the y-pixel of the eye
    # socket centre computed from the 3D eye origin.
    # focal_px assumes 70° horizontal FOV (same as estimate.py).
    _focal_px = W / (2.0 * math.tan(math.radians(35.0)))
    _offset_l: list[float] = []
    _offset_r: list[float] = []

    phase = "move"
    phase_start = start

    while True:
        frame = cam.read()
        if frame is None:
            continue

        feat, blink, dbg = est.process(frame)
        now = time.time()
        elapsed = now - phase_start

        canvas = np.zeros((H, W, 3), np.uint8)
        color  = (0, 255, 255)

        if phase == "move":
            if elapsed > move_secs:
                phase = "wait"; phase_start = now
        elif phase == "wait":
            if elapsed > wait_secs:
                phase = "capture"; phase_start = now
        elif phase == "capture":
            if feat is not None and not blink and dbg is not None:
                gr = dbg.gaze_rays
                samples.append({
                    "left":  gr.left,
                    "right": gr.right,
                    "tx":    tx_frac,
                    "ty":    ty_frac,
                    "iris_cy_l": dbg.iris_cy_l,
                    "iris_cy_r": dbg.iris_cy_r,
                    "mp_cy_l": dbg.iris_dbg_l.get("mp_iris_cy", float("nan")),
                    "mp_cy_r": dbg.iris_dbg_r.get("mp_iris_cy", float("nan")),
                    "sp_pitch_l": dbg.sphere_pitch_l,
                    "sp_pitch_r": dbg.sphere_pitch_r,
                })
                # Track iris-to-socket offset for live quality indicator
                _cy_img = H / 2.0
                for _C, _icy, _hist in [
                    (dbg.C_eye_l_mm, dbg.iris_cy_l, _offset_l),
                    (dbg.C_eye_r_mm, dbg.iris_cy_r, _offset_r),
                ]:
                    if _C is not None and _C[2] > 0 and _icy is not None:
                        _sock_py = _cy_img + _C[1] * _focal_px / _C[2]
                        _hist.append(float(_icy) - _sock_py)
            if elapsed > capture_secs and len(samples) >= min_frames:
                phase = "flash"; phase_start = now
                color = (0, 255, 0)
        elif phase == "flash":
            color = (0, 255, 0) if int(elapsed / flash_secs * 4) % 2 == 0 else (0, 180, 0)
            if elapsed > flash_secs:
                break

        # Draw target
        cv2.circle(canvas, (tgt_x, tgt_y), 18, color, -1)
        cv2.circle(canvas, (tgt_x, tgt_y), 6, (0, 0, 0), -1)
        prog = f"{len(samples)}/{min_frames}"
        cv2.putText(canvas, prog, (tgt_x + 25, tgt_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        # Live iris-to-socket offset indicator (only during active capture).
        # Shows how many pixels the iris has moved relative to the socket — a
        # near-zero range means the user is tracking with head movement, not eyes.
        if phase == "capture":
            cv2.putText(canvas, "Keep head STILL — move only eyes",
                        (W//2 - 200, H - 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
            for _lbl, _hist, _yp in [("L", _offset_l, H-60), ("R", _offset_r, H-35)]:
                if _hist:
                    _cur   = _hist[-1]
                    _range = max(_hist) - min(_hist) if len(_hist) > 1 else 0.0
                    _clr   = (0, 220, 60) if _range >= 3.0 else (0, 200, 220)
                    cv2.putText(canvas,
                                f"Eye {_lbl}: {_cur:+.1f}px  range={_range:.1f}px",
                                (20, _yp),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, _clr, 1)

        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None

    return samples if len(samples) >= min_frames else None


# ── Full 9-point calibration session ─────────────────────────────────

def run_calibration(est, cam, W: int, H: int,
                     win_name: str = "GazeTracker v12 — Calibration",
                     dz_mm: "float | None" = None) -> "ScreenPlane | None":
    """Run 9-point cursor-follow calibration and return a fitted ScreenPlane.

    Collects binocular ray pairs per target, then calls sckg.fit().

    Returns ScreenPlane or None if calibration was aborted.
    """
    targets_frac = build_grid_fracs()
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    if not wait_for_face(est, cam, W, H, win_name):
        return None

    # Collect all samples
    all_ray_origins  = []   # (N_binocular, 3)
    all_optical_rays = []   # (N_binocular, 3)
    all_targets_frac = []   # (N_binocular, 2)
    all_samples_raw  = []   # raw sample dicts for diagnostics

    for i, (tx, ty) in enumerate(targets_frac):
        samples = _capture_target(est, cam, W, H, win_name, tx, ty)
        if samples is None:
            print(f"[Calibrate] Aborted at target {i+1}")
            cv2.destroyWindow(win_name)
            return None
        print(f"[Calibrate] Target {i+1}/9: {len(samples)} samples collected")

        for s in samples:
            all_samples_raw.append(s)
            # Left eye
            all_ray_origins.append(s["left"].origin)
            all_optical_rays.append(s["left"].direction)
            all_targets_frac.append([s["tx"], s["ty"]])
            # Right eye (binocular — separate ray origin, same target)
            all_ray_origins.append(s["right"].origin)
            all_optical_rays.append(s["right"].direction)
            all_targets_frac.append([s["tx"], s["ty"]])

    ray_origins  = np.array(all_ray_origins,  dtype=np.float64)
    optical_rays = np.array(all_optical_rays, dtype=np.float64)
    targets_arr  = np.array(all_targets_frac, dtype=np.float64)

    # ── Diagnostic: per-target mean gaze direction + iris positions ────
    print("\n[Calib Diag] Per-target mean camera-space yaw/pitch (deg):")
    print(f"  {'Target':18s}  {'yaw':>7s}  {'pitch':>7s}  {'Z_mm':>7s}  "
          f"{'iris_cy_L':>9s}  {'mp_cy_L':>7s}  {'sp_pitch_L':>10s}")
    for tx, ty in sorted(set(map(tuple, all_targets_frac))):
        idxs = [k for k, (ttx, tty) in enumerate(all_targets_frac) if ttx==tx and tty==ty]
        dirs = np.array([all_optical_rays[k] for k in idxs])
        orig = np.array([all_ray_origins[k]  for k in idxs])
        dirs_n = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9)
        d_mean = dirs_n.mean(axis=0)
        yaw_m   = math.degrees(math.atan2(d_mean[0], -d_mean[2]))
        pitch_m = math.degrees(math.atan2(d_mean[1], math.sqrt(d_mean[0]**2 + d_mean[2]**2)))
        z_mean  = float(orig[:, 2].mean())

        # Iris-position diagnostics — match samples by target fraction
        all_s = [s for s in all_samples_raw if s["tx"] == tx and s["ty"] == ty]
        if all_s:
            icy_l   = float(np.mean([s.get("iris_cy_l", float("nan")) for s in all_s]))
            mcy_l   = float(np.nanmean([s.get("mp_cy_l", float("nan")) for s in all_s]))
            spitch_l = float(np.mean([s.get("sp_pitch_l", float("nan")) for s in all_s]))
        else:
            icy_l = mcy_l = spitch_l = float("nan")
        print(f"  tx={tx:.2f},ty={ty:.2f}:  {yaw_m:>7.2f}°  {pitch_m:>7.2f}°  Z={z_mean:.0f}mm  "
              f"  icy={icy_l:>6.1f}  mcy={mcy_l:>6.1f}  sp={spitch_l:>7.2f}°")
    print()

    # ── Calibration quality gate ──────────────────────────────────────────
    # Compute eye-relative pitch span from sp_pitch_l (sphere-model angle).
    # When the user moves their head instead of their eyes, head pose
    # compensates for the iris movement → sp_pitch barely changes across
    # targets → screen solver gets near-parallel rays → output collapses.
    by_target_sp: dict = {}
    for s in all_samples_raw:
        key = (s["tx"], s["ty"])
        v = s.get("sp_pitch_l")
        if v is not None and not math.isnan(float(v)):
            by_target_sp.setdefault(key, []).append(float(v))

    target_mean_pitches = [float(np.mean(v)) for v in by_target_sp.values() if v]
    pitch_span = (max(target_mean_pitches) - min(target_mean_pitches)
                  if len(target_mean_pitches) >= 2 else 0.0)

    # Horizontal span from camera-space yaw (more tolerant — head movement counts here)
    by_target_yaw: dict = {}
    for k, (ttx, tty) in enumerate(all_targets_frac):
        key = (ttx, tty)
        d = all_optical_rays[k]
        by_target_yaw.setdefault(key, []).append(
            math.degrees(math.atan2(d[0], -d[2])))

    target_mean_yaws = [float(np.mean(v)) for v in by_target_yaw.values()]
    yaw_span = (max(target_mean_yaws) - min(target_mean_yaws)
                if len(target_mean_yaws) >= 2 else 0.0)

    min_pitch_span = getattr(config, 'CALIB_MIN_PITCH_SPAN_DEG', 10.0)
    min_yaw_span   = getattr(config, 'CALIB_MIN_YAW_SPAN_DEG',   12.0)
    print(f"[Calib Quality] Eye pitch span: {pitch_span:.1f}°  (need ≥{min_pitch_span}°)")
    print(f"[Calib Quality] Yaw span:       {yaw_span:.1f}°  (need ≥{min_yaw_span}°)")

    if pitch_span < min_pitch_span or yaw_span < min_yaw_span:
        warn = np.zeros((H, W, 3), np.uint8)
        warn[:] = (30, 0, 0)
        bad_pitch = pitch_span < min_pitch_span
        bad_yaw   = yaw_span   < min_yaw_span
        msgs = [
            "Calibration quality too low — please redo.",
            "",
            f"Eye pitch span : {pitch_span:.1f}°  (need >= {min_pitch_span:.0f}°)"
            + ("  <<<" if bad_pitch else ""),
            f"Yaw span       : {yaw_span:.1f}°  (need >= {min_yaw_span:.0f}°)"
            + ("  <<<" if bad_yaw else ""),
            "",
            "KEEP YOUR HEAD STILL.",
            "Move only your EYES to follow the dot.",
            "",
            "Press any key to exit and recalibrate.",
        ]
        y0 = max(40, H // 2 - len(msgs) * 22)
        for i, msg in enumerate(msgs):
            clr = (80, 80, 255) if msg.endswith("<<<") else (180, 200, 255)
            cv2.putText(warn, msg, (W//2 - 340, y0 + i*42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr, 2)
        cv2.imshow(win_name, warn)
        cv2.waitKey(0)
        cv2.destroyWindow(win_name)
        return None

    _save_calib_jsonl(all_samples_raw, W, H)

    print(f"[Calibrate] Running direct solver on {len(targets_arr)} rays...")
    dr = direct_solve(ray_origins, optical_rays, targets_arr)
    if dr.success:
        cv2.destroyWindow(win_name)
        return ScreenPlane.from_direct_solve(dr.P_TL, dr.e_x, dr.e_y,
                                              screen_w_px=W, screen_h_px=H)
    print("[Calibrate] Direct solver failed — using affine mapper (screen-in-front assumption)")

    mapper = AffineGazeMapper.fit(optical_rays, targets_arr,
                                   screen_w_px=W, screen_h_px=H)
    cv2.destroyWindow(win_name)
    return mapper


# ── Mini-recalibration (3-point, warm start) ──────────────────────────

def run_mini_recalibration(est, cam, W: int, H: int,
                            current_plane: ScreenPlane,
                            win_name: str = "GazeTracker v12 — Recalibration",
                            dz_mm: "float | None" = None,
                            logger: "logging.Logger | None" = None) -> "ScreenPlane | None":
    """Quick 3-point recalibration: re-fit kappa while holding screen geometry fixed.

    Uses TL, center, BR targets to maximise angular coverage.
    Returns updated ScreenPlane or current_plane on failure.
    """
    margin = config.CALIB_MARGIN
    mini_targets = np.array([
        [margin,      margin      ],  # TL
        [0.5,         0.5         ],  # center
        [1.0-margin,  1.0-margin  ],  # BR
    ], dtype=np.float64)

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    all_ray_origins  = []
    all_optical_rays = []
    all_targets_frac = []

    for tx, ty in mini_targets:
        samples = _capture_target(est, cam, W, H, win_name, tx, ty)
        if samples is None:
            cv2.destroyWindow(win_name)
            return current_plane
        for s in samples:
            for ray in [s["left"], s["right"]]:
                all_ray_origins.append(ray.origin)
                all_optical_rays.append(ray.direction)
                all_targets_frac.append([s["tx"], s["ty"]])

    ray_origins  = np.array(all_ray_origins,  dtype=np.float64)
    optical_rays = np.array(all_optical_rays, dtype=np.float64)
    targets_arr  = np.array(all_targets_frac, dtype=np.float64)

    dr = direct_solve(ray_origins, optical_rays, targets_arr)
    if dr.success:
        msg = (f"[MiniRecal] Direct H={dr.H_mm:.0f}mm tilt={dr.tilt_deg:.1f}°"
               f"  cond={dr.condition_number:.1e}")
        if logger:
            logger.info(msg)
        else:
            print(msg)
        cv2.destroyWindow(win_name)
        return ScreenPlane.from_direct_solve(dr.P_TL, dr.e_x, dr.e_y,
                                              screen_w_px=W, screen_h_px=H)

    msg = "[MiniRecal] Direct solver failed — using affine mapper"
    if logger:
        logger.info(msg)
    else:
        print(msg)
    mapper = AffineGazeMapper.fit(optical_rays, targets_arr,
                                   screen_w_px=W, screen_h_px=H)
    cv2.destroyWindow(win_name)
    return mapper
