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
    from .geometry import GazeRay, screen_plane_from_physical, ray_to_screen_frac
    from .screen_solver import solve as direct_solve
except ImportError:
    import config
    from screen import ScreenPlane, AffineGazeMapper
    from geometry import GazeRay, screen_plane_from_physical, ray_to_screen_frac
    from screen_solver import solve as direct_solve


# ── Calibration JSONL export (for eval_gaze.py LOO evaluation) ───────

def _save_calib_jsonl(all_samples_raw: list, screen_w: int, screen_h: int,
                      kappa_yaw: float = None, kappa_pitch: float = None) -> None:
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
        if kappa_yaw is not None:
            session_rec["kappa_yaw_deg"]   = kappa_yaw
            session_rec["kappa_pitch_deg"] = kappa_pitch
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
                "sp_yaw_l":   s.get("sp_yaw_l"),
                "sp_pitch_l": s.get("sp_pitch_l"),
                "sp_yaw_r":   s.get("sp_yaw_r"),
                "sp_pitch_r": s.get("sp_pitch_r"),
                "iris_cx_l": s.get("iris_cx_l"),
                "iris_cy_l": s.get("iris_cy_l"),
                "iris_cx_r": s.get("iris_cx_r"),
                "iris_cy_r": s.get("iris_cy_r"),
                "C_eye_l_mm": s["C_eye_l_mm"].tolist() if s.get("C_eye_l_mm") is not None else None,
                "C_eye_r_mm": s["C_eye_r_mm"].tolist() if s.get("C_eye_r_mm") is not None else None,
                "R_head": s["R_head"].tolist() if s.get("R_head") is not None else None,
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
                    "iris_cx_l": dbg.iris_cx_l,
                    "iris_cy_l": dbg.iris_cy_l,
                    "iris_cx_r": dbg.iris_cx_r,
                    "iris_cy_r": dbg.iris_cy_r,
                    "mp_cy_l": dbg.iris_dbg_l.get("mp_iris_cy", float("nan")),
                    "mp_cy_r": dbg.iris_dbg_r.get("mp_iris_cy", float("nan")),
                    "sp_yaw_l":   dbg.sphere_yaw_l,
                    "sp_pitch_l": dbg.sphere_pitch_l,
                    "sp_yaw_r":   dbg.sphere_yaw_r,
                    "sp_pitch_r": dbg.sphere_pitch_r,
                    "C_eye_l_mm": dbg.C_eye_l_mm.copy() if dbg.C_eye_l_mm is not None else None,
                    "C_eye_r_mm": dbg.C_eye_r_mm.copy() if dbg.C_eye_r_mm is not None else None,
                    "R_head":     dbg.R_head.copy()     if dbg.R_head     is not None else None,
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


# ── Kappa estimation from fixation data ──────────────────────────────

def _estimate_kappa(all_samples_raw: list,
                    P_TL: np.ndarray, e_x: np.ndarray, e_y: np.ndarray,
                    kappa_clip_deg: float = 15.0) -> tuple:
    """Estimate personal kappa (optical→visual axis offset) from calibration samples.

    For each sample we know:
      - The fixation target location in 3-D camera space (from physical screen geometry)
      - The sphere-model head-local angles (sp_yaw_l, sp_pitch_l)
      - The eye centre (C_eye_l_mm) and head rotation (R_head)

    kappa_yaw   = true_yaw_local   − sphere_yaw_l   (averaged over all samples)
    kappa_pitch = true_pitch_local − sphere_pitch_l

    Returns (kappa_yaw_deg, kappa_pitch_deg).  Falls back to (0, 0) if no valid samples.
    """
    kappas_yaw:   list[float] = []
    kappas_pitch: list[float] = []

    # Per-target accumulators for diagnostics
    by_target_ky:  dict = {}
    by_target_kp:  dict = {}
    by_eye_ky:     dict = {'L': [], 'R': []}
    by_eye_kp:     dict = {'L': [], 'R': []}

    for s in all_samples_raw:
        tx = s['tx']; ty = s['ty']
        target_3d = P_TL + tx * e_x + ty * e_y
        tkey = (round(tx, 3), round(ty, 3))

        for eye_tag, c_key, yaw_key, pitch_key in [
            ('L', 'C_eye_l_mm', 'sp_yaw_l',   'sp_pitch_l'),
            ('R', 'C_eye_r_mm', 'sp_yaw_r',   'sp_pitch_r'),
        ]:
            C_eye   = s.get(c_key)
            sp_yaw  = s.get(yaw_key)
            sp_pitch= s.get(pitch_key)
            R_head  = s.get('R_head')

            if C_eye is None or R_head is None:
                continue
            if sp_yaw is None or math.isnan(float(sp_yaw)):
                continue
            if sp_pitch is None or math.isnan(float(sp_pitch)):
                continue

            true_gaze_cam = target_3d - C_eye
            norm = float(np.linalg.norm(true_gaze_cam))
            if norm < 1e-9:
                continue
            true_gaze_cam = true_gaze_cam / norm

            true_gaze_local = R_head.T @ true_gaze_cam
            true_yaw   = math.degrees(math.atan2(
                float(true_gaze_local[0]), float(-true_gaze_local[2])))
            true_pitch = math.degrees(math.atan2(
                float(true_gaze_local[1]),
                math.sqrt(float(true_gaze_local[0])**2 + float(true_gaze_local[2])**2)))

            ky = true_yaw   - float(sp_yaw)
            kp = true_pitch - float(sp_pitch)

            if abs(ky) > kappa_clip_deg or abs(kp) > kappa_clip_deg:
                continue

            kappas_yaw.append(ky)
            kappas_pitch.append(kp)
            by_target_ky.setdefault(tkey, []).append(ky)
            by_target_kp.setdefault(tkey, []).append(kp)
            by_eye_ky[eye_tag].append(ky)
            by_eye_kp[eye_tag].append(kp)

    n = len(kappas_yaw)
    if n == 0:
        print("[Kappa] WARNING: no valid samples — using kappa=(0,0)")
        return 0.0, 0.0

    kappa_yaw   = float(np.median(kappas_yaw))
    kappa_pitch = float(np.median(kappas_pitch))
    std_yaw     = float(np.std(kappas_yaw))
    std_pitch   = float(np.std(kappas_pitch))

    print(f"\n[Kappa] Estimated from {n} samples:")
    print(f"  kappa_yaw   = {kappa_yaw:+.2f} deg  (std={std_yaw:.2f})")
    print(f"  kappa_pitch = {kappa_pitch:+.2f} deg  (std={std_pitch:.2f})")

    if std_yaw > 5.0:
        print(f"  WARNING: kappa_yaw std={std_yaw:.1f} deg > 5 deg — "
              f"sphere model may not be tracking horizontal eye movement")
    if std_pitch > 5.0:
        print(f"  WARNING: kappa_pitch std={std_pitch:.1f} deg > 5 deg — "
              f"sphere model may not be tracking vertical eye movement")

    # Per-eye comparison
    for tag in ('L', 'R'):
        ky_e = by_eye_ky[tag]; kp_e = by_eye_kp[tag]
        if ky_e:
            print(f"  Eye {tag}: kappa_yaw={np.median(ky_e):+.2f}  "
                  f"kappa_pitch={np.median(kp_e):+.2f}  (n={len(ky_e)})")

    # Per-target summary (detect systematic trend = sphere not following eye)
    print(f"  Per-target kappa_yaw  (should be ~constant):")
    for tkey in sorted(by_target_ky):
        vals = by_target_ky[tkey]
        print(f"    tx={tkey[0]:.2f},ty={tkey[1]:.2f}: "
              f"{np.mean(vals):+.2f} ± {np.std(vals):.2f} deg")
    print()

    return kappa_yaw, kappa_pitch


# ── Interactive screen geometry setup ────────────────────────────────

_ASPECT_PRESETS = [(16, 9), (16, 10), (21, 9), (4, 3), (3, 2)]
_ASPECT_LABELS  = ["16:9 widescreen", "16:10 WUXGA", "21:9 ultrawide",
                   "4:3 classic",     "3:2 surface" ]


def run_screen_setup(cam, W: int, H: int, win_name: str, est=None) -> "tuple | None":
    """Fullscreen interactive panel for setting physical monitor parameters.

    Shows dimmed camera feed as background so the user can see themselves.
    If est is provided, a live gaze dot is projected using the current screen
    parameters so the user can verify placement before confirming.
    Arrow keys (or w/s) adjust the selected parameter; Tab/arrows cycle.

    Returns (diag_inch, asp_w, asp_h, bezel_mm, depth_mm) or None if cancelled.
    """
    # Load defaults from config (user can override at runtime)
    _d = getattr(config, 'SCREEN_DIAGONAL_INCH', None)
    diag_inch = float(_d) if _d is not None else 24.0
    bezel_mm  = float(getattr(config, 'CAMERA_BEZEL_MM', 15.0))
    depth_mm  = float(getattr(config, 'CAMERA_DEPTH_MM',  8.0))
    asp_w     = int(getattr(config, 'SCREEN_ASPECT_W',   16))
    asp_h     = int(getattr(config, 'SCREEN_ASPECT_H',    9))

    aspect_idx = 0
    for i, (aw, ah) in enumerate(_ASPECT_PRESETS):
        if aw == asp_w and ah == asp_h:
            aspect_idx = i; break

    param_idx = 0   # which row is selected
    N_PARAMS   = 4

    while True:
        frame = cam.read()
        if frame is None:
            cv2.waitKey(10)
            continue

        # Dimmed camera feed as background
        canvas = cv2.resize(frame, (W, H))
        canvas = (canvas.astype(np.float32) * 0.35).astype(np.uint8)

        # Compute screen size for current settings
        a_w, a_h = _ASPECT_PRESETS[aspect_idx]
        sc   = diag_inch * 25.4 / math.sqrt(a_w ** 2 + a_h ** 2)
        Wm   = sc * a_w
        Hm   = sc * a_h

        # Panel geometry
        PW, PH = 520, 360
        px = (W - PW) // 2
        py = (H - PH) // 2

        # Panel background + border
        cv2.rectangle(canvas, (px, py), (px + PW, py + PH), (18, 26, 18), -1)
        cv2.rectangle(canvas, (px - 2, py - 2), (px + PW + 2, py + PH + 2),
                      (80, 160, 80), 2)

        # Title bar
        cv2.rectangle(canvas, (px, py), (px + PW, py + 52), (30, 50, 30), -1)
        cv2.putText(canvas, "MONITOR SETUP",
                    (px + 148, py + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (160, 220, 160), 2)

        param_names  = ["Diagonal", "Aspect ratio", "Bezel (camera to screen top)", "Depth (camera protrusion)"]
        param_values = [
            f"{diag_inch:.1f}\"",
            f"{a_w}:{a_h}   ({_ASPECT_LABELS[aspect_idx]})",
            f"{bezel_mm:.0f} mm",
            f"{depth_mm:.0f} mm",
        ]

        for i in range(N_PARAMS):
            y0 = py + 72 + i * 56
            sel = (i == param_idx)
            if sel:
                cv2.rectangle(canvas, (px + 6, y0 - 22), (px + PW - 6, y0 + 24),
                              (28, 48, 28), -1)
                cv2.putText(canvas, ">", (px + 14, y0 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 220, 80), 2)
            name_clr = (80, 220, 80) if sel else (110, 140, 110)
            val_clr  = (200, 240, 200) if sel else (160, 180, 160)
            cv2.putText(canvas, param_names[i],
                        (px + 36, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, name_clr, 1)
            cv2.putText(canvas, param_values[i],
                        (px + 264, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, val_clr, 2 if sel else 1)

        # Computed dimensions
        sep_y = py + PH - 80
        cv2.line(canvas, (px + 8, sep_y), (px + PW - 8, sep_y), (50, 80, 50), 1)
        cv2.putText(canvas,
                    f"Screen: {Wm:.0f} x {Hm:.0f} mm"
                    f"  ({Wm / 25.4:.1f}\" x {Hm / 25.4:.1f}\")",
                    (px + 28, sep_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 190, 120), 1)

        # Key hints
        cv2.line(canvas, (px + 8, py + PH - 36), (px + PW - 8, py + PH - 36),
                 (40, 60, 40), 1)
        cv2.putText(canvas,
                    "Up/Down (or W/S): adjust   Tab/Arrows: select   Enter: OK   Esc: cancel",
                    (px + 12, py + PH - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 120, 90), 1)

        # Measurement hints (outside panel)
        cv2.putText(canvas,
                    "Bezel: camera lens -> top edge of active screen area (mm)",
                    (px, py + PH + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 110, 70), 1)
        cv2.putText(canvas,
                    "Depth: how far camera sticks out in front of screen surface (mm)",
                    (px, py + PH + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (70, 110, 70), 1)

        # Screen border: thin corner brackets show the active-area boundary.
        # In fullscreen the window IS the screen, so these mark screen edges.
        _br = 30  # bracket arm length px
        for _bx, _by, _dxs, _dys in [
            (0, 0,   [1, 0], [0, 1]),
            (W-1, 0, [-1,0], [0, 1]),
            (W-1, H-1, [-1,0], [0,-1]),
            (0, H-1, [1, 0], [0,-1]),
        ]:
            cv2.line(canvas, (_bx, _by), (_bx + _dxs[0]*_br, _by + _dxs[1]*_br), (60,130,60), 2)
            cv2.line(canvas, (_bx, _by), (_bx + _dys[0]*_br, _by + _dys[1]*_br), (60,130,60), 2)

        # Live gaze preview: project current gaze onto screen and draw a dot.
        # This lets the user verify that "looking at screen center" actually lands
        # near the center dot, and adjust bezel/depth if not.
        if est is not None:
            _feat, _blink, _dbg = est.process(frame)
            if _feat is not None and not _blink and _dbg is not None:
                _P_TL, _e_x, _e_y, _Wm, _Hm = screen_plane_from_physical(
                    diag_inch, a_w, a_h, bezel_mm, depth_mm)
                _ex_n = _e_x / (_Wm + 1e-9)
                _ey_n = _e_y / (_Hm + 1e-9)
                _n_cur = np.cross(_ex_n, _ey_n)
                _n_cur = _n_cur / (np.linalg.norm(_n_cur) + 1e-9)
                _hits = []
                for _ray in [_dbg.gaze_rays.left, _dbg.gaze_rays.right]:
                    _frac = ray_to_screen_frac(
                        _ray.origin, _ray.direction, _P_TL, _e_x, _e_y, _n_cur)
                    if _frac is not None:
                        _hits.append(_frac)
                if _hits:
                    _tx = sum(h[0] for h in _hits) / len(_hits)
                    _ty = sum(h[1] for h in _hits) / len(_hits)
                    _gx = int(np.clip(_tx * W, 0, W - 1))
                    _gy = int(np.clip(_ty * H, 0, H - 1))
                    _on_screen = 0.0 <= _tx <= 1.0 and 0.0 <= _ty <= 1.0
                    _dot_clr = (0, 220, 255) if _on_screen else (0, 80, 200)
                    cv2.circle(canvas, (_gx, _gy), 22, _dot_clr, 2)
                    cv2.circle(canvas, (_gx, _gy), 5,  _dot_clr, -1)
                    if _on_screen:
                        _status = f"Gaze on screen  ({_tx:.2f}, {_ty:.2f})"
                    elif _ty < 0:
                        _status = "Gaze ABOVE screen — increase Bezel (row 3)"
                    elif _ty > 1:
                        _status = "Gaze BELOW screen — decrease Bezel (row 3)"
                    else:
                        _status = f"Gaze outside  tx={_tx:.2f} ty={_ty:.2f}"
                    cv2.putText(canvas, _status, (20, H - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, _dot_clr, 1)
                else:
                    cv2.putText(canvas, "Gaze ray missed screen plane",
                                (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (60, 60, 180), 1)
            else:
                cv2.putText(canvas, "No face detected — look at camera",
                            (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (80, 80, 80), 1)

        cv2.imshow(win_name, canvas)
        key = cv2.waitKeyEx(30)
        if key == -1:
            continue

        k = key & 0xFF

        if k == 27:    # Esc — cancel calibration
            return None
        elif k == 13:  # Enter — confirm and proceed
            return diag_inch, a_w, a_h, bezel_mm, depth_mm
        elif k == 9 or key == 2555904:                     # Tab / Right arrow
            param_idx = (param_idx + 1) % N_PARAMS
        elif key == 2424832:                               # Left arrow
            param_idx = (param_idx - 1) % N_PARAMS
        elif key == 2490368 or k == ord('w'):              # Up arrow / w
            if param_idx == 0:   diag_inch  = max(10.0, diag_inch  + 0.5)
            elif param_idx == 1: aspect_idx = (aspect_idx + 1) % len(_ASPECT_PRESETS)
            elif param_idx == 2: bezel_mm   = max(0.0,  bezel_mm   + 1.0)
            elif param_idx == 3: depth_mm   = max(0.0,  depth_mm   + 1.0)
        elif key == 2621440 or k == ord('s'):              # Down arrow / s
            if param_idx == 0:   diag_inch  = max(10.0, diag_inch  - 0.5)
            elif param_idx == 1: aspect_idx = (aspect_idx - 1) % len(_ASPECT_PRESETS)
            elif param_idx == 2: bezel_mm   = max(0.0,  bezel_mm   - 1.0)
            elif param_idx == 3: depth_mm   = max(0.0,  depth_mm   - 1.0)
        elif k == ord('1'): param_idx = 0
        elif k == ord('2'): param_idx = 1
        elif k == ord('3'): param_idx = 2
        elif k == ord('4'): param_idx = 3


# ── Full 9-point calibration session ─────────────────────────────────

def run_calibration(est, cam, W: int, H: int,
                     win_name: str = "GazeTracker v12 — Calibration",
                     dz_mm: "float | None" = None) -> "ScreenPlane | None":
    """Run 9-point cursor-follow calibration and return a fitted ScreenPlane.

    Phase 1: run_screen_setup() — user sets monitor specs interactively.
    Phase 2: wait_for_face() — head pose settle.
    Phase 3: 9-point data collection.
    Phase 4: _estimate_kappa() from physical screen geometry.

    Returns ScreenPlane or None if calibration was aborted.
    """
    targets_frac = build_grid_fracs()
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # ── Phase 1: interactive screen setup ─────────────────────────────
    setup = run_screen_setup(cam, W, H, win_name, est=est)
    if setup is None:
        cv2.destroyWindow(win_name)
        return None
    diag_inch, asp_w, asp_h, bezel_mm, depth_mm = setup
    P_TL_phys, e_x_phys, e_y_phys, W_mm_phys, H_mm_phys = screen_plane_from_physical(
        diag_inch, asp_w, asp_h, bezel_mm, depth_mm)
    print(f"[Calibrate] Screen: {W_mm_phys:.0f}x{H_mm_phys:.0f} mm  "
          f"diagonal={diag_inch}\"  bezel={bezel_mm:.0f}mm  depth={depth_mm:.0f}mm")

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
    print(f"  {'Target':18s}  {'yaw':>7s}  {'pitch':>7s}  {'Z_mm':>7s}"
          f"  {'icx_L':>6s}  {'icy_L':>6s}  {'sp_yaw_L':>9s}  {'sp_pit_L':>9s}")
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
            icx_l    = float(np.mean([s.get("iris_cx_l", float("nan")) for s in all_s]))
            icy_l    = float(np.mean([s.get("iris_cy_l", float("nan")) for s in all_s]))
            syaw_l   = float(np.mean([s.get("sp_yaw_l",   float("nan")) for s in all_s]))
            spitch_l = float(np.mean([s.get("sp_pitch_l", float("nan")) for s in all_s]))
        else:
            icx_l = icy_l = syaw_l = spitch_l = float("nan")
        print(f"  tx={tx:.2f},ty={ty:.2f}:  {yaw_m:>7.2f}  {pitch_m:>7.2f}  Z={z_mean:.0f}"
              f"  icx={icx_l:>5.1f}  icy={icy_l:>5.1f}  spy={syaw_l:>7.2f}  spp={spitch_l:>7.2f}")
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

    # ── Phase 4: kappa estimation + build ScreenPlane ─────────────────
    kappa_yaw_est, kappa_pitch_est = _estimate_kappa(
        all_samples_raw, P_TL_phys, e_x_phys, e_y_phys)

    _save_calib_jsonl(all_samples_raw, W, H, kappa_yaw_est, kappa_pitch_est)
    est.set_kappa(kappa_yaw_est, kappa_pitch_est)
    cv2.destroyWindow(win_name)
    return ScreenPlane.from_direct_solve(P_TL_phys, e_x_phys, e_y_phys,
                                          screen_w_px=W, screen_h_px=H)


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
    all_samples_raw  = []

    for tx, ty in mini_targets:
        samples = _capture_target(est, cam, W, H, win_name, tx, ty)
        if samples is None:
            cv2.destroyWindow(win_name)
            return current_plane
        for s in samples:
            all_samples_raw.append(s)
            for ray in [s["left"], s["right"]]:
                all_ray_origins.append(ray.origin)
                all_optical_rays.append(ray.direction)
                all_targets_frac.append([s["tx"], s["ty"]])

    ray_origins  = np.array(all_ray_origins,  dtype=np.float64)
    optical_rays = np.array(all_optical_rays, dtype=np.float64)
    targets_arr  = np.array(all_targets_frac, dtype=np.float64)

    # Re-estimate kappa using the existing screen plane geometry.
    # current_plane already holds P_TL / e_x / e_y from the original calibration.
    new_ky, new_kp = _estimate_kappa(
        all_samples_raw, current_plane.P_TL, current_plane.e_x, current_plane.e_y)
    msg = (f"[MiniRecal] kappa_yaw={new_ky:+.2f} deg  "
           f"kappa_pitch={new_kp:+.2f} deg")
    if logger: logger.info(msg)
    else: print(msg)
    est.set_kappa(new_ky, new_kp)
    cv2.destroyWindow(win_name)
    return current_plane  # geometry unchanged

    # (legacy direct-solver path — kept for reference only, not reached)
    dr = direct_solve(ray_origins, optical_rays, targets_arr)
    if dr.success:
        msg = (f"[MiniRecal] Direct H={dr.H_mm:.0f}mm tilt={dr.tilt_deg:.1f} deg"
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
