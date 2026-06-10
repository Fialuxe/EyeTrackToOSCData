# =============================================================================
# file    : calibrate.py
# role    : Screen config (persistent JSON) and kappa + r_eye + IOD calibration.
#
# v15 vs v14:
#   - F4: iod_mm added as 4th joint-optimisation variable (bounds 75-105 mm)
#     Samples store Z_sources + yaw/pitch so Z_iod can be recomputed per step.
#   - kappa.json bumped to version 3 (adds iod_mm field; v2 falls back to config.IOD_MM)
#   - Config dir: ~/.gaze_v15/
# =============================================================================
"""GazeTracker v15 — calibrate.py"""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from . import config
    from .geometry import screen_plane_from_physical, ray_to_screen_frac, fuse_depth
    from .screen   import ScreenPlane
except ImportError:
    import config
    from geometry import screen_plane_from_physical, ray_to_screen_frac, fuse_depth
    from screen   import ScreenPlane


_CONFIG_DIR  = Path.home() / ".gaze_v15"
_SCREEN_JSON = _CONFIG_DIR / "screen.json"
_KAPPA_JSON  = _CONFIG_DIR / "kappa.json"


# ── Screen config persistence ─────────────────────────────────────────

def load_screen_config():
    if not _SCREEN_JSON.exists():
        return None
    try:
        d = json.loads(_SCREEN_JSON.read_text())
        return (float(d["diagonal_inch"]),
                int(d["asp_w"]), int(d["asp_h"]),
                float(d["bezel_mm"]), float(d["depth_mm"]))
    except Exception:
        return None


def save_screen_config(diagonal_inch, asp_w, asp_h, bezel_mm, depth_mm):
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _SCREEN_JSON.write_text(json.dumps({
        "diagonal_inch": diagonal_inch,
        "asp_w": asp_w, "asp_h": asp_h,
        "bezel_mm": bezel_mm, "depth_mm": depth_mm,
    }, indent=2))
    print(f"[Setup] Screen config saved to {_SCREEN_JSON}")


# ── Kappa persistence (version 3) ────────────────────────────────────

def load_kappa() -> dict | None:
    """Return dict with kappa_yaw_l/r, kappa_pitch_l/r, r_eye_mm, iod_mm or None."""
    if not _KAPPA_JSON.exists():
        return None
    try:
        d = json.loads(_KAPPA_JSON.read_text())
        if d.get("version") == 3:
            return {
                "r_eye_mm":      float(d["r_eye_mm"]),
                "kappa_yaw_l":   float(d["kappa_yaw_l"]),
                "kappa_pitch_l": float(d["kappa_pitch_l"]),
                "kappa_yaw_r":   float(d["kappa_yaw_r"]),
                "kappa_pitch_r": float(d["kappa_pitch_r"]),
                "iod_mm":        float(d["iod_mm"]),
            }
        if d.get("version") == 2:
            return {
                "r_eye_mm":      float(d["r_eye_mm"]),
                "kappa_yaw_l":   float(d["kappa_yaw_l"]),
                "kappa_pitch_l": float(d["kappa_pitch_l"]),
                "kappa_yaw_r":   float(d["kappa_yaw_r"]),
                "kappa_pitch_r": float(d["kappa_pitch_r"]),
                "iod_mm":        config.IOD_MM,
            }
        # v1 fallback: symmetric kappa
        ky = float(d["kappa_yaw_deg"])
        kp = float(d["kappa_pitch_deg"])
        return {
            "r_eye_mm":      config.R_EYE_MM,
            "kappa_yaw_l":   ky, "kappa_pitch_l": kp,
            "kappa_yaw_r":   ky, "kappa_pitch_r": kp,
            "iod_mm":        config.IOD_MM,
        }
    except Exception:
        return None


def save_kappa(r_eye_mm: float,
               kappa_yaw_l: float, kappa_pitch_l: float,
               kappa_yaw_r: float, kappa_pitch_r: float,
               iod_mm: float = None):
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _iod = iod_mm if iod_mm is not None else config.IOD_MM
    _KAPPA_JSON.write_text(json.dumps({
        "version":       3,
        "r_eye_mm":      r_eye_mm,
        "kappa_yaw_l":   kappa_yaw_l,
        "kappa_pitch_l": kappa_pitch_l,
        "kappa_yaw_r":   kappa_yaw_r,
        "kappa_pitch_r": kappa_pitch_r,
        "iod_mm":        _iod,
    }, indent=2))
    print(f"[Calib] kappa saved: "
          f"L=({kappa_yaw_l:+.2f}°, {kappa_pitch_l:+.2f}°)  "
          f"R=({kappa_yaw_r:+.2f}°, {kappa_pitch_r:+.2f}°)  "
          f"r_eye={r_eye_mm:.1f}mm  iod={_iod:.1f}mm  → {_KAPPA_JSON}")


# ── Interactive screen setup ──────────────────────────────────────────

_ASPECT_PRESETS = [(16, 9), (16, 10), (21, 9), (4, 3), (3, 2)]
_ASPECT_LABELS  = ["16:9 (widescreen)", "16:10 (WUXGA)", "21:9 (ultrawide)",
                    "4:3 (classic)", "3:2 (Surface)"]


def run_screen_setup(cam, W: int, H: int) -> tuple | None:
    """Fullscreen interactive panel to set physical monitor parameters once."""
    params  = list(load_screen_config() or
                   (config.SCREEN_DIAGONAL_INCH, config.SCREEN_ASPECT_W,
                    config.SCREEN_ASPECT_H, config.CAMERA_BEZEL_MM, config.CAMERA_DEPTH_MM))
    diag    = float(params[0])
    asp_idx = next((i for i, (w, h) in enumerate(_ASPECT_PRESETS)
                    if w == params[1] and h == params[2]), 0)
    bezel   = float(params[3])
    depth   = float(params[4])

    row  = 0
    rows = ["Diagonal (inch)", "Aspect ratio", "Bezel (mm)", "Depth (mm)"]

    WIN = "GazeTracker v15 — Screen Setup"
    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        frame  = cam.read()
        if frame is None:
            cv2.waitKey(1); continue
        canvas = cv2.resize(frame, (W, H))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
        canvas = cv2.addWeighted(canvas, 0.35, overlay, 0.65, 0)

        a_w, a_h = _ASPECT_PRESETS[asp_idx]
        vals = [f"{diag:.1f}\"", _ASPECT_LABELS[asp_idx],
                f"{bezel:.0f} mm", f"{depth:.0f} mm"]

        px, py, PH = W // 2 - 220, H // 2 - 120, 40
        cv2.putText(canvas, "Screen Setup  (one-time — saved for future sessions)",
                    (px, py - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 230, 180), 1)
        for i, (lbl, val) in enumerate(zip(rows, vals)):
            color  = (50, 220, 50) if i == row else (140, 140, 140)
            prefix = "> " if i == row else "  "
            cv2.putText(canvas, f"{prefix}{lbl}: {val}",
                        (px, py + i * PH), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

        scale_v = diag * 25.4 / math.sqrt(a_w**2 + a_h**2)
        W_mm = scale_v * a_w; H_mm = scale_v * a_h
        cv2.putText(canvas, f"Computed screen: {W_mm:.0f} x {H_mm:.0f} mm",
                    (px, py + 4 * PH + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 180, 100), 1)
        cv2.putText(canvas, "Up/Down: adjust   Tab: next row   Enter: confirm   Esc: cancel",
                    (px, py + 4 * PH + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(16) & 0xFF

        if key == 27:
            cv2.destroyWindow(WIN); return None
        elif key == 13:
            break
        elif key == 9:
            row = (row + 1) % len(rows)
        elif key in (82, ord('w')):
            if row == 0: diag    = max(10.0, diag + 0.5)
            elif row == 1: asp_idx = (asp_idx + 1) % len(_ASPECT_PRESETS)
            elif row == 2: bezel  = max(0.0, bezel + 1.0)
            elif row == 3: depth  = max(0.0, depth + 1.0)
        elif key in (84, ord('s')):
            if row == 0: diag    = max(10.0, diag - 0.5)
            elif row == 1: asp_idx = (asp_idx - 1) % len(_ASPECT_PRESETS)
            elif row == 2: bezel  = max(0.0, bezel - 1.0)
            elif row == 3: depth  = max(0.0, depth - 1.0)

    cv2.destroyWindow(WIN)
    a_w, a_h = _ASPECT_PRESETS[asp_idx]
    save_screen_config(diag, a_w, a_h, bezel, depth)
    return diag, a_w, a_h, bezel, depth


# ── Joint kappa + r_eye + iod optimisation ───────────────────────────

def _estimate_params_joint(samples: list,
                            P_TL: np.ndarray,
                            e_x: np.ndarray,
                            e_y: np.ndarray) -> dict | None:
    """Jointly optimise [r_eye_mm, kappa_yaw, kappa_pitch, iod_mm] per eye with L-BFGS-B.

    Objective: Σ_i || project_to_screen(r_eye, ky, kp, iod_mm) − target_frac ||²

    F4: iod_mm is a 4th free variable; Z_mm is recomputed each residual step
    using fuse_depth() with updated Z_iod, so the depth estimate reflects the
    trial IOD rather than the population mean config.IOD_MM.

    Returns dict with r_eye_mm, kappa_yaw_l/r, kappa_pitch_l/r, iod_mm or None.
    """
    from scipy.optimize import minimize

    try:
        from .geometry import iris_sphere_gaze, apply_kappa, ray_to_screen_frac, fuse_depth
    except ImportError:
        from geometry import iris_sphere_gaze, apply_kappa, ray_to_screen_frac, fuse_depth

    n_dir = np.cross(e_x / np.linalg.norm(e_x), e_y / np.linalg.norm(e_y))
    n_dir /= np.linalg.norm(n_dir)

    def _residual(params, eye_samples):
        r_eye   = float(params[0])
        ky      = float(params[1])
        kp      = float(params[2])
        iod_mm  = float(params[3])

        total = 0.0
        for s in eye_samples:
            # F4: recompute Z_iod with trial iod_mm, then full fuse_depth
            cos_yaw_s = max(abs(math.cos(math.radians(s["yaw_deg"]))), 0.20)
            Z_iod_new = s["focal"] * iod_mm * cos_yaw_s / s["iod_px"]
            zs = s["Z_sources"]
            Z_mm_adj = fuse_depth(
                Z_iod_new,
                zs["face"],
                zs["iris_l"],
                zs["iris_r"],
                yaw_deg=s["yaw_deg"],
                nose_z=zs.get("nose"),
                pitch_deg=s["pitch_deg"],
            )

            res = iris_sphere_gaze(
                s["iris_cx"], s["iris_cy"], s["sock_3d"], s["iris_r"],
                s["R_head"], Z_mm_adj, s["img_w"], s["img_h"],
                focal=s["focal"], r_eye_mm=r_eye,
            )
            if res is None:
                continue
            _, _, _, gaze_local_sphere, C_mm = res

            # Use the stored pre-kappa gaze direction from the actual tracker
            # (F1 ellipse when available, sphere fallback) to avoid the mismatch
            # between calibration (sphere-only) and tracking (ellipse preferred).
            gaze_local = s["gaze_local"] if s.get("gaze_local") is not None else gaze_local_sphere

            gl_k = apply_kappa(gaze_local, ky, kp)
            gc_k = s["R_head"] @ gl_k
            n = np.linalg.norm(gc_k)
            if n < 1e-9:
                continue
            gc_k /= n
            frac = ray_to_screen_frac(C_mm, gc_k, P_TL, e_x, e_y, n_dir)
            if frac is not None:
                total += (frac[0] - s["tx"]) ** 2 + (frac[1] - s["ty"]) ** 2
        return total

    left_samp  = [s for s in samples if s["eye"] == "L"]
    right_samp = [s for s in samples if s["eye"] == "R"]

    bounds = [(10.0, 14.0), (-12.0, 12.0), (-12.0, 12.0), (75.0, 105.0)]

    results = {}
    for tag, samp in [("l", left_samp), ("r", right_samp)]:
        if len(samp) < 5:
            continue
        best_res = None
        for r0 in (11.0, 12.0, 13.0):
            x0t = [r0, config.KAPPA_YAW_DEG, config.KAPPA_PITCH_DEG, config.IOD_MM]
            res = minimize(_residual, x0t, args=(samp,),
                           bounds=bounds, method="L-BFGS-B",
                           options={"maxiter": 200, "ftol": 1e-10})
            if best_res is None or res.fun < best_res.fun:
                best_res = res
        if best_res is not None:
            results[tag] = best_res.x
            print(f"[Calib] Eye {tag.upper()}: "
                  f"r_eye={best_res.x[0]:.1f}mm  "
                  f"kappa_yaw={best_res.x[1]:+.2f}°  "
                  f"kappa_pitch={best_res.x[2]:+.2f}°  "
                  f"iod={best_res.x[3]:.1f}mm  "
                  f"(residual={best_res.fun:.4f})")

    if not results:
        return None

    r_eye  = float(np.mean([v[0] for v in results.values()]))
    iod_mm = float(np.mean([v[3] for v in results.values()]))
    # Sanity check: reject IOD result if it drifted far from population mean
    if abs(iod_mm - config.IOD_MM) > 15.0:
        print(f"[Calib] IOD estimate ({iod_mm:.1f}mm) out of plausible range — "
              f"reverting to config.IOD_MM={config.IOD_MM:.1f}mm")
        iod_mm = config.IOD_MM

    l = results.get("l", results.get("r"))
    r = results.get("r", results.get("l"))
    return {
        "r_eye_mm":      r_eye,
        "kappa_yaw_l":   float(l[1]),
        "kappa_pitch_l": float(l[2]),
        "kappa_yaw_r":   float(r[1]),
        "kappa_pitch_r": float(r[2]),
        "iod_mm":        iod_mm,
    }


# ── 5-point kappa calibration ─────────────────────────────────────────

def run_kappa_calibration(est, cam, screen: ScreenPlane,
                           W: int, H: int) -> dict | None:
    """5-point kappa + r_eye + IOD calibration (TL, TR, Centre, BL, BR).

    Returns dict {r_eye_mm, kappa_yaw_l/r, kappa_pitch_l/r, iod_mm} or None.
    Saves result to ~/.gaze_v15/kappa.json.
    """
    P_TL = screen._P_TL
    e_x  = screen._e_x
    e_y  = screen._e_y

    m = config.CALIB_MARGIN
    targets = [
        (m,       m,       "Top-Left"),
        (1.0 - m, m,       "Top-Right"),
        (0.5,     0.5,     "Centre"),
        (m,       1.0 - m, "Bottom-Left"),
        (1.0 - m, 1.0 - m, "Bottom-Right"),
    ]

    WIN      = "GazeTracker v15 — Kappa Calibration"
    all_samp = []

    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    for pt_idx, (tx, ty, lbl) in enumerate(targets):
        tx_px = int(tx * W)
        ty_px = int(ty * H)

        # Move animation
        t_move = time.monotonic()
        while time.monotonic() - t_move < config.CALIB_MOVE_SECS:
            cam.read()
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            cv2.putText(canvas, f"Look at:  {lbl}",
                        (W // 2 - 120, H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 1)
            cv2.circle(canvas, (tx_px, ty_px), 20, (0, 180, 0), 2)
            cv2.imshow(WIN, canvas)
            if cv2.waitKey(16) & 0xFF == 27:
                cv2.destroyWindow(WIN); return None

        # Capture
        t_cap    = time.monotonic()
        n_frames = 0
        samples  = []

        while time.monotonic() - t_cap < config.CALIB_CAPTURE_SECS:
            frame = cam.read()
            if frame is None:
                cv2.waitKey(1); continue

            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            prog   = (time.monotonic() - t_cap) / config.CALIB_CAPTURE_SECS
            cv2.circle(canvas, (tx_px, ty_px), 20, (0, 255, 0), -1)
            cv2.circle(canvas, (tx_px, ty_px), int(20 * (1 - prog)), (0, 0, 0), -1)
            cv2.putText(canvas, f"Point {pt_idx + 1}/5: {lbl}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
            cv2.imshow(WIN, canvas)
            if cv2.waitKey(1) & 0xFF == 27:
                cv2.destroyWindow(WIN); return None

            gf = est.process(frame)
            if gf is None or gf.is_blinking:
                continue

            # Guard: need valid iod_px for F4 optimization
            if gf.iod_px < 5.0:
                continue

            def _samp(iris_cx, iris_cy, iris_r, side, gaze_local=None):
                sock = est.get_socket_pts(side)
                if sock is None:
                    return
                sock_3d = np.column_stack([sock, np.zeros(len(sock))])
                samples.append({
                    "eye":        "L" if side == "left" else "R",
                    "tx":         tx,
                    "ty":         ty,
                    "iris_cx":    iris_cx,
                    "iris_cy":    iris_cy,
                    "iris_r":     iris_r,
                    "sock_3d":    sock_3d,
                    "R_head":     gf.R_head.copy(),
                    "Z_mm":       gf.Z_mm,
                    "Z_sources":  dict(gf.Z_sources),
                    "yaw_deg":    gf.head_yaw_deg,
                    "pitch_deg":  gf.head_pitch_deg,
                    "iod_px":     max(gf.iod_px, 1.0),
                    "img_w":      frame.shape[1],
                    "img_h":      frame.shape[0],
                    "focal":      est.focal_px,
                    # Pre-kappa head-local gaze direction from the actual tracker method
                    # (F1 ellipse or sphere fallback). Using this avoids sphere/ellipse
                    # mismatch that drives kappa_pitch to its bound.
                    "gaze_local": gaze_local.copy() if gaze_local is not None else None,
                })

            _samp(gf.iris_cx_l, gf.iris_cy_l, gf.iris_r_l, "left",  gf.gaze_local_l)
            _samp(gf.iris_cx_r, gf.iris_cy_r, gf.iris_r_r, "right", gf.gaze_local_r)
            n_frames += 1

        all_samp.extend(samples)
        print(f"[Calib] Point {pt_idx + 1}/5 ({lbl}): {n_frames} frames")

    cv2.destroyWindow(WIN)

    result = _estimate_params_joint(all_samp, P_TL, e_x, e_y)
    if result is None:
        print("[Calib] Optimisation failed — using defaults")
        return {
            "r_eye_mm":      config.R_EYE_MM,
            "kappa_yaw_l":   config.KAPPA_YAW_DEG,
            "kappa_pitch_l": config.KAPPA_PITCH_DEG,
            "kappa_yaw_r":   config.KAPPA_YAW_DEG,
            "kappa_pitch_r": config.KAPPA_PITCH_DEG,
            "iod_mm":        config.IOD_MM,
        }

    save_kappa(result["r_eye_mm"],
               result["kappa_yaw_l"], result["kappa_pitch_l"],
               result["kappa_yaw_r"], result["kappa_pitch_r"],
               iod_mm=result["iod_mm"])
    return result


def build_screen(cam=None, W: int = 1920, H: int = 1080) -> ScreenPlane | None:
    """Build ScreenPlane from stored config; runs setup UI if missing."""
    cfg = load_screen_config()
    if cfg is None:
        if cam is None:
            print("[Screen] No config — run with --setup to configure.")
            return None
        print("[Screen] No config found — running one-time setup...")
        cfg = run_screen_setup(cam, W, H)
        if cfg is None:
            return None
    diag, asp_w, asp_h, bezel_mm, depth_mm = cfg
    P_TL, e_x, e_y, W_mm, H_mm = screen_plane_from_physical(
        diag, asp_w, asp_h, bezel_mm, depth_mm)
    print(f"[Screen] {diag}\" {asp_w}:{asp_h}  {W_mm:.0f}×{H_mm:.0f}mm  "
          f"bezel={bezel_mm:.0f}mm depth={depth_mm:.0f}mm")
    return ScreenPlane(P_TL, e_x, e_y, W, H)
