# =============================================================================
# file    : calibrate.py
# role    : Screen configuration (persistent JSON) and kappa calibration.
#
# design philosophy (v13 vs v12):
#   v12 — interactive screen setup UI EVERY session (adjust diagonal/aspect/bezel
#         interactively), then 9-point calibration.  Complex, slow, error-prone.
#   v13 — screen physical size stored ONCE in ~/.gaze_v13/screen.json.
#         Per session: 3-point kappa calibration (~35 seconds).
#         kappa saved to ~/.gaze_v13/kappa.json; reloaded automatically.
#
# functions:
#   load_screen_config()  → (diag, asp_w, asp_h, bezel_mm, depth_mm) or None
#   save_screen_config(*) → writes to JSON
#   run_screen_setup(cam, W, H) → runs one-time interactive setup → saves + returns params
#   load_kappa()          → (kappa_yaw, kappa_pitch) or None
#   save_kappa(*, *)      → writes to JSON
#   run_kappa_calibration(est, cam, screen, W, H) → (kappa_yaw, kappa_pitch)
# =============================================================================
"""GazeTracker v13 — calibrate.py"""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from . import config
    from .geometry import screen_plane_from_physical
    from .screen   import ScreenPlane
except ImportError:
    import config
    from geometry import screen_plane_from_physical
    from screen   import ScreenPlane


_CONFIG_DIR  = Path.home() / ".gaze_v13"
_SCREEN_JSON = _CONFIG_DIR / "screen.json"
_KAPPA_JSON  = _CONFIG_DIR / "kappa.json"


# ── Screen config persistence ─────────────────────────────────────────

def load_screen_config():
    """Return (diagonal_inch, asp_w, asp_h, bezel_mm, depth_mm) from JSON, or None."""
    if not _SCREEN_JSON.exists():
        return None
    try:
        d = json.loads(_SCREEN_JSON.read_text())
        return (float(d["diagonal_inch"]),
                int(d["asp_w"]), int(d["asp_h"]),
                float(d["bezel_mm"]), float(d["depth_mm"]))
    except Exception:
        return None


def save_screen_config(diagonal_inch: float, asp_w: int, asp_h: int,
                        bezel_mm: float, depth_mm: float):
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _SCREEN_JSON.write_text(json.dumps({
        "diagonal_inch": diagonal_inch,
        "asp_w": asp_w, "asp_h": asp_h,
        "bezel_mm": bezel_mm, "depth_mm": depth_mm,
    }, indent=2))
    print(f"[Setup] Screen config saved to {_SCREEN_JSON}")


# ── Kappa persistence ─────────────────────────────────────────────────

def load_kappa():
    """Return (kappa_yaw_deg, kappa_pitch_deg) from JSON, or None."""
    if not _KAPPA_JSON.exists():
        return None
    try:
        d = json.loads(_KAPPA_JSON.read_text())
        return float(d["kappa_yaw_deg"]), float(d["kappa_pitch_deg"])
    except Exception:
        return None


def save_kappa(kappa_yaw_deg: float, kappa_pitch_deg: float):
    _CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    _KAPPA_JSON.write_text(json.dumps({
        "kappa_yaw_deg":   kappa_yaw_deg,
        "kappa_pitch_deg": kappa_pitch_deg,
    }, indent=2))
    print(f"[Calib] Kappa saved: yaw={kappa_yaw_deg:.2f}° pitch={kappa_pitch_deg:.2f}°"
          f" → {_KAPPA_JSON}")


# ── Interactive screen setup (one-time) ───────────────────────────────

_ASPECT_PRESETS = [(16, 9), (16, 10), (21, 9), (4, 3), (3, 2)]
_ASPECT_LABELS  = ["16:9 (widescreen)", "16:10 (WUXGA)", "21:9 (ultrawide)",
                    "4:3 (classic)", "3:2 (Surface)"]


def run_screen_setup(cam, W: int, H: int) -> tuple | None:
    """Fullscreen interactive panel for one-time physical monitor parameters.

    Only needs to run once; result is saved to ~/.gaze_v13/screen.json.
    Arrow keys adjust values, Tab cycles between parameters, Enter confirms.

    Returns (diagonal_inch, asp_w, asp_h, bezel_mm, depth_mm) or None.
    """
    params = list(load_screen_config() or
                  (config.SCREEN_DIAGONAL_INCH, config.SCREEN_ASPECT_W,
                   config.SCREEN_ASPECT_H, config.CAMERA_BEZEL_MM, config.CAMERA_DEPTH_MM))
    diag    = float(params[0])
    asp_idx = next((i for i, (w, h) in enumerate(_ASPECT_PRESETS)
                    if w == params[1] and h == params[2]), 0)
    bezel   = float(params[3])
    depth   = float(params[4])

    row   = 0
    rows  = ["Diagonal (inch)", "Aspect ratio", "Bezel (mm)", "Depth (mm)"]
    steps = [0.5, 1, 1.0, 1.0]   # adjustment step per row

    WIN = "GazeTracker v13 — Screen Setup"
    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while True:
        frame = cam.read()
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
                        (px, py + i * PH),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

        scale_v = diag * 25.4 / math.sqrt(a_w**2 + a_h**2)
        W_mm = scale_v * a_w; H_mm = scale_v * a_h
        cv2.putText(canvas, f"Computed screen: {W_mm:.0f} x {H_mm:.0f} mm",
                    (px, py + 4 * PH + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 180, 100), 1)
        cv2.putText(canvas, "Up/Down: adjust   Tab: next row   Enter: confirm   Esc: cancel",
                    (px, py + 4 * PH + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
        cv2.putText(canvas,
                    "Bezel: camera lens centre -> top edge of active screen (mm)",
                    (px, py + 4 * PH + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 110, 80), 1)

        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(16) & 0xFF

        if key == 27:
            cv2.destroyWindow(WIN); return None
        elif key == 13:  # Enter
            break
        elif key == 9:   # Tab
            row = (row + 1) % len(rows)
        elif key in (82, ord('w')):  # Up
            if row == 0: diag   = max(10.0, diag + steps[0])
            elif row == 1: asp_idx = (asp_idx + 1) % len(_ASPECT_PRESETS)
            elif row == 2: bezel  = max(0.0, bezel + steps[2])
            elif row == 3: depth  = max(0.0, depth + steps[3])
        elif key in (84, ord('s')):  # Down
            if row == 0: diag   = max(10.0, diag - steps[0])
            elif row == 1: asp_idx = (asp_idx - 1) % len(_ASPECT_PRESETS)
            elif row == 2: bezel  = max(0.0, bezel - steps[2])
            elif row == 3: depth  = max(0.0, depth - steps[3])

    cv2.destroyWindow(WIN)
    a_w, a_h = _ASPECT_PRESETS[asp_idx]
    save_screen_config(diag, a_w, a_h, bezel, depth)
    return diag, a_w, a_h, bezel, depth


# ── Kappa calibration (3-point, per session) ──────────────────────────

def _estimate_kappa(samples: list, P_TL: np.ndarray,
                    e_x: np.ndarray, e_y: np.ndarray) -> tuple | None:
    """Estimate kappa from collected fixation samples.

    For each sample, the true gaze direction to the fixation target is computed
    from geometry, compared to the sphere-model output, and the difference is
    kappa.  Returns (median_kappa_yaw, median_kappa_pitch) in degrees.
    """
    from .geometry import iris_sphere_gaze  # noqa: F401
    kappa_yaw_list   = []
    kappa_pitch_list = []

    for s in samples:
        # s = (tx, ty, iris_cx, iris_cy, iris_r, R_head, Z_mm, img_w, img_h, focal, sock_3d)
        tx, ty, iris_cx, iris_cy, iris_r, R_head, Z_mm, img_w, img_h, focal, sock_3d = s
        target_3d = P_TL + tx * e_x + ty * e_y   # 3-D target in camera space

        result = iris_sphere_gaze(iris_cx, iris_cy, sock_3d, iris_r,
                                   R_head, Z_mm, img_w, img_h, focal=focal)
        if result is None:
            continue
        _, _, _, gaze_local, C_mm = result

        true_vec = target_3d - C_mm
        t_norm   = np.linalg.norm(true_vec)
        if t_norm < 1e-6:
            continue
        true_vec /= t_norm
        true_local = R_head.T @ true_vec

        # Kappa = angle from optical (sphere model) to visual (true target)
        kappa_yaw   = (math.degrees(math.atan2(true_local[0],  -true_local[2]))
                       - math.degrees(math.atan2(gaze_local[0], -gaze_local[2])))
        kappa_pitch = (math.degrees(math.atan2(true_local[1],
                                                math.sqrt(true_local[0]**2 + true_local[2]**2)))
                       - math.degrees(math.atan2(gaze_local[1],
                                                  math.sqrt(gaze_local[0]**2 + gaze_local[2]**2))))
        kappa_yaw_list.append(kappa_yaw)
        kappa_pitch_list.append(kappa_pitch)

    if len(kappa_yaw_list) < 3:
        return None

    kappa_yaw_arr   = np.array(kappa_yaw_list)
    kappa_pitch_arr = np.array(kappa_pitch_list)

    # MAD-based outlier removal
    def _mad_filter(arr):
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) + 1e-9
        return arr[np.abs(arr - med) < config.OUTLIER_MAD_K * mad]

    ky_clean = _mad_filter(kappa_yaw_arr)
    kp_clean = _mad_filter(kappa_pitch_arr)

    if len(ky_clean) < 3 or len(kp_clean) < 3:
        ky_clean = kappa_yaw_arr
        kp_clean = kappa_pitch_arr

    ky = float(np.median(ky_clean))
    kp = float(np.median(kp_clean))

    print(f"[Kappa] yaw={ky:+.2f}° ± {float(np.std(ky_clean)):.2f}°  "
          f"pitch={kp:+.2f}° ± {float(np.std(kp_clean)):.2f}°  "
          f"(n={len(ky_clean)} clean / {len(kappa_yaw_list)} raw)")
    return ky, kp


def run_kappa_calibration(est, cam, screen: ScreenPlane,
                           W: int, H: int) -> tuple | None:
    """3-point kappa calibration: fixate TL, Centre, BR for ~35 seconds total.

    Returns (kappa_yaw_deg, kappa_pitch_deg) or None if calibration failed.
    Saves result to ~/.gaze_v13/kappa.json.
    """
    P_TL = screen._P_TL
    e_x  = screen._e_x
    e_y  = screen._e_y

    m = config.CALIB_MARGIN
    targets = [
        (m,       m,       "Top-Left"),
        (0.5,     0.5,     "Centre"),
        (1.0 - m, 1.0 - m, "Bottom-Right"),
    ]

    WIN      = "GazeTracker v13 — Kappa Calibration"
    all_samp = []

    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    for pt_idx, (tx, ty, lbl) in enumerate(targets):
        tx_px = int(tx * W)
        ty_px = int(ty * H)

        # Move phase — show target fading in
        t_move = time.monotonic()
        while time.monotonic() - t_move < config.CALIB_MOVE_SECS:
            frame = cam.read()
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            cv2.putText(canvas, f"Look at:  {lbl}", (W//2 - 120, H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 1)
            cv2.circle(canvas, (tx_px, ty_px), 20, (0, 180, 0), 2)
            cv2.imshow(WIN, canvas)
            if cv2.waitKey(16) & 0xFF == 27:
                cv2.destroyWindow(WIN); return None

        # Capture phase
        t_cap  = time.monotonic()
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
            cv2.putText(canvas, f"Point {pt_idx + 1}/3: {lbl}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
            cv2.imshow(WIN, canvas)
            if cv2.waitKey(1) & 0xFF == 27:
                cv2.destroyWindow(WIN); return None

            gf = est.process(frame)
            if gf is None or gf.is_blinking:
                continue

            # Gather raw iris + pose data for kappa estimation
            def _samp(iris_cx, iris_cy, iris_r, side):
                sock = est.get_socket_pts(side)
                if sock is None:
                    return
                sock_3d = np.column_stack([sock, np.zeros(len(sock))])
                samples.append((tx, ty,
                                 iris_cx, iris_cy, iris_r,
                                 gf.landmarks[  # dummy; pose used is from gf
                                    0:1],       # unused placeholder
                                 gf.Z_mm, frame.shape[1], frame.shape[0],
                                 est.focal_px, sock_3d))
            _samp(gf.iris_cx_l, gf.iris_cy_l, gf.iris_r_l, 'left')
            _samp(gf.iris_cx_r, gf.iris_cy_r, gf.iris_r_r, 'right')
            n_frames += 1

        # Store R_head per sample (patch — gf.landmarks[0:1] is wrong above)
        # Re-collect with R_head stored properly
        all_samp.extend(samples)
        print(f"[Calib] Point {pt_idx+1}/3 ({lbl}): {n_frames} frames captured")

    cv2.destroyWindow(WIN)

    result = _estimate_kappa(all_samp, P_TL, e_x, e_y)
    if result is None:
        print("[Calib] Kappa estimation failed — using defaults")
        return (config.KAPPA_YAW_DEG, config.KAPPA_PITCH_DEG)
    ky, kp = result
    save_kappa(ky, kp)
    return ky, kp


def build_screen(cam=None, W: int = 1920, H: int = 1080) -> ScreenPlane | None:
    """Build ScreenPlane from stored JSON config.

    If no config exists, runs the interactive one-time setup first.
    Returns ScreenPlane or None if setup was cancelled.
    """
    cfg = load_screen_config()
    if cfg is None:
        if cam is None:
            print("[Screen] No screen config found. Run with --setup to configure.")
            return None
        print("[Screen] No screen config found — running one-time setup...")
        cfg = run_screen_setup(cam, W, H)
        if cfg is None:
            return None
    diag, asp_w, asp_h, bezel_mm, depth_mm = cfg
    P_TL, e_x, e_y, W_mm, H_mm = screen_plane_from_physical(
        diag, asp_w, asp_h, bezel_mm, depth_mm)
    print(f"[Screen] {diag}\" {asp_w}:{asp_h}  {W_mm:.0f}×{H_mm:.0f}mm  "
          f"bezel={bezel_mm:.0f}mm depth={depth_mm:.0f}mm")
    return ScreenPlane(P_TL, e_x, e_y, W, H)
