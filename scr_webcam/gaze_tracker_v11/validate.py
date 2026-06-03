"""
Gaze estimation validation (validate) — v8
============================================
Measures accuracy against ground-truth screen positions.

The idea is simple: show a dot at a known pixel, wait for the user to
fixate, collect gaze estimates from the fitted ScreenPlane, then compare
estimated vs. target position.  This gives honest accuracy numbers that
are independent of calibration (unlike reprojection error, which uses the
same corner data that trained the model).

Default grid: 3×3 = 9 targets placed at 20/50/80% of screen width/height.
These are intentionally *different* from the calibration corners (5% margin),
so the error reflects interpolation / generalisation quality.

Usage
-----
    from .validate import run_validation
    results = run_validation(est, cam, screen, W, H, win_name, logger=logger)
    # results: list of dicts with target_px, mean_est_px, error_px, std_px, n_valid

Run standalone:
    python -m gaze_tracker_v8 --validate --load-calib calib.pkl
"""

import cv2
import math
import time
import numpy as np

try:
    from . import config
    from .screen import ScreenPlane, mean_gaze_ray
    from .render import put_text_ja, draw_head_pose_hud
    from .calib_logger import CalibLogger
except ImportError:
    import config
    from screen import ScreenPlane, mean_gaze_ray
    from render import put_text_ja, draw_head_pose_hud
    from calib_logger import CalibLogger


# ── Target grid ──────────────────────────────────────────────────────

def build_validation_targets(W: int, H: int,
                              fracs_x: tuple = (0.2, 0.5, 0.8),
                              fracs_y: tuple = (0.2, 0.5, 0.8),
                              ) -> list[tuple[int, int]]:
    """Return (row-major) validation target positions in screen pixels."""
    targets = []
    for fy in fracs_y:
        for fx in fracs_x:
            targets.append((int(W * fx), int(H * fy)))
    return targets


# ── Gaze → screen pixel (same as tracking loop) ──────────────────────

def _screen_from_rays(screen: ScreenPlane, dbg,
                      mapper=None) -> "tuple[float, float] | None":
    if dbg is None or dbg.gaze_rays is None:
        return None
    ray = mean_gaze_ray(dbg.gaze_rays)
    if ray is None:
        return None
    raw = screen.ray_to_screen_clamped(ray)
    if raw is None:
        return None
    if mapper is not None and getattr(mapper, 'is_fitted', False):
        return mapper.apply(raw[0], raw[1])
    return raw


# ── Drawing helpers ───────────────────────────────────────────────────

_TARGET_COLORS = [
    (0, 220, 80),   (80, 180, 255),  (255, 160, 60),
    (255, 80, 180), (200, 200, 200), (60, 220, 255),
    (180, 80, 255), (255, 220, 60),  (100, 255, 160),
]


def _draw_target_dot(canvas, tx, ty, color, r=18,
                     pulse: float = 0.0):
    """Draw the fixation dot; pulse ∈ [0,1] adds a breathing outer ring."""
    if pulse > 0:
        pr = int(r + 10 * pulse)
        cv2.circle(canvas, (tx, ty), pr, tuple(c // 3 for c in color), 2)
    cv2.circle(canvas, (tx, ty), r, color, -1)
    cv2.circle(canvas, (tx, ty), r, (255, 255, 255), 2)


def _draw_results_screen(canvas, W: int, H: int, results: list):
    """Draw the post-validation accuracy map onto canvas."""
    canvas[:] = (18, 18, 18)

    errors = [r["error_px"] for r in results if r["n_valid"] > 0]
    mean_err = float(np.mean(errors)) if errors else 0.0
    max_err  = float(np.max(errors))  if errors else 0.0

    for r in results:
        tx, ty = int(r["target_px"][0]), int(r["target_px"][1])
        color  = _TARGET_COLORS[r["target_idx"] % len(_TARGET_COLORS)]

        # Target ring (ground truth)
        cv2.circle(canvas, (tx, ty), 20, (120, 120, 120), 2)

        if r["n_valid"] > 0:
            ex, ey = int(r["mean_est_px"][0]), int(r["mean_est_px"][1])
            err = r["error_px"]
            col = (0, 220, 80) if err < 60 else (50, 200, 255) if err < 120 else (50, 50, 255)

            # Estimated gaze dot
            cv2.circle(canvas, (ex, ey), 10, col, -1)
            # Error line
            cv2.line(canvas, (tx, ty), (ex, ey), col, 1)
            # Error label
            lx = (tx + ex) // 2 + 6
            ly = (ty + ey) // 2 - 6
            cv2.putText(canvas, f"{err:.0f}px",
                        (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            # Std ring around estimate
            if r["std_px"] > 1:
                cv2.circle(canvas, (ex, ey), int(r["std_px"]), col, 1)
        else:
            cv2.putText(canvas, "no data",
                        (tx + 6, ty - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    # Header stats
    cv2.putText(canvas,
                f"Validation  |  mean={mean_err:.1f}px  max={max_err:.1f}px  "
                f"(circle=target, dot=estimate, ring=1-sigma)",
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(canvas,
                "Press any key or wait to continue…",
                (20, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 180, 100), 1)


# ── Per-target capture ────────────────────────────────────────────────

def _capture_target(est, cam, screen: ScreenPlane,
                    W: int, H: int, win_name: str,
                    ti: int, tx: int, ty: int, color: tuple,
                    pulse_secs: float, capture_secs: float,
                    min_frames: int, top_bar_px: int,
                    logger: "CalibLogger | None",
                    mapper=None,
                    ) -> "dict | None":
    """Show one validation target, collect estimates, return summary dict.

    Returns None if the user pressed ESC.
    """
    total_targets = 9  # informational for progress bar

    # ── Pulse / move-gaze phase ──────────────────────────────────────
    ps = time.time()
    while True:
        dt = time.time() - ps
        if dt > pulse_secs:
            break
        frame = cam.read()
        if frame is None:
            continue
        canvas = np.zeros((H, W, 3), np.uint8)
        _, _, dbg = est.process(frame)
        if dbg:
            draw_head_pose_hud(canvas, dbg.head_yaw, dbg.head_pitch)
        pulse_val = abs(math.sin(math.pi * dt / 0.5))
        _draw_target_dot(canvas, tx, ty, color, pulse=pulse_val)

        # Progress bar
        cv2.rectangle(canvas, (0, 0), (W, top_bar_px), (18, 18, 18), -1)
        fill = int((ti / max(total_targets, 1)) * (W - 40))
        cv2.rectangle(canvas, (20, top_bar_px - 18),
                      (20 + fill, top_bar_px - 6), color, -1)
        cv2.rectangle(canvas, (20, top_bar_px - 18),
                      (W - 20, top_bar_px - 6), (70, 70, 70), 1)
        cv2.putText(canvas, f"Validation  {ti+1}/{total_targets}",
                    (20, top_bar_px - 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None

    # ── Capture phase ─────────────────────────────────────────────────
    cs = time.time()
    estimates = []   # list of (ex, ey)
    n_frames  = 0

    while True:
        dt = time.time() - cs
        if dt > capture_secs:
            break
        frame = cam.read()
        if frame is None:
            continue

        canvas = np.zeros((H, W, 3), np.uint8)
        feat, blink, dbg = est.process(frame)
        n_frames += 1

        est_px = None
        if feat is not None and not blink and dbg is not None:
            est_px = _screen_from_rays(screen, dbg, mapper=mapper)

        if logger is not None:
            logger.log_validation_frame(ti, f"T{ti}", tx, ty, dbg, est_px)

        if est_px is not None:
            estimates.append(est_px)

        if dbg:
            draw_head_pose_hud(canvas, dbg.head_yaw, dbg.head_pitch)

        _draw_target_dot(canvas, tx, ty, color)

        # Show live estimate dot
        if est_px is not None:
            ex_, ey_ = int(est_px[0]), int(est_px[1])
            cv2.circle(canvas, (ex_, ey_), 8, (255, 255, 0), -1)

        # Capture progress arc
        ease = (dt / capture_secs) ** 2 * (3 - 2 * (dt / capture_secs))
        cv2.ellipse(canvas, (tx, ty), (36, 36), 0,
                    -90, -90 + int(360 * (1 - ease)), (255, 255, 255), 3)
        cv2.putText(canvas, f"{len(estimates)}f",
                    (tx + 44, ty + 50 if ty < H - 60 else ty - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None

    # ── Summary ───────────────────────────────────────────────────────
    n_valid = len(estimates)
    if n_valid > 0:
        arr = np.array(estimates, dtype=np.float64)
        mean_est = arr.mean(axis=0)
        std_px   = float(np.std(np.linalg.norm(arr - mean_est, axis=1)))
        error_px = float(math.hypot(mean_est[0] - tx, mean_est[1] - ty))
    else:
        mean_est = np.array([float(tx), float(ty)])
        std_px   = 0.0
        error_px = 0.0

    print(f"  [T{ti}] ({tx},{ty})  "
          f"est=({mean_est[0]:.1f},{mean_est[1]:.1f})  "
          f"err={error_px:.1f}px  std={std_px:.1f}px  n={n_valid}/{n_frames}")

    if logger is not None:
        logger.log_validation_target(
            ti, f"T{ti}", tx, ty,
            n_frames, n_valid,
            float(mean_est[0]), float(mean_est[1]),
            error_px, std_px)

    return {
        "target_idx":  ti,
        "target_px":   [tx, ty],
        "mean_est_px": mean_est.tolist(),
        "error_px":    error_px,
        "std_px":      std_px,
        "n_valid":     n_valid,
        "n_frames":    n_frames,
    }


# ── Public entry point ────────────────────────────────────────────────

def run_validation(est, cam, screen: ScreenPlane,
                   W: int, H: int, win_name: str,
                   fracs_x: tuple = (0.2, 0.5, 0.8),
                   fracs_y: tuple = (0.2, 0.5, 0.8),
                   pulse_secs: float = 0.8,
                   capture_secs: float = 2.5,
                   min_frames: int = 10,
                   top_bar_px: int = 56,
                   show_duration: float = 5.0,
                   logger: "CalibLogger | None" = None,
                   mapper=None,
                   ) -> "list[dict] | None":
    """Run a full validation session against known screen targets.

    Shows targets at a grid defined by fracs_x × fracs_y, collects gaze
    estimates from the fitted ScreenPlane for each, and displays an
    accuracy map at the end.

    Returns the list of per-target result dicts, or None if ESC was pressed.
    Each dict has keys:
        target_idx, target_px, mean_est_px, error_px, std_px, n_valid, n_frames
    """
    targets = build_validation_targets(W, H, fracs_x, fracs_y)
    print(f"\n=== Validation ({len(targets)} targets) ===")

    # Intro screen
    intro = np.zeros((H, W, 3), np.uint8)
    put_text_ja(intro, "精度検証", (W // 2 - 120, H // 2 - 30), 40, (80, 180, 255))
    cv2.putText(intro,
                "Look at each dot and hold still. Yellow dot = live estimate.",
                (W // 2 - 380, H // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 1)
    cv2.imshow(win_name, intro)
    cv2.waitKey(1800)

    results = []
    for ti, (tx, ty) in enumerate(targets):
        color = _TARGET_COLORS[ti % len(_TARGET_COLORS)]
        res = _capture_target(
            est, cam, screen, W, H, win_name,
            ti, tx, ty, color,
            pulse_secs=pulse_secs,
            capture_secs=capture_secs,
            min_frames=min_frames,
            top_bar_px=top_bar_px,
            logger=logger,
            mapper=mapper,
        )
        if res is None:  # ESC
            return None
        results.append(res)

    # Results screen
    errors = [r["error_px"] for r in results if r["n_valid"] > 0]
    if errors:
        print(f"\n  Mean error : {np.mean(errors):.1f} px")
        print(f"  Max  error : {np.max(errors):.1f} px")
        print(f"  Median     : {np.median(errors):.1f} px")

    results_canvas = np.zeros((H, W, 3), np.uint8)
    _draw_results_screen(results_canvas, W, H, results)
    cv2.imshow(win_name, results_canvas)

    t0 = time.time()
    while time.time() - t0 < show_duration:
        if cv2.waitKey(30) & 0xFF in (27, ord(' '), 13):
            break

    return results
