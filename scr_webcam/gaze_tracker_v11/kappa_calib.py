"""
Phase-2 kappa correction (kappa_calib) — v11
=============================================
v11 removes ScreenCorrector (screen-space affine correction).  In v10 the
corrector absorbed kappa bias in 2-D pixel space — necessary because the
TPS mapper needed seeded (raw, target) pairs.  In v11, fit_from_gaze_rays
already absorbs systematic kappa-like offsets into the plane geometry.

This phase now only estimates the head-local kappa offset (yaw, pitch) so
that est.set_head_local_kappa() can correct the gaze ray in head-local
(pose-invariant) space.  No screen-space affine correction is applied.

run_kappa_phase
    (kappa_yaw_deg, kappa_pitch_deg) = run_kappa_phase(
        est, cam, screen, W, H, win_name, logger=logger)
"""

import cv2
import math
import time
import numpy as np
from typing import Optional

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


# ── Phase-2 target layout ─────────────────────────────────────────────

def _kappa_targets(W: int, H: int) -> list:
    """9-point 3×3 grid at 15%/50%/85% of screen width and height."""
    fracs = [0.15, 0.50, 0.85]
    return [
        (int(W * fx), int(H * fy))
        for fy in fracs
        for fx in fracs
    ]


# ── Per-target capture ────────────────────────────────────────────────

_KAPPA_COLORS = [
    (0,   220,  80),  # top-left    green
    (80,  180, 255),  # top-mid     blue
    (255, 160,  60),  # top-right   orange
    (255,  80, 180),  # mid-left    pink
    (200, 200, 200),  # center      grey
    (60,  220, 255),  # mid-right   cyan
    (180,  80, 255),  # bot-left    purple
    (255, 220,  60),  # bot-mid     yellow
    (100, 255, 160),  # bot-right   mint
]


def _draw_kappa_bar(canvas, W: int, bar_h: int, ci: int, total: int,
                    color: tuple, collecting: bool):
    cv2.rectangle(canvas, (0, 0), (W, bar_h), (18, 18, 18), -1)
    fill = int((ci / max(total, 1)) * (W - 40))
    col = color if collecting else tuple(c // 2 for c in color)
    cv2.rectangle(canvas, (20, bar_h - 14), (20 + fill, bar_h - 4), col, -1)
    cv2.rectangle(canvas, (20, bar_h - 14), (W - 20, bar_h - 4), (70, 70, 70), 1)
    label = "Collecting..." if collecting else "Look at the dot"
    cv2.putText(canvas, f"Phase 2 - kappa  {ci+1}/{total}  {label}",
                (20, bar_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


def _capture_kappa_target(est, cam, screen: ScreenPlane,
                           W: int, H: int, win_name: str,
                           ti: int, tx: int, ty: int, color: tuple,
                           pulse_secs: float, capture_secs: float,
                           logger,
                           total: int = 9,
                           ) -> "tuple[tuple[float,float], list] | None":
    """Show one target, collect mean screen-pixel estimate and head-local kappa samples.

    Returns ((mean_raw_x, mean_raw_y), kappa_samples) or None on ESC.
    kappa_samples: list of (kappa_yaw_deg, kappa_pitch_deg) per valid frame.
    """
    # ── Pulse phase ──────────────────────────────────────────────────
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
        r_ = 14 + int(10 * abs(math.sin(math.pi * dt / 0.5)))
        cv2.circle(canvas, (tx, ty), r_, color, -1)
        cv2.circle(canvas, (tx, ty), r_, (255, 255, 255), 2)
        _draw_kappa_bar(canvas, W, 48, ti, total, color, collecting=False)
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None

    # ── Capture phase ─────────────────────────────────────────────────
    cs = time.time()
    estimates = []
    kappa_samples = []

    target_3d = screen.pixel_to_3D(tx, ty) if screen.is_fitted else None

    while True:
        dt = time.time() - cs
        if dt > capture_secs:
            break
        frame = cam.read()
        if frame is None:
            continue
        canvas = np.zeros((H, W, 3), np.uint8)
        feat, blink, dbg = est.process(frame)

        est_px = None
        if feat is not None and not blink and dbg is not None:
            ray = mean_gaze_ray(dbg.gaze_rays) if dbg.gaze_rays else None
            if ray is not None:
                est_px = screen.ray_to_screen_clamped(ray)

        if est_px is not None:
            estimates.append(est_px)

            # Head-local kappa: compare sphere-model gaze with geometric expectation
            if (target_3d is not None
                    and dbg.C_eye_l_mm is not None and dbg.C_eye_r_mm is not None
                    and dbg.R_head is not None):
                C_eye = (dbg.C_eye_l_mm + dbg.C_eye_r_mm) / 2.0
                to_target = target_3d - C_eye
                dist = float(np.linalg.norm(to_target))
                if dist > 10.0:
                    expected_cam = to_target / dist
                    expected_loc = dbg.R_head.T @ expected_cam
                    exp_yaw   = math.degrees(math.atan2(
                        expected_loc[0], -expected_loc[2]))
                    exp_pitch = math.degrees(math.atan2(
                        expected_loc[1],
                        math.sqrt(expected_loc[0]**2 + expected_loc[2]**2)))
                    meas_yaw   = (dbg.sphere_yaw_l   + dbg.sphere_yaw_r)   / 2.0
                    meas_pitch = (dbg.sphere_pitch_l + dbg.sphere_pitch_r) / 2.0
                    kappa_samples.append((exp_yaw - meas_yaw,
                                          exp_pitch - meas_pitch))

        if logger is not None:
            logger.log_validation_frame(ti, f"K{ti}", tx, ty, dbg, est_px)

        if dbg:
            draw_head_pose_hud(canvas, dbg.head_yaw, dbg.head_pitch)

        cv2.circle(canvas, (tx, ty), 18, color, -1)
        cv2.circle(canvas, (tx, ty), 18, (255, 255, 255), 2)

        if est_px:
            cv2.circle(canvas, (int(est_px[0]), int(est_px[1])), 9,
                       (255, 255, 0), -1)

        ease = (dt / capture_secs) ** 2 * (3 - 2 * (dt / capture_secs))
        cv2.ellipse(canvas, (tx, ty), (36, 36), 0,
                    -90, -90 + int(360 * (1 - ease)), (255, 255, 255), 3)
        cv2.putText(canvas, f"{len(estimates)}f",
                    (tx + 44, ty + 50 if ty < H - 60 else ty - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        _draw_kappa_bar(canvas, W, 48, ti, total, color, collecting=True)
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return None

    if not estimates:
        print(f"  [K{ti}] no estimates collected")
        return None

    mean_est = np.mean(estimates, axis=0)
    err = math.hypot(mean_est[0] - tx, mean_est[1] - ty)
    kappa_str = ""
    if kappa_samples:
        ky = float(np.median([k[0] for k in kappa_samples]))
        kp = float(np.median([k[1] for k in kappa_samples]))
        kappa_str = f"  kappa=({ky:+.1f}°,{kp:+.1f}°)"
    print(f"  [K{ti}] ({tx},{ty})  raw_est=({mean_est[0]:.1f},{mean_est[1]:.1f})"
          f"  err={err:.1f}px  n={len(estimates)}{kappa_str}")
    return (float(mean_est[0]), float(mean_est[1])), kappa_samples


# ── Public entry point ────────────────────────────────────────────────

def run_kappa_phase(est, cam, screen: ScreenPlane,
                    W: int, H: int, win_name: str,
                    pulse_secs: float = 0.8,
                    capture_secs: float = 3.0,
                    logger: "CalibLogger | None" = None,
                    ) -> "tuple[float, float] | None":
    """Run Phase-2: collect interior fixations, estimate head-local kappa.

    Returns (kappa_yaw_deg, kappa_pitch_deg), or None if ESC was pressed.

    kappa_yaw_deg / kappa_pitch_deg are the head-local kappa offsets (degrees).
    Pass these to est.set_head_local_kappa() for pose-invariant correction.
    """
    targets = _kappa_targets(W, H)
    n_total = len(targets)
    all_kappa_samples: list = []
    raw_estimates: list = []   # (raw_px, target_px) for display

    print(f"\n=== Phase-2: kappa estimation ({n_total} targets) ===")

    intro = np.zeros((H, W, 3), np.uint8)
    put_text_ja(intro, "Phase 2: 個人補正", (W // 2 - 180, H // 2 - 30), 36,
                (80, 180, 255))
    cv2.putText(intro,
                "Look at each dot. Yellow = current estimate.",
                (W // 2 - 330, H // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 1)
    cv2.imshow(win_name, intro)
    cv2.waitKey(1800)

    for ti, (tx, ty) in enumerate(targets):
        color = _KAPPA_COLORS[ti % len(_KAPPA_COLORS)]
        result = _capture_kappa_target(
            est, cam, screen, W, H, win_name,
            ti, tx, ty, color,
            pulse_secs=pulse_secs,
            capture_secs=capture_secs,
            logger=logger,
            total=n_total,
        )
        if result is None:
            return None
        raw_px, kappa_samples = result
        raw_estimates.append((raw_px, (tx, ty)))
        all_kappa_samples.extend(kappa_samples)

    # Aggregate head-local kappa
    if all_kappa_samples:
        kappa_yaw   = float(np.median([k[0] for k in all_kappa_samples]))
        kappa_pitch = float(np.median([k[1] for k in all_kappa_samples]))
    else:
        kappa_yaw, kappa_pitch = 0.0, 0.0

    print(f"[Kappa] head-local: yaw={kappa_yaw:+.2f}°  pitch={kappa_pitch:+.2f}°"
          f"  (from {len(all_kappa_samples)} frames)")

    _show_kappa_result(raw_estimates, W, H, win_name)
    return kappa_yaw, kappa_pitch


def _show_kappa_result(raw_estimates: list, W: int, H: int, win_name: str,
                        duration: float = 3.0):
    """Show raw gaze estimate vs target position for each kappa target."""
    canvas = np.zeros((H, W, 3), np.uint8)
    total_err = 0.0
    for raw_px, (tx, ty) in raw_estimates:
        err = math.hypot(raw_px[0] - tx, raw_px[1] - ty)
        total_err += err
        col = (0, 220, 80) if err < 80 else (50, 50, 255)
        cv2.circle(canvas, (tx, ty), 16, (140, 140, 140), 2)
        cv2.circle(canvas, (int(raw_px[0]), int(raw_px[1])), 8, col, -1)
        cv2.line(canvas, (tx, ty),
                 (int(raw_px[0]), int(raw_px[1])), (180, 180, 180), 1)
    n = max(len(raw_estimates), 1)
    cv2.putText(canvas,
                f"Phase-2 done  grey=target  dot=gaze  mean_err={total_err/n:.1f}px",
                (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
    cv2.putText(canvas, "Kappa correction applied. Starting tracking...",
                (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 220, 100), 1)
    cv2.imshow(win_name, canvas)
    t0 = time.time()
    while time.time() - t0 < duration:
        if cv2.waitKey(30) & 0xFF == 27:
            break
