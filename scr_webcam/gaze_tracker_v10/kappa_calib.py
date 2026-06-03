"""
Phase-2 screen-space correction (kappa_calib) — v8
====================================================
Phase-1 fits the screen plane from corner fixations using the sphere
model's optical axis.  Because every person's visual axis is offset from
the optical axis by a personal kappa angle (~3-5 deg), the raw
predictions are systematically wrong by a consistent amount.

Phase-2 fixes this: show the user N known points, measure the residual
between predicted and actual screen position, then fit a 2-D affine
correction in screen-pixel space.  This single transform absorbs kappa,
any remaining sphere-model bias, and minor perspective distortion.

ScreenCorrector
---------------
    corrector = ScreenCorrector()
    corrector.add_sample(raw_px=(rx, ry), target_px=(tx, ty))
    corrector.fit()
    cx, cy = corrector.apply(rx, ry)

run_kappa_phase
---------------
    corrector = run_kappa_phase(est, cam, screen, W, H, win_name,
                                logger=logger)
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


# ── ScreenCorrector ───────────────────────────────────────────────────

class ScreenCorrector:
    """2-D affine correction: raw screen pixel → corrected screen pixel.

    Fits  corrected = A @ [raw_x, raw_y, 1]^T  (A is 2×3)
    via least-squares from (raw_estimate, ground_truth_target) pairs.

    With < 3 samples falls back to a global offset (translation only).
    """

    def __init__(self):
        self._raw: list = []
        self._tgt: list = []
        self._A: Optional[np.ndarray] = None
        self.is_fitted = False

    def add_sample(self, raw_px: tuple, target_px: tuple):
        self._raw.append(raw_px)
        self._tgt.append(target_px)

    def n_samples(self) -> int:
        return len(self._raw)

    def fit(self) -> bool:
        n = len(self._raw)
        if n < 1:
            return False

        raw = np.array(self._raw, dtype=np.float64)
        tgt = np.array(self._tgt, dtype=np.float64)

        if n < 3:
            offset = (tgt - raw).mean(axis=0)
            self._A = np.array([[1., 0., offset[0]],
                                 [0., 1., offset[1]]])
        else:
            X = np.hstack([raw, np.ones((n, 1))])
            coef, _, _, _ = np.linalg.lstsq(X, tgt, rcond=None)
            self._A = coef.T   # (2, 3)

        self.is_fitted = True
        corrected = self.apply_batch(raw)
        errs = np.linalg.norm(corrected - tgt, axis=1)
        print(f"[ScreenCorrector] n={n}  "
              f"residual mean={errs.mean():.1f}px  max={errs.max():.1f}px")
        return True

    def apply(self, sx: float, sy: float) -> tuple:
        if not self.is_fitted or self._A is None:
            return sx, sy
        cx, cy = self._A @ np.array([sx, sy, 1.0])
        return float(cx), float(cy)

    def apply_batch(self, pts: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self._A is None:
            return pts.copy()
        X = np.hstack([pts, np.ones((len(pts), 1))])
        return (self._A @ X.T).T

    def save(self, path: str):
        import joblib
        joblib.dump({"A": self._A, "raw": self._raw, "tgt": self._tgt}, path)
        print(f"[ScreenCorrector] Saved -> {path}")

    @classmethod
    def load(cls, path: str) -> "ScreenCorrector":
        import joblib
        d = joblib.load(path)
        obj = cls()
        obj._A   = d["A"]
        obj._raw = d.get("raw", [])
        obj._tgt = d.get("tgt", [])
        obj.is_fitted = True
        print(f"[ScreenCorrector] Loaded <- {path}")
        return obj


# ── Phase-2 target layout ─────────────────────────────────────────────

def _kappa_targets(W: int, H: int) -> list:
    """9-point 3×3 grid at 15%/50%/85% of screen width and height.

    Deliberately offset from the validation grid (20%/50%/80%) so the
    TPS must generalise to the validation positions rather than merely
    memorise them.  Covers the screen interior well enough for TPS to
    interpolate accurately across the full screen.
    """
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


def _capture_kappa_target(est, cam, screen: ScreenPlane,
                           W: int, H: int, win_name: str,
                           ti: int, tx: int, ty: int, color: tuple,
                           pulse_secs: float, capture_secs: float,
                           logger,
                           total: int = 9,
                           ) -> "tuple[tuple[float,float], list] | None":
    """Show one target, collect mean screen-pixel estimate and per-frame head-local kappa.

    Returns ((mean_raw_x, mean_raw_y), kappa_samples) or None on ESC.
    kappa_samples is a list of (kappa_yaw_deg, kappa_pitch_deg) per valid frame.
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
    kappa_samples = []   # list of (kappa_yaw_deg, kappa_pitch_deg)

    # 3-D target position on the screen plane — used for head-local kappa estimation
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

            # ── Head-local kappa estimation ──────────────────────────
            # Compare the sphere-model's head-local gaze direction with the
            # geometrically expected direction (from eye position to target 3D).
            # The difference is the per-person kappa offset in head-local space.
            if (target_3d is not None
                    and dbg.C_eye_l_mm is not None and dbg.C_eye_r_mm is not None
                    and dbg.R_head is not None):
                C_eye = (dbg.C_eye_l_mm + dbg.C_eye_r_mm) / 2.0
                to_target = target_3d - C_eye
                dist = float(np.linalg.norm(to_target))
                if dist > 10.0:   # sanity: at least 10 mm away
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


def _draw_kappa_bar(canvas, W: int, bar_h: int, ci: int, total: int,
                    color: tuple, collecting: bool):
    cv2.rectangle(canvas, (0, 0), (W, bar_h), (18, 18, 18), -1)
    fill = int((ci / max(total, 1)) * (W - 40))
    col = color if collecting else tuple(c // 2 for c in color)
    cv2.rectangle(canvas, (20, bar_h - 14), (20 + fill, bar_h - 4), col, -1)
    cv2.rectangle(canvas, (20, bar_h - 14), (W - 20, bar_h - 4), (70, 70, 70), 1)
    label = "Collecting..." if collecting else "Look at the dot"
    cv2.putText(canvas, f"Phase 2 - kappa correction  {ci+1}/{total}  {label}",
                (20, bar_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


# ── Public entry point ────────────────────────────────────────────────

def run_kappa_phase(est, cam, screen: ScreenPlane,
                    W: int, H: int, win_name: str,
                    pulse_secs: float = 0.8,
                    capture_secs: float = 3.0,
                    logger: "CalibLogger | None" = None,
                    ) -> "tuple[ScreenCorrector, float, float] | None":
    """Run Phase-2: collect interior fixations and fit screen-space correction.

    Returns (corrector, kappa_yaw_deg, kappa_pitch_deg), or None if ESC was
    pressed or too few samples were collected.

    kappa_yaw_deg / kappa_pitch_deg are the head-local kappa offsets (degrees)
    estimated by comparing sphere-model output with the geometric expectation for
    each target.  Pass these to est.set_head_local_kappa() so the correction is
    applied in head-local space (pose-invariant) rather than only as screen-space TPS.
    """
    targets = _kappa_targets(W, H)
    corrector = ScreenCorrector()
    n_total = len(targets)
    all_kappa_samples: list = []

    print(f"\n=== Phase-2: kappa correction ({n_total} targets) ===")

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
        corrector.add_sample(raw_px=raw_px, target_px=(tx, ty))
        all_kappa_samples.extend(kappa_samples)

    if not corrector.fit():
        return None

    # Aggregate head-local kappa across all targets and frames
    if all_kappa_samples:
        kappa_yaw   = float(np.median([k[0] for k in all_kappa_samples]))
        kappa_pitch = float(np.median([k[1] for k in all_kappa_samples]))
    else:
        kappa_yaw, kappa_pitch = 0.0, 0.0
    print(f"[Kappa] head-local estimate: yaw={kappa_yaw:+.2f}°  pitch={kappa_pitch:+.2f}°"
          f"  (from {len(all_kappa_samples)} frames)")

    # Show correction preview
    _show_correction_result(corrector, targets, W, H, win_name)
    return corrector, kappa_yaw, kappa_pitch


def _show_correction_result(corrector: ScreenCorrector, targets: list,
                             W: int, H: int, win_name: str,
                             duration: float = 3.0):
    canvas = np.zeros((H, W, 3), np.uint8)
    for i, (tx, ty) in enumerate(targets):
        raw_px = corrector._raw[i]
        cor_px = corrector.apply(*raw_px)
        col_raw = (80, 80, 255)
        col_cor = (0, 220, 80)
        cv2.circle(canvas, (tx, ty), 16, (140, 140, 140), 2)
        cv2.circle(canvas, (int(raw_px[0]), int(raw_px[1])), 8, col_raw, -1)
        cv2.circle(canvas, (int(cor_px[0]), int(cor_px[1])), 8, col_cor, -1)
        cv2.line(canvas, (int(raw_px[0]), int(raw_px[1])),
                 (int(cor_px[0]), int(cor_px[1])), (200, 200, 200), 1)

    cv2.putText(canvas,
                "Phase-2 done  grey=target  blue=raw  green=corrected",
                (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
    cv2.putText(canvas, "Starting tracking...",
                (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 220, 100), 1)
    cv2.imshow(win_name, canvas)
    t0 = time.time()
    while time.time() - t0 < duration:
        if cv2.waitKey(30) & 0xFF == 27:
            break
