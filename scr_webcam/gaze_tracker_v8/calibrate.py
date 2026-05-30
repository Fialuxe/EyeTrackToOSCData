"""
Geometric screen calibration (calibrate) — v8
===============================================
Replaces Ridge regression with a fully geometric pipeline:

  Phase 1: Corner fixation capture
    → User looks at 4 (or more) screen corners sequentially.
    → For each corner, binocular ray intersection yields a 3-D fixation
      point in camera-metric space (mm).

  Phase 2: ScreenPlane.fit()
    → Fits the monitor plane and screen coordinate basis from the
      accumulated 3-D corner positions.

  No κ-angle phase needed — κ is implicitly absorbed because we
  calibrate with the same systematically-offset rays we use for tracking.

Called from main.main() during the calibration phase.
"""

import cv2
import numpy as np
import time
import math

try:
    from . import config
    from .screen import ScreenPlane, binocular_intersect, GazeRay
    from .render import put_text_ja, draw_head_pose_hud
except ImportError:
    import config
    from screen import ScreenPlane, binocular_intersect, GazeRay
    from render import put_text_ja, draw_head_pose_hud


# ──────────────────────────────────────────────────────────────────────
# Corner definition
# ──────────────────────────────────────────────────────────────────────
def build_corner_targets(W: int, H: int, margin: float = 0.05,
                          extra_center: bool = True) -> list[tuple[int, int]]:
    """Return the calibration target positions in screen pixels.

    Always includes the 4 corners.  With extra_center=True a central point
    is added so convergence-angle noise can be checked against a known depth.

    Order: TL → TR → BR → BL → (centre)
    """
    mx = int(W * margin)
    my = int(H * margin)
    corners = [
        (mx,      my),       # TL
        (W - mx,  my),       # TR
        (W - mx,  H - my),   # BR
        (mx,      H - my),   # BL
    ]
    if extra_center:
        corners.append((W // 2, H // 2))
    return corners


# ──────────────────────────────────────────────────────────────────────
# Head-pose gate (reused from v7 pattern)
# ──────────────────────────────────────────────────────────────────────
def wait_for_face_countdown(est, cam, W: int, H: int, win_name: str,
                             dur: float = 2.0) -> bool:
    """Block until a face is detected and stable for `dur` seconds."""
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
            t = el / dur
            ease = t * t * (3 - 2 * t)
            cv2.ellipse(canvas, (W // 2, H // 2), (55, 55), 0,
                        -90, -90 + int(360 * (1 - ease)), (0, 220, 80), -1)
            cv2.putText(canvas, "Hold still...", (W // 2 - 100, H // 2 + 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
        else:
            fd_start = None
            cv2.putText(canvas, "Face not detected",
                        (W // 2 - 200, H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50, 50, 255), 3)
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return False


# ──────────────────────────────────────────────────────────────────────
# Corner capture
# ──────────────────────────────────────────────────────────────────────
_CORNER_COLORS = [
    (0, 220, 80),    # TL  green
    (80, 180, 255),  # TR  blue
    (255, 160, 60),  # BR  orange
    (255, 80, 180),  # BL  pink
    (200, 200, 200), # centre  grey
]

_CORNER_LABELS_EN = ["TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT", "CENTER"]
_CORNER_LABELS_JA = ["左上", "右上", "右下", "左下", "中央"]


def _draw_top_bar(canvas, W: int, bar_h: int, ci: int, total: int,
                  label: str, color: tuple, collecting: bool):
    cv2.rectangle(canvas, (0, 0), (W, bar_h), (18, 18, 18), -1)
    fill = int((ci / max(total, 1)) * (W - 40))
    col = color if collecting else tuple(c // 2 for c in color)
    cv2.rectangle(canvas, (20, bar_h - 18), (20 + fill, bar_h - 6), col, -1)
    cv2.rectangle(canvas, (20, bar_h - 18), (W - 20, bar_h - 6), (70, 70, 70), 1)
    put_text_ja(canvas, label, (20, bar_h - 38), 18, (220, 220, 220))
    counter = f"{ci + 1}/{total}"
    (tw, _), _ = cv2.getTextSize(counter, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
    cv2.putText(canvas, counter, (W - tw - 40, bar_h - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 220, 255), 1)


def capture_corners(est, cam, screen: ScreenPlane,
                    W: int, H: int, win_name: str,
                    targets: list[tuple[int, int]],
                    pulse_secs: float = 0.8,
                    capture_secs: float = 2.0,
                    min_frames: int = 15,
                    max_vergence_dist_mm: float = 40.0,
                    top_bar_px: int = 56) -> bool:
    """Show each calibration target, collect binocular fixation samples.

    For each target point:
      1. Pulse animation (``pulse_secs``) — user moves gaze to the dot.
      2. Capture phase (``capture_secs``) — binocular intersections collected.

    Returns True on success, False if user pressed ESC.
    """
    total = len(targets)

    for ci, (tx, ty) in enumerate(targets):
        color = _CORNER_COLORS[ci % len(_CORNER_COLORS)]
        label_ja = _CORNER_LABELS_JA[ci % len(_CORNER_LABELS_JA)]
        label_en = _CORNER_LABELS_EN[ci % len(_CORNER_LABELS_EN)]

        for attempt in range(3):
            # ── Pulse phase ──────────────────────────────────────────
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
                r_ = 12 + int(12 * abs(math.sin(math.pi * dt / 0.5)))
                cv2.circle(canvas, (tx, ty), r_, color, -1)
                _draw_top_bar(canvas, W, top_bar_px, ci, total,
                              f"{label_ja} へ視線を向けてください", color, False)
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == 27:
                    return False

            # ── Capture phase ────────────────────────────────────────
            cs = time.time()
            n_captured = 0
            while True:
                dt = time.time() - cs
                if dt > capture_secs:
                    break
                frame = cam.read()
                if frame is None:
                    continue
                canvas = np.zeros((H, W, 3), np.uint8)
                feat, blink, dbg = est.process(frame)

                if feat is not None and not blink and dbg and dbg.gaze_rays is not None:
                    rays = dbg.gaze_rays
                    pt3d, dist = binocular_intersect(rays.left, rays.right)
                    screen.add_corner_sample(tx, ty, pt3d, dist,
                                             max_vergence_dist_mm)
                    if dist <= max_vergence_dist_mm:
                        n_captured += 1

                if dbg:
                    draw_head_pose_hud(canvas, dbg.head_yaw, dbg.head_pitch)

                cv2.circle(canvas, (tx, ty), 18, color, -1)
                ease = (dt / capture_secs) ** 2 * (3 - 2 * (dt / capture_secs))
                cv2.ellipse(canvas, (tx, ty), (36, 36), 0,
                            -90, -90 + int(360 * (1 - ease)), (255, 255, 255), 3)
                cv2.putText(canvas, f"{n_captured}f",
                            (tx + 44, ty + 50 if ty < H - 60 else ty - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
                _draw_top_bar(canvas, W, top_bar_px, ci, total,
                              f"{label_ja} ({label_en}) を見続けてください", color, True)
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == 27:
                    return False

            if n_captured >= min_frames:
                print(f"  [{label_en}] ({tx},{ty})  {n_captured} frames captured")
                break
            else:
                print(f"  [{label_en}] ({tx},{ty})  only {n_captured} frames "
                      f"(need {min_frames}), retrying…")
                retry_canvas = np.zeros((H, W, 3), np.uint8)
                cv2.putText(retry_canvas,
                            "Too few frames — adjust and retry",
                            (W // 2 - 300, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 255), 2)
                cv2.imshow(win_name, retry_canvas)
                cv2.waitKey(1000)
        else:
            print(f"  [{label_en}] failed after 3 attempts — aborting calibration")
            return False

    return True


# ──────────────────────────────────────────────────────────────────────
# Full calibration session runner
# ──────────────────────────────────────────────────────────────────────
def run_geometric_calibration(est, cam, W: int, H: int,
                               win_name: str,
                               margin: float = 0.05,
                               pulse_secs: float = 0.8,
                               capture_secs: float = 2.0,
                               min_frames: int = 15,
                               extra_center: bool = True,
                               max_vergence_dist_mm: float = 40.0,
                               ) -> "ScreenPlane | None":
    """Run the full v8 geometric calibration.

    Returns a fitted ScreenPlane on success, or None on failure/ESC.
    """
    screen = ScreenPlane(screen_w_px=W, screen_h_px=H)
    targets = build_corner_targets(W, H, margin=margin,
                                   extra_center=extra_center)

    print(f"\n=== Geometric Calibration v8 ===")
    print(f"  Targets: {len(targets)}  (4 corners"
          + (" + centre)" if extra_center else ")"))

    if not wait_for_face_countdown(est, cam, W, H, win_name):
        return None

    ready_canvas = np.zeros((H, W, 3), np.uint8)
    put_text_ja(ready_canvas, "キャリブレーション開始！",
                (W // 2 - 200, H // 2 - 20), 36, (0, 220, 80))
    cv2.putText(ready_canvas,
                "Look at each dot when it appears and hold still.",
                (W // 2 - 340, H // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 1)
    cv2.imshow(win_name, ready_canvas)
    cv2.waitKey(1200)

    ok = capture_corners(est, cam, screen, W, H, win_name, targets,
                         pulse_secs=pulse_secs, capture_secs=capture_secs,
                         min_frames=min_frames,
                         max_vergence_dist_mm=max_vergence_dist_mm)
    if not ok:
        return None

    # Fit using the 4 true corners only (centre is informational)
    corner_targets = targets[:4]
    n_ready = sum(
        1 for t in corner_targets
        if len(screen._samples.get((float(t[0]), float(t[1])), type('', (), {'points_3d': []})()).points_3d) >= min_frames
    )
    # Actually check properly:
    n_ready = screen.n_corners_ready(min_samples=min_frames)
    print(f"\n=== Fitting screen plane  ({n_ready} corners ready) ===")

    training_canvas = np.zeros((H, W, 3), np.uint8)
    cv2.putText(training_canvas, "Fitting screen plane…",
                (W // 2 - 200, H // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.imshow(win_name, training_canvas)
    cv2.waitKey(1)

    success = screen.fit(min_samples=min_frames)
    if not success:
        fail_canvas = np.zeros((H, W, 3), np.uint8)
        cv2.putText(fail_canvas,
                    "Calibration failed — run again with --calibrate",
                    (W // 2 - 380, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50, 50, 255), 2)
        cv2.imshow(win_name, fail_canvas)
        cv2.waitKey(3000)
        return None

    return screen


# ──────────────────────────────────────────────────────────────────────
# Accuracy display
# ──────────────────────────────────────────────────────────────────────
def show_calibration_accuracy(screen: ScreenPlane, W: int, H: int,
                               win_name: str, duration: float = 3.5):
    """Display reprojection errors for each calibrated corner."""
    canvas = np.zeros((H, W, 3), np.uint8)
    errors = screen.reprojection_errors()
    total_err = 0.0

    for d in errors:
        tx, ty = d["target"]
        px, py = d["predicted"]
        err = d["error_px"]
        total_err += err
        col = (0, 220, 80) if err < 60 else (50, 50, 255)
        cv2.circle(canvas, (int(tx), int(ty)), 14, (180, 180, 180), 2)
        cv2.circle(canvas, (int(px), int(py)), 8, col, -1)
        cv2.line(canvas, (int(tx), int(ty)), (int(px), int(py)), col, 1)
        cv2.putText(canvas, f"{err:.0f}px",
                    (int(px) + 10, int(py) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    n = max(len(errors), 1)
    cv2.putText(canvas,
                f"Mean reproj: {total_err/n:.1f}px   circle=target  dot=pred",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    cv2.putText(canvas, "Starting tracking…",
                (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 220, 100), 1)

    # Also show estimated physical screen size
    u_len = screen._u_len; v_len = screen._v_len
    phys_w = u_len * W; phys_h = v_len * H
    diag_mm = math.hypot(phys_w, phys_h)
    diag_in = diag_mm / 25.4
    cv2.putText(canvas,
                f"Est. screen: {phys_w:.0f}x{phys_h:.0f}mm  ({diag_in:.1f}\")",
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 200, 255), 1)

    t0 = time.time()
    while time.time() - t0 < duration:
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(30) & 0xFF == 27:
            break
