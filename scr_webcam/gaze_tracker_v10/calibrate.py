"""
Geometric screen calibration (calibrate) — v10
================================================
v10 adds Tobii-like burst animation to the cursor calibration flow:
  - Shrinking outer ring during capture phase (visual countdown).
  - Multi-ring ripple expansion on point success (Tobii-style burst).

v9 change (Q3): uses binocular_intersect for true 3-D fixation points
instead of projecting the mean gaze ray to Z=0.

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
    from .screen import ScreenPlane, mean_gaze_ray, GazeRay, binocular_intersect
    from .render import put_text_ja, draw_head_pose_hud
    from .calib_logger import CalibLogger
except ImportError:
    import config
    from screen import ScreenPlane, mean_gaze_ray, GazeRay, binocular_intersect
    from render import put_text_ja, draw_head_pose_hud
    from calib_logger import CalibLogger


def _ray_to_3d_binocular(rays, max_dist_mm: float = 80.0):
    """Find the 3-D fixation point via binocular ray intersection (Q3).

    Uses the true left/right gaze ray origins (IPD offset) for accurate
    triangulation.  Falls back to mean-ray Z=0 projection when vergence
    distance is too large (noisy / one-eye-only frames).

    Args:
        rays:        GazeRays with .left and .right GazeRay members.
        max_dist_mm: Maximum allowed vergence distance (mm).  Frames where
                     the two closest-approach points are further apart than
                     this threshold are rejected (too noisy).

    Returns:
        np.ndarray (3,) fixation point in camera-mm, or None.
    """
    # Primary path: binocular triangulation.
    # The screen is at Z≈0 (camera plane) in this coordinate system.
    # For screen-distance viewing (~600mm), the two eye rays converge near Z=0,
    # so binocular_intersect returns a fixation point close to the screen.
    pt3d, dist = binocular_intersect(rays.left, rays.right)
    if dist <= max_dist_mm:
        return pt3d

    # Fallback: mean ray projected to Z=0 (screen plane)
    ray = mean_gaze_ray(rays)
    if ray is None:
        return None
    dz = ray.direction[2]
    if abs(dz) < 0.05:
        return None
    t = -ray.origin[2] / dz
    if t <= 0:
        return None
    return ray.at(t)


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
                    top_bar_px: int = 56,
                    logger: "CalibLogger | None" = None) -> bool:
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
            n_rejected = 0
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
                    pt3d = _ray_to_3d_binocular(dbg.gaze_rays, max_vergence_dist_mm)
                    accepted = pt3d is not None
                    if accepted:
                        screen.add_corner_sample(tx, ty, pt3d, 0.0, 0.0)
                        n_captured += 1
                    else:
                        n_rejected += 1
                    if logger is not None:
                        logger.log_frame(ci, label_en, tx, ty,
                                         dbg, pt3d, None, accepted)
                elif logger is not None and feat is not None and not blink and dbg is not None:
                    logger.log_frame(ci, label_en, tx, ty,
                                     dbg, None, None, False)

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
                if logger is not None:
                    key = (float(tx), float(ty))
                    s = screen._samples.get(key)
                    mean_3d = s.mean_3d() if s and s.points_3d else None
                    std_3d  = s.std_3d()  if s and s.points_3d else 0.0
                    logger.log_corner_summary(ci, label_en, tx, ty,
                                              n_captured, n_rejected,
                                              mean_3d, std_3d)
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
                               logger: "CalibLogger | None" = None,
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
                         max_vergence_dist_mm=max_vergence_dist_mm,
                         logger=logger)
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
    if success:
        screen.fit_homography(min_samples=min_frames)
    if success and logger is not None:
        logger.log_fit_result(screen)
        logger.log_reprojection(screen.reprojection_errors())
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
# Game-like cursor-follow calibration
# ──────────────────────────────────────────────────────────────────────

# 15 target positions as screen fractions (x, y).
# Spiral-outward order: center → inner ring → corners → edges
_CURSOR_TARGET_FRACS = [
    (0.50, 0.50),                               # 0  centre
    (0.25, 0.25), (0.75, 0.25),                 # 1-2  inner top
    (0.75, 0.75), (0.25, 0.75),                 # 3-4  inner bottom
    (0.05, 0.05), (0.95, 0.05),                 # 5-6  corners top
    (0.95, 0.95), (0.05, 0.95),                 # 7-8  corners bottom
    (0.50, 0.05), (0.95, 0.28),                 # 9-10 top-mid, right-high
    (0.95, 0.72), (0.50, 0.95),                 # 11-12 right-low, bottom-mid
    (0.05, 0.72), (0.05, 0.28),                 # 13-14 left-low, left-high
]


def _hsv_to_bgr(h: int, s: int = 210, v: int = 255) -> tuple:
    """Quick HSV→BGR for OpenCV (h in [0,179])."""
    arr = cv2.cvtColor(
        np.array([[[h, s, v]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)
    b, g, r = int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2])
    return (b, g, r)


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def run_cursor_calibration(
        est, cam, W: int, H: int, win_name: str,
        move_secs: float   = None,
        wait_secs: float   = None,
        capture_secs: float = None,
        flash_secs: float  = None,
        min_frames: int    = None,
        max_vergence_dist_mm: float = 40.0,
        logger = None,
) -> "ScreenPlane | None":
    """Game-like cursor-follow calibration.

    A dot moves smoothly across 15 positions covering the whole screen.
    The user follows it with their eyes; gaze samples are captured
    automatically when the dot is stationary.

    Returns a fitted ScreenPlane (with homography) or None on ESC.
    """
    move_secs    = move_secs    or config.CURSOR_CALIB_MOVE_SECS
    wait_secs    = wait_secs    or config.CURSOR_CALIB_WAIT_SECS
    capture_secs = capture_secs or config.CURSOR_CALIB_CAPTURE_SECS
    flash_secs   = flash_secs   or config.CURSOR_CALIB_FLASH_SECS
    min_frames   = min_frames   or config.CURSOR_CALIB_MIN_FRAMES

    targets = [(int(fx * W), int(fy * H)) for fx, fy in _CURSOR_TARGET_FRACS]
    N = len(targets)
    screen = ScreenPlane(screen_w_px=W, screen_h_px=H)

    # ── Intro screen ──────────────────────────────────────────────────
    intro = np.zeros((H, W, 3), np.uint8)
    put_text_ja(intro, "ドットを目で追ってください",
                (W // 2 - 240, H // 2 - 30), 32, (80, 200, 255))
    cv2.putText(intro, "Follow the dot with your eyes.  Starting in 2s...",
                (W // 2 - 320, H // 2 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1)
    cv2.imshow(win_name, intro)
    cv2.waitKey(2000)

    # ── State machine ────────────────────────────────────────────────
    # States: MOVING → WAITING → CAPTURING → FLASH
    state       = 'MOVING'
    t_state     = 0.0
    t_last      = time.time()
    target_idx  = 0
    n_captured  = 0
    n_retries   = 0

    dot_x = float(W // 2)
    dot_y = float(H // 2)
    move_src_x, move_src_y = dot_x, dot_y

    # Particles: list of [cx, cy, radius, alpha, color, delay_secs]
    # delay_secs > 0 → ring waits before starting to expand (staggered ripple)
    particles: list = []

    captured_pos: list[tuple] = []   # positions already captured (for ghost dots)

    print(f"\n=== Cursor Calibration ({N} targets) ===")

    while True:
        # ── Timing ────────────────────────────────────────────────────
        now = time.time()
        dt  = min(now - t_last, 0.05)   # cap at 50ms (handles freeze)
        t_last = now
        t_state += dt

        # ── Camera frame ──────────────────────────────────────────────
        frame = cam.read()
        if frame is None:
            cv2.waitKey(1); continue

        feat, blink, dbg = est.process(frame)
        tx, ty = targets[target_idx]
        hue = (target_idx * 12) % 180
        color = _hsv_to_bgr(hue)

        # ── State transitions ─────────────────────────────────────────
        if state == 'MOVING':
            t = _ease_out_cubic(t_state / move_secs)
            dot_x = move_src_x + (tx - move_src_x) * t
            dot_y = move_src_y + (ty - move_src_y) * t
            if t_state >= move_secs:
                dot_x, dot_y = float(tx), float(ty)
                state = 'WAITING'; t_state = 0.0

        elif state == 'WAITING':
            if t_state >= wait_secs:
                state = 'CAPTURING'; t_state = 0.0; n_captured = 0

        elif state == 'CAPTURING':
            if feat is not None and not blink and dbg and dbg.gaze_rays:
                pt3d = _ray_to_3d_binocular(dbg.gaze_rays, max_vergence_dist_mm)
                if pt3d is not None:
                    screen.add_corner_sample(tx, ty, pt3d,
                                             0.0, max_vergence_dist_mm)
                    n_captured += 1
            if t_state >= capture_secs:
                if n_captured >= min_frames:
                    state = 'FLASH'; t_state = 0.0
                    captured_pos.append((int(dot_x), int(dot_y)))
                    print(f"  [{target_idx+1}/{N}] ({tx},{ty})  "
                          f"{n_captured} frames  ✓")
                    # Tobii burst: 3 staggered ripple rings
                    for i in range(3):
                        particles.append([dot_x, dot_y, 4.0, 1.0, color, i * 0.07])
                else:
                    n_retries += 1
                    if n_retries >= 3:
                        print(f"  [{target_idx+1}/{N}] ({tx},{ty})  "
                              f"skipped after 3 retries")
                        state = 'FLASH'; t_state = 0.0
                        captured_pos.append((int(dot_x), int(dot_y)))
                    else:
                        print(f"  [{target_idx+1}/{N}] only {n_captured} frames, retry {n_retries}")
                        t_state = 0.0; n_captured = 0

        elif state == 'FLASH':
            if t_state >= flash_secs:
                target_idx += 1
                if target_idx >= N:
                    break
                move_src_x, move_src_y = dot_x, dot_y
                n_retries = 0
                state = 'MOVING'; t_state = 0.0

        # ── Update particles ──────────────────────────────────────────
        alive = []
        for p in particles:
            if p[5] > 0:
                p[5] = max(0.0, p[5] - dt)   # count down start delay
            else:
                p[2] += dt * 200   # grow radius
                p[3] -= dt * 2.5   # fade
            if p[3] > 0:
                alive.append(p)
        particles = alive

        # ── Draw ──────────────────────────────────────────────────────
        canvas = np.full((H, W, 3), (20, 20, 20), dtype=np.uint8)

        # Ghost dots (already captured)
        for gx, gy in captured_pos:
            cv2.circle(canvas, (gx, gy), 8, (0, 160, 80), -1)
            cv2.circle(canvas, (gx, gy), 8, (0, 255, 120), 1)

        # Particles (Tobii ripple rings)
        for p in particles:
            px_, py_, pr_, pa_, pc_ = p[0], p[1], p[2], p[3], p[4]
            if p[5] > 0:
                continue  # not yet started
            alpha = max(0.0, pa_)
            thickness = max(1, int(3 * alpha))
            c = tuple(int(ch * alpha) for ch in pc_)
            cv2.circle(canvas, (int(px_), int(py_)), int(pr_), c, thickness)

        # Flash overlay
        if state == 'FLASH':
            flash_a = max(0.0, 1.0 - t_state / flash_secs) * 0.4
            overlay = canvas.copy()
            overlay[:] = (255, 255, 255)
            cv2.addWeighted(overlay, flash_a, canvas, 1 - flash_a, 0, canvas)

        # Main dot
        cx_, cy_ = int(dot_x), int(dot_y)
        if state == 'WAITING':
            # Pulsing outer ring while user settles
            pulse = 1.0 + 0.15 * math.sin(now * 8)
            cv2.circle(canvas, (cx_, cy_), int(46 * pulse), color, 2)

        if state == 'CAPTURING':
            prog = min(t_state / capture_secs, 1.0)
            # Tobii shrinking outer ring: counts down from 60px to 22px
            shrink_r = int(60 - 38 * prog)
            cv2.circle(canvas, (cx_, cy_), shrink_r, color, 2)
            # Progress arc (thin, inside the shrinking ring)
            end_angle = -90 + int(360 * prog)
            cv2.ellipse(canvas, (cx_, cy_), (38, 38), 0,
                        -90, end_angle, color, 3)

        if state == 'MOVING':
            cv2.circle(canvas, (cx_, cy_), 28, color, 2)

        cv2.circle(canvas, (cx_, cy_), 22, color, -1)
        cv2.circle(canvas, (cx_, cy_), 6, (255, 255, 255), -1)

        # Head-pose HUD
        if dbg:
            draw_head_pose_hud(canvas, dbg.head_yaw, dbg.head_pitch)

        # Progress bar (top)
        bar_h = 36
        cv2.rectangle(canvas, (0, 0), (W, bar_h), (30, 30, 30), -1)
        seg_w = (W - 40) // N
        for i in range(N):
            bx = 20 + i * seg_w
            col_seg = _hsv_to_bgr((i * 12) % 180) if i < len(captured_pos) else (55, 55, 55)
            cv2.rectangle(canvas, (bx + 1, 6), (bx + seg_w - 2, bar_h - 6), col_seg, -1)
        cv2.putText(canvas,
                    f"{len(captured_pos)}/{N} captured  |  "
                    f"{'tracking' if feat is not None else 'no face'}",
                    (W - 350, bar_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

        cv2.imshow(win_name, canvas)
        if cv2.waitKey(16) & 0xFF == 27:
            return None

    # ── Fit ───────────────────────────────────────────────────────────
    print(f"\n=== Fitting ({screen.n_corners_ready(min_samples=3)} targets ready) ===")
    success = screen.fit(min_samples=3)
    if success:
        screen.fit_homography(min_samples=3)
    if not success:
        cv2.putText(np.zeros((H, W, 3), np.uint8),
                    "Calibration failed.", (W // 2 - 200, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 50, 255), 2)
        cv2.waitKey(2000)
        return None

    # Done screen
    done_canvas = np.full((H, W, 3), (20, 20, 20), dtype=np.uint8)
    for gx, gy in captured_pos:
        cv2.circle(done_canvas, (gx, gy), 10, (0, 220, 100), -1)
    put_text_ja(done_canvas, "キャリブレーション完了！",
                (W // 2 - 200, H // 2 - 20), 36, (80, 255, 160))
    cv2.putText(done_canvas,
                f"Captured {len(captured_pos)} points — starting tracking",
                (W // 2 - 300, H // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1)
    cv2.imshow(win_name, done_canvas)
    cv2.waitKey(1500)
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
