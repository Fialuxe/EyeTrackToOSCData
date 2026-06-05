# =============================================================================
# file    : render.py
# role    : Debug visualisations drawn over the camera frame or in a separate
#           3-D geometry window.  Used only when --debug / --mesh / --iris
#           flags are passed.  No gaze logic lives here.
#
# functions:
#   draw_face_mesh(frame, dbg, w, h)
#       Draws MediaPipe landmark contours + iris rings on the camera frame.
#
#   draw_iris_sphere(frame, dbg)
#       Draws detected iris circles and sphere-model gaze arrows per eye.
#       Also draws the head-forward arrow on the nose bridge.
#
#   draw_debug_panel(frame, dbg, gx, gy, state, drift_px)
#       Semi-transparent text HUD: HEAD / SPHERE / IRIS / SCREEN / EAR /
#       STATE / OCCL values.  Two compass widgets (HEAD and EYE direction).
#
#   draw_geometry_view(screen, dbg, gx_frac, gy_frac) → np.ndarray
#       Renders a freely-orbitable 3-D scene in a NEW image:
#       webcam origin, screen quad, eye centres, gaze rays, gaze hit point.
#       Orbit with keys J/L (yaw), I/K (pitch), [/] (zoom), O (reset).
#
#   orbit_handle_key(key) → bool
#       Call from main loop with cv2.waitKey() result to update orbit state.
#
# used_by : main.py _tracking_loop() (conditional on args.debug/mesh/iris)
# =============================================================================
"""
GazeTracker v12 — render.py
============================
Debug drawing utilities ported and adapted from v11.

Functions:
  draw_face_mesh      : MediaPipe landmark overlay on the camera frame
  draw_iris_sphere    : iris circles + sphere-model gaze arrows
  draw_debug_panel    : semi-transparent text HUD (head/eye angles, quality)
  draw_geometry_view  : 3-D orbiting scene view (cam / user / screen)
                        Returns a new image for a separate CV window.

Orbit state is module-level; call orbit_handle_key(key) from the main loop.
"""

import cv2
import math
import numpy as np

try:
    from .estimate import FACEMESH_CONTOURS, FACEMESH_IRISES
except ImportError:
    from estimate import FACEMESH_CONTOURS, FACEMESH_IRISES

# Pre-build index arrays once at import time
_CONTOUR_IDX = np.array(list(FACEMESH_CONTOURS), dtype=np.int32)
_IRIS_IDX    = np.array(list(FACEMESH_IRISES),   dtype=np.int32)

# ── Orbit state (updated by orbit_handle_key) ─────────────────────────
_orbit = {
    "yaw":    math.radians(-30.0),
    "pitch":  math.radians(-20.0),
    "radius": 1800.0,
    "fov":    50.0,
}

def orbit_handle_key(key: int) -> bool:
    """Process a key code. Returns True if a redraw is needed."""
    step = math.radians(5.0)
    if key == ord('j'): _orbit["yaw"]    -= step
    elif key == ord('l'): _orbit["yaw"]  += step
    elif key == ord('i'): _orbit["pitch"] -= step
    elif key == ord('k'): _orbit["pitch"] += step
    elif key == ord('['): _orbit["radius"] *= 1.15
    elif key == ord(']'): _orbit["radius"] /= 1.15
    elif key == ord('o'):  # reset
        _orbit.update(yaw=math.radians(-30.0), pitch=math.radians(-20.0),
                      radius=1800.0, fov=50.0)
    else:
        return False
    return True


# ── Face mesh ─────────────────────────────────────────────────────────

def draw_face_mesh(frame, dbg, img_w: int, img_h: int, alpha: float = 0.55):
    """Draw MediaPipe landmark contours and iris rings on *frame* (in-place)."""
    if dbg is None or dbg.landmarks is None:
        return
    lm = dbg.landmarks
    h, w = frame.shape[:2]
    pts = np.array([[int(l.x * img_w), int(l.y * img_h)] for l in lm], dtype=np.int32)
    overlay = frame.copy()

    valid_c = _CONTOUR_IDX[(_CONTOUR_IDX < len(pts)).all(axis=1)]
    for i, j in valid_c:
        cv2.line(overlay, tuple(pts[i]), tuple(pts[j]), (0, 200, 60), 1, cv2.LINE_AA)

    valid_ir = _IRIS_IDX[(_IRIS_IDX < len(pts)).all(axis=1)]
    for i, j in valid_ir:
        cv2.line(overlay, tuple(pts[i]), tuple(pts[j]), (0, 220, 220), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


# ── Iris + sphere overlay ─────────────────────────────────────────────

def draw_iris_sphere(frame, dbg):
    """Draw iris boundary circles and sphere-model gaze arrows for both eyes."""
    if dbg is None:
        return
    h, w = frame.shape[:2]
    for (cx, cy, r, sdbg), col in [
        ((dbg.iris_cx_l, dbg.iris_cy_l, dbg.iris_r_l, dbg.sphere_dbg_l), (0, 255, 255)),
        ((dbg.iris_cx_r, dbg.iris_cy_r, dbg.iris_r_r, dbg.sphere_dbg_r), (0, 200, 255)),
    ]:
        px_cx = int(cx); px_cy = int(cy); px_r = max(2, int(r))
        cv2.circle(frame, (px_cx, px_cy), px_r, col, 1, cv2.LINE_AA)
        cv2.circle(frame, (px_cx, px_cy), 3, col, -1, cv2.LINE_AA)
        if sdbg and 'gaze_cam' in sdbg:
            gc = sdbg['gaze_cam']
            ray = 80
            ex = px_cx + int(gc[0] * ray)
            ey = px_cy + int(gc[1] * ray)
            cv2.arrowedLine(frame, (px_cx, px_cy), (ex, ey),
                            (200, 80, 255), 3, cv2.LINE_AA, tipLength=0.3)
        if sdbg:
            yaw_v   = sdbg.get('yaw', 0)
            pitch_v = sdbg.get('pitch', 0)
            model_v = sdbg.get('model', '?')
            cv2.putText(frame, f"{model_v} y={yaw_v:+.1f} p={pitch_v:+.1f}",
                        (px_cx - 40, px_cy - px_r - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # Head pose forward arrow on nose bridge
    if dbg.landmarks is not None and dbg.R_head is not None:
        nose = dbg.landmarks[168]
        nx = int(nose.x * w); ny = int(nose.y * h)
        h_out = -dbg.R_head[:, 2]
        ray_h = 100
        hex_ = nx + int(h_out[0] * ray_h)
        hey_ = ny + int(h_out[1] * ray_h)
        cv2.arrowedLine(frame, (nx, ny), (hex_, hey_),
                        (100, 255, 100), 3, cv2.LINE_AA, tipLength=0.25)
        cv2.circle(frame, (nx, ny), 5, (100, 255, 100), -1, cv2.LINE_AA)


# ── Text debug panel ──────────────────────────────────────────────────

def draw_debug_panel(frame, dbg, gx_frac: float, gy_frac: float,
                      state: str, drift_px: float = 0.0):
    """Render a semi-transparent info panel in the top-left of *frame*."""
    if dbg is None:
        return
    h, w = frame.shape[:2]
    pw = 430
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (pw, 365), (10, 10, 10), -1)
    cv2.addWeighted(ov, 0.60, frame, 0.40, 0, frame)

    def put(txt, row, col=(220, 220, 220)):
        cv2.putText(frame, txt, (10, 24 + row * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)

    yok = abs(dbg.head_yaw) < 45; pok = abs(dbg.head_pitch) < 45
    put(f"HEAD   yaw={dbg.head_yaw:+6.1f} pitch={dbg.head_pitch:+6.1f} roll={dbg.head_roll:+5.1f}",
        0, (100, 255, 100) if yok and pok else (80, 80, 255))
    put(f"SPHERE L  yaw={dbg.sphere_yaw_l:+6.1f} pitch={dbg.sphere_pitch_l:+6.1f}"
        f"  [{dbg.sphere_dbg_l.get('model', '?') if dbg.sphere_dbg_l else '?'}]",
        1, (0, 255, 200))
    put(f"SPHERE R  yaw={dbg.sphere_yaw_r:+6.1f} pitch={dbg.sphere_pitch_r:+6.1f}"
        f"  [{dbg.sphere_dbg_r.get('model', '?') if dbg.sphere_dbg_r else '?'}]",
        2, (0, 200, 255))
    put(f"vergence={dbg.vergence:+5.1f}",
        3, (255, 200, 80))
    put(f"IRIS   L r={dbg.iris_r_l:.1f}px  R r={dbg.iris_r_r:.1f}px"
        f"  qual L={dbg.eye_quality_l:.2f} R={dbg.eye_quality_r:.2f}",
        4, (160, 160, 160))
    put(f"SCREEN x={gx_frac:+6.3f}  y={gy_frac:+6.3f}"
        f"  Z={dbg.Z_mm:.0f}mm",
        5, (200, 200, 100) if 0 <= gx_frac <= 1 and 0 <= gy_frac <= 1 else (80, 80, 255))
    blink = "BLINK" if dbg.is_blinking else "open"
    put(f"EAR    {dbg.ear:.3f}  {blink}  drift={drift_px:.0f}px",
        6, (80, 80, 255) if dbg.is_blinking else (180, 180, 180))
    put(f"STATE  {state}  trust h={dbg.eye_trust_h:.2f} v={dbg.eye_trust_v:.2f}",
        7, (0, 255, 0) if state == "CALIBRATED" else (0, 165, 255))
    put(f"OCCL   L r={dbg.occl_ratio_l:.2f}(+{dbg.bias_px_l:.1f}px)"
        f"  R r={dbg.occl_ratio_r:.2f}(+{dbg.bias_px_r:.1f}px)",
        8, (200, 150, 80))

    # Compass widgets
    for cx_w, cy_w, yaw_v, pitch_v, lbl, col in [
        (w - 110, 110, dbg.head_yaw, dbg.head_pitch, "HEAD", (100, 255, 100)),
        (w - 110, 270,
         (dbg.sphere_yaw_l + dbg.sphere_yaw_r) / 2,
         (dbg.sphere_pitch_l + dbg.sphere_pitch_r) / 2,
         "EYE", (0, 220, 255)),
    ]:
        cv2.circle(frame, (cx_w, cy_w), 60, (40, 40, 40), -1)
        cv2.circle(frame, (cx_w, cy_w), 60, col, 1)
        dx = int(math.sin(math.radians(yaw_v))   * 60 * 0.8)
        dy = int(math.sin(math.radians(pitch_v)) * 60 * 0.8)
        cv2.arrowedLine(frame, (cx_w, cy_w), (cx_w + dx, cy_w + dy), col, 2, tipLength=0.3)
        cv2.circle(frame, (cx_w, cy_w), 4, (255, 255, 255), -1)
        cv2.putText(frame, lbl,
                    (cx_w - 60, cy_w + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        cv2.putText(frame, f"y{yaw_v:+.0f} p{pitch_v:+.0f}",
                    (cx_w - 60, cy_w + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)


# ── 3-D orbit geometry view ───────────────────────────────────────────

def draw_geometry_view(screen, dbg,
                        gx_frac: "float | None" = None,
                        gy_frac: "float | None" = None,
                        canvas_w: int = 800,
                        canvas_h: int = 600) -> np.ndarray:
    """Render a freely-orbitable 3-D scene view (camera / user / screen).

    Camera space: origin = webcam, +X right, +Y down, +Z toward user.
    Orbit controls (call orbit_handle_key first):
      J / L  — yaw   I / K  — pitch   [ / ]  — zoom   O  — reset
    """
    img = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Virtual camera placement
    half_fov = math.radians(_orbit["fov"]) * 0.5
    f_px = (canvas_w * 0.5) / math.tan(half_fov)

    def _Rx(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    def _Ry(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)

    def _unit(v):
        m = np.linalg.norm(v)
        return v / m if m > 1e-9 else v

    # Scene anchor: midpoint between eyes and screen centre
    has_dbg = dbg is not None
    eye_l = dbg.C_eye_l_mm if (has_dbg and dbg.C_eye_l_mm is not None) else None
    eye_r = dbg.C_eye_r_mm if (has_dbg and dbg.C_eye_r_mm is not None) else None

    head_ctr = np.zeros(3, dtype=np.float64)
    n_eyes = 0
    if eye_l is not None: head_ctr += eye_l; n_eyes += 1
    if eye_r is not None: head_ctr += eye_r; n_eyes += 1
    if n_eyes > 0:
        head_ctr /= n_eyes

    scr_ready = screen is not None
    if scr_ready:
        try:
            corners = screen.corners_3d()   # TL, TR, BR, BL
            scr_ctr = np.mean(corners, axis=0)
        except Exception:
            scr_ready = False
            scr_ctr = None
    else:
        scr_ctr = None

    z_ref = float(scr_ctr[2]) if scr_ctr is not None else float(head_ctr[2]) * 0.5

    pivot = ((head_ctr + scr_ctr) * 0.5
             if scr_ctr is not None else head_ctr.copy())

    base_off = np.array([0.0, 0.0, float(_orbit["radius"])])
    cam_pos  = pivot + _Ry(_orbit["yaw"]) @ (_Rx(_orbit["pitch"]) @ base_off)

    world_up  = np.array([0.0, -1.0, 0.0])
    view_fwd  = _unit(pivot - cam_pos)
    view_right = _unit(np.cross(view_fwd, world_up))
    view_up    = _unit(np.cross(view_right, view_fwd))
    V = np.stack([view_right, view_up, view_fwd], axis=0)

    def _proj(pt3d):
        p = np.asarray(pt3d, dtype=np.float64)
        pc = V @ (p - cam_pos)
        if pc[2] < 1e-3:
            return None
        px = f_px * pc[0] / pc[2] + canvas_w * 0.5
        py = -f_px * pc[1] / pc[2] + canvas_h * 0.5
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        return (int(np.clip(px, -9999, 9999)), int(np.clip(py, -9999, 9999)))

    def _seg(a3, b3, col, thick=1):
        pa, pb = _proj(a3), _proj(b3)
        if pa and pb:
            cv2.line(img, pa, pb, col, thick, cv2.LINE_AA)

    def _arr(a3, b3, col, thick=2):
        pa, pb = _proj(a3), _proj(b3)
        if pa and pb:
            cv2.arrowedLine(img, pa, pb, col, thick, cv2.LINE_AA, tipLength=0.18)

    def _cross(pt3d, half=8, col=(200, 0, 200), thick=2):
        p = _proj(pt3d)
        if p is None:
            return
        x, y = p
        cv2.line(img, (x - half, y), (x + half, y), col, thick, cv2.LINE_AA)
        cv2.line(img, (x, y - half), (x, y + half), col, thick, cv2.LINE_AA)

    def _quad(pts_3d, col, thick=2):
        pts2 = [_proj(c) for c in pts_3d]
        if any(q is None for q in pts2):
            return
        for i in range(len(pts2)):
            cv2.line(img, pts2[i], pts2[(i + 1) % len(pts2)], col, thick, cv2.LINE_AA)

    def _label(pt3d, text, col, off=(6, 4)):
        p = _proj(pt3d)
        if p is None:
            return
        cv2.putText(img, text, (p[0] + off[0], p[1] + off[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # Webcam origin
    cam_orig = np.zeros(3)
    _cross(cam_orig, half=7, col=(100, 100, 100), thick=2)
    _label(cam_orig, "CAM", (100, 100, 100))

    # Screen plane
    SCOL = (60, 170, 255)
    if scr_ready:
        _quad(corners, SCOL, 2)
        _seg(corners[0], corners[2], (30, 90, 140), 1)
        _seg(corners[1], corners[3], (30, 90, 140), 1)
        _cross(corners[0], half=5, col=(50, 130, 240), thick=2)
        _label(corners[0], "TL", (50, 130, 240))
        _cross(scr_ctr, half=6, col=SCOL, thick=2)
        n = screen.normal
        _arr(scr_ctr, scr_ctr - n * 55.0, (40, 190, 250), 2)
        _label(scr_ctr, f"SCR H={screen.H_mm:.0f}mm", SCOL)

    # Head orientation
    if has_dbg and dbg.R_head is not None:
        arm = 80.0
        face_fwd  = -dbg.R_head[:, 2]
        hright    =  dbg.R_head[:, 0]
        hdown     =  dbg.R_head[:, 1]
        _arr(head_ctr, head_ctr + face_fwd  * arm,       (0,  220,  80), 2)
        _arr(head_ctr, head_ctr + hright    * arm * 0.5, (190, 50, 190), 1)
        _arr(head_ctr, head_ctr + hdown     * arm * 0.5, ( 50,190, 190), 1)
        _label(head_ctr, "HEAD", (170, 80, 200), off=(8, -8))

    # Eye centres + gaze rays
    COL_L = (0, 205, 185)
    COL_R = (50, 155, 255)

    ray_l = ray_r = None
    if has_dbg and dbg.gaze_rays is not None:
        ray_l = dbg.gaze_rays.left
        ray_r = dbg.gaze_rays.right

    for eye_ctr, ray, col in [(eye_l, ray_l, COL_L), (eye_r, ray_r, COL_R)]:
        if eye_ctr is None:
            continue
        _cross(eye_ctr, half=5, col=col, thick=2)
        if ray is not None:
            dz = float(ray.direction[2])
            if abs(dz) > 0.01:
                t_hit = (z_ref - float(ray.origin[2])) / dz
                if t_hit > 0:
                    endpoint = ray.at(t_hit)
                    _arr(ray.origin, endpoint, col, 2)

    # Gaze hit on screen
    if scr_ready and gx_frac is not None and gy_frac is not None:
        e_x = screen.e_x; e_y = screen.e_y; P_TL = screen.P_TL
        hit3d = P_TL + gx_frac * e_x + gy_frac * e_y
        ph = _proj(hit3d)
        if ph:
            in_screen = 0.0 <= gx_frac <= 1.0 and 0.0 <= gy_frac <= 1.0
            hit_col = (50, 215, 250) if in_screen else (50, 50, 255)
            cv2.circle(img, ph, 13, hit_col, 2, cv2.LINE_AA)
            cv2.circle(img, ph, 4,  hit_col, -1)

    # HUD bar
    if has_dbg:
        bar = (f"L y={dbg.sphere_yaw_l:+.1f} p={dbg.sphere_pitch_l:+.1f}  "
               f"R y={dbg.sphere_yaw_r:+.1f} p={dbg.sphere_pitch_r:+.1f}  "
               f"head Y{dbg.head_yaw:+.0f} P{dbg.head_pitch:+.0f}  "
               f"Z={dbg.Z_mm:.0f}mm")
        cv2.putText(img, bar, (10, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 130, 130), 1)

    help_lines = [
        f"yaw={math.degrees(_orbit['yaw']):.0f}  "
        f"pitch={math.degrees(_orbit['pitch']):.0f}  "
        f"r={_orbit['radius']:.0f}mm",
        "J/L yaw  I/K pitch  [/] zoom  O reset",
    ]
    for i, txt in enumerate(help_lines):
        y = canvas_h - 8 - i * 16
        cv2.putText(img, txt, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (100, 100, 100), 1)

    legend = [
        ("L eye", COL_L), ("R eye", COL_R),
        ("screen", SCOL), ("hit", (50, 215, 250)),
    ]
    for i, (lbl, col) in enumerate(legend):
        y = canvas_h - 8 - i * 16
        cv2.putText(img, f"+ {lbl}", (canvas_w - 95, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1)

    return img
