"""
Gaze Tracker v11 — main entry point
======================================
v11: fit_from_gaze_rays replaces Z=0 homography + TPS GazeMapper.
The mapping is geometrically derived from calibration ray-pixel pairs,
so it is pose-invariant and requires no post-calibration correction layers.

Run directly:   ``python main.py --calibrate --preview``
Run as module:  ``python -m gaze_tracker_v11 --calibrate --preview``
"""

print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

import cv2
import numpy as np
import time
import math
import argparse
import threading
import queue

try:
    from . import config
    from .estimate import GazeEstimatorV8
    from .calibrate import (
        run_geometric_calibration, run_cursor_calibration,
        show_calibration_accuracy, wait_for_face_countdown,
    )
    from .screen import ScreenPlane, mean_gaze_ray, GazeRay
    from .smooth import AdaptiveEMAFilter, ReliabilityEstimator, OneEuroFilterVec2
    from .render import (
        draw_face_mesh, draw_head_pose_hud,
        draw_iris_and_sphere, _draw_debug_overlay,
        render_debug_view_orbit,
    )
    from .calib_logger import CalibLogger
    from .validate import run_validation
    from .kappa_calib import run_kappa_phase
    from .camera_calib import load_calib
except ImportError:
    import config
    from estimate import GazeEstimatorV8
    from calibrate import (
        run_geometric_calibration, run_cursor_calibration,
        show_calibration_accuracy, wait_for_face_countdown,
    )
    from screen import ScreenPlane, mean_gaze_ray, GazeRay
    from smooth import AdaptiveEMAFilter, ReliabilityEstimator, OneEuroFilterVec2
    from render import (
        draw_face_mesh, draw_head_pose_hud,
        draw_iris_and_sphere, _draw_debug_overlay,
        render_debug_view_orbit,
    )
    from calib_logger import CalibLogger
    from validate import run_validation
    from kappa_calib import run_kappa_phase
    from camera_calib import load_calib


# ──────────────────────────────────────────────────────────────────────
# AsyncCamera
# ──────────────────────────────────────────────────────────────────────
class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=1)
        self.running = True
        self._error = None
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            time.sleep(0.001)
            try:
                ret, frame = self.cap.read()
            except Exception as e:
                self._error = str(e); break
            if not ret:
                self._error = "cap.read() returned False"; break
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.q.put_nowait(frame)
                except queue.Full:
                    pass

    def read(self):
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self.running = False; self.thread.join(); self.cap.release()


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────
def get_screen_size():
    import tkinter as tk
    root = tk.Tk()
    w, h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.destroy()
    return w, h


def _parse_args():
    ap = argparse.ArgumentParser(
        description="Gaze Tracker v11: fit_from_gaze_rays — pose-invariant calibration")
    ap.add_argument("--calibrate",    action="store_true")
    ap.add_argument("--preview",      action="store_true")
    ap.add_argument("--debug",        action="store_true")
    ap.add_argument("--geo",          action="store_true",
                    help="Show live 3-D geometry window (top-down + side view)")
    ap.add_argument("--mesh",         action="store_true")
    ap.add_argument("--iris",         action="store_true")
    ap.add_argument("--osc_ip",       type=str,   default="127.0.0.1")
    ap.add_argument("--osc_port",     type=int,   default=8000)
    ap.add_argument("--osc_hz",       type=float, default=60.0)
    ap.add_argument("--margin",       type=float, default=config.CALIB_MARGIN)
    ap.add_argument("--pulse_secs",   type=float, default=0.8)
    ap.add_argument("--capture_secs", type=float, default=2.0)
    ap.add_argument("--min_frames",   type=int,   default=config.CALIB_MIN_FRAMES_PER_CORNER)
    ap.add_argument("--no_center",    action="store_true",
                    help="Skip the extra central calibration point")
    ap.add_argument("--save-calib",   type=str,   default=None)
    ap.add_argument("--load-calib",   type=str,   default=None)
    ap.add_argument("--show_accuracy",action="store_true", default=True)
    ap.add_argument("--blink-ratio",  type=float, default=0.75)
    ap.add_argument("--mp_scale",     type=float, default=1.0)
    ap.add_argument("--sb_rmin",      type=int,   default=4)
    ap.add_argument("--sb_rmax",      type=int,   default=26)
    ap.add_argument("--sphere_ema",   type=float, default=0.45)
    ap.add_argument("--iris_ema",     type=float, default=0.45)
    ap.add_argument("--ema_slow",     type=float, default=config.DEFAULT_EMA_ALPHA_SLOW)
    ap.add_argument("--ema_fast",     type=float, default=config.DEFAULT_EMA_ALPHA_FAST)
    ap.add_argument("--ema_vel",      type=float, default=config.DEFAULT_EMA_VEL_THRESHOLD_PX)
    ap.add_argument("--max_vergence", type=float, default=config.MAX_VERGENCE_DIST_MM,
                    help="Max binocular vergence distance (mm) to accept a sample")
    ap.add_argument("--validate",         action="store_true",
                    help="Run accuracy validation after calibration")
    ap.add_argument("--val_capture_secs", type=float, default=2.5,
                    help="Seconds to collect gaze per validation target")
    ap.add_argument("--kappa",            action="store_true",
                    help="Run Phase-2 kappa estimation after calibration")
    return ap.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Tracking loop
# ──────────────────────────────────────────────────────────────────────
def _tracking_loop(est, cam, screen: ScreenPlane,
                   smoother, reliability, osc, args, W, H):
    """Real-time geometric tracking.

    The mapping is entirely contained in ScreenPlane.ray_to_screen via
    the fit_from_gaze_rays plane — no post-calibration correction layer.

    ESC — quit.
    """
    last_x, last_y = W / 2.0, H / 2.0
    MAX_JUMP_PX = math.hypot(W, H) * config.MAX_JUMP_DIAG_RATIO
    _osc_iv   = (1.0 / args.osc_hz) if args.osc_hz > 0 else 0.0
    _last_osc = 0.0
    tracking_face = False
    face_lost = 0
    GRACE = 8
    r = 0.5
    BLINK_HOLD = getattr(config, "BLINK_HOLD_MS", 150) / 1000.0
    blink_held_until = 0.0

    def _screen_from_rays(dbg):
        if dbg is None or dbg.gaze_rays is None:
            return None
        ray = mean_gaze_ray(dbg.gaze_rays)
        if ray is None:
            return None
        return screen.ray_to_screen_clamped(ray)

    if args.preview:
        cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
    if args.geo:
        cv2.namedWindow("Geometry", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Geometry", 800, 600)
    cv2.namedWindow("GazeTracker", cv2.WINDOW_NORMAL)
    _orbit = {
        'yaw':    math.radians(-30.0),
        'pitch':  math.radians(-20.0),
        'radius': 1800.0,
    }
    cv2.resizeWindow("GazeTracker", 480, 60)

    while True:
        if cam._error:
            raise RuntimeError(f"Camera: {cam._error}")
        frame = cam.read()
        if frame is None:
            continue

        feat, blink, dbg = est.process(frame)
        display = cv2.flip(frame, 1)
        now_t = time.monotonic()

        if blink:
            blink_held_until = now_t + BLINK_HOLD
        in_blink_hold = now_t < blink_held_until

        if feat is not None and not in_blink_hold:
            face_lost = 0; tracking_face = True
            result = _screen_from_rays(dbg)
            if result is not None:
                sx, sy = smoother.update(result[0], result[1], now_t)
                jump = math.hypot(sx - last_x, sy - last_y)
                if jump > MAX_JUMP_PX:
                    sc = MAX_JUMP_PX / jump
                    sx = last_x + (sx - last_x) * sc
                    sy = last_y + (sy - last_y) * sc
                last_x = float(np.clip(sx, 0, W))
                last_y = float(np.clip(sy, 0, H))
            if dbg:
                r = reliability.update(dbg.sphere_yaw_l, dbg.sphere_pitch_l)
        elif feat is None:
            face_lost += 1
            if face_lost == GRACE and tracking_face:
                osc.send_message("/gaze/lost", 1.0)
                tracking_face = False
                est.reset_head_pose()

        fx, fy = last_x / W, last_y / H
        now = time.monotonic()
        if now - _last_osc >= _osc_iv:
            osc.send_message("/gaze", [fx, fy, float(r)])
            _last_osc = now

        # ── Status window ──────────────────────────────────────────────
        status = np.zeros((60, 480, 3), np.uint8)
        cv2.putText(status,
                    f"Gaze ({last_x:.0f},{last_y:.0f})  "
                    f"{'tracking' if tracking_face else 'no face'}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 220, 120), 1)
        cv2.putText(status, "ESC=quit",
                    (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)
        cv2.imshow("GazeTracker", status)

        # ── Geometry window ────────────────────────────────────────────
        if args.geo:
            try:
                import keyboard as _kb
                if _kb.is_pressed('j'): _orbit['yaw']   -= math.radians(1.5)
                if _kb.is_pressed('l'): _orbit['yaw']   += math.radians(1.5)
                if _kb.is_pressed('i'): _orbit['pitch'] += math.radians(1.5)
                if _kb.is_pressed('k'): _orbit['pitch'] -= math.radians(1.5)
                if _kb.is_pressed(']'): _orbit['radius']  = max(100.0, _orbit['radius'] - 20)
                if _kb.is_pressed('['): _orbit['radius'] += 20
                if _kb.is_pressed('r'):
                    _orbit['yaw']    = math.radians(-30.0)
                    _orbit['pitch']  = math.radians(-20.0)
                    _orbit['radius'] = 1800.0
                _orbit['pitch'] = max(math.radians(-89), min(math.radians(89), _orbit['pitch']))
            except ImportError:
                pass
            geo_canvas = render_debug_view_orbit(
                screen, dbg,
                orbit_yaw=_orbit['yaw'],
                orbit_pitch=_orbit['pitch'],
                orbit_radius=_orbit['radius'],
                screen_hit=(last_x, last_y))
            cv2.imshow("Geometry", geo_canvas)

        # ── Preview window ─────────────────────────────────────────────
        if args.preview:
            px_ = int(last_x * display.shape[1] / W)
            py_ = int(last_y * display.shape[0] / H)
            if args.mesh and dbg and hasattr(dbg, "landmarks"):
                draw_face_mesh(display, dbg.landmarks,
                               display.shape[1], display.shape[0], flipped=True)
            if args.iris and dbg:
                draw_iris_and_sphere(display, dbg, flipped=True)
            col = (0, 80, 255) if blink else (0, 255, 60)
            cv2.circle(display, (px_, py_), 18, col, -1)
            cv2.circle(display, (px_, py_), 18, (255, 255, 255), 2)
            if dbg:
                draw_head_pose_hud(display, dbg.head_yaw, dbg.head_pitch)
                cv2.putText(display,
                            f"Z={dbg.Z_mm:.0f}mm",
                            (display.shape[1] - 120, display.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 200, 255), 1)
                _ql = getattr(dbg, 'eye_quality_l', None)
                _qr = getattr(dbg, 'eye_quality_r', None)
                if _ql is not None and _qr is not None:
                    _qcl = (0, 255, 80) if _ql >= 0.4 else (0, 100, 255)
                    _qcr = (0, 255, 80) if _qr >= 0.4 else (0, 100, 255)
                    cv2.putText(display, f"qL={_ql:.2f}",
                                (display.shape[1] - 120, display.shape[0] - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, _qcl, 1)
                    cv2.putText(display, f"qR={_qr:.2f}",
                                (display.shape[1] - 120, display.shape[0] - 58),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.50, _qcr, 1)
            cv2.imshow("Preview", display)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break


# ──────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────
def main():
    args = _parse_args()

    from pythonosc.udp_client import SimpleUDPClient
    osc = SimpleUDPClient(args.osc_ip, args.osc_port)
    W, H = get_screen_size()
    cam = AsyncCamera(src=0, width=1280, height=720)

    cam_calib = load_calib(getattr(config, 'CAMERA_CALIB_PATH', None))
    est = GazeEstimatorV8(
        img_w=1280, img_h=720,
        blink_ratio=args.blink_ratio,
        mp_scale=args.mp_scale,
        starburst_rmin=args.sb_rmin,
        starburst_rmax=args.sb_rmax,
        sphere_ema=args.sphere_ema,
        iris_ema=args.iris_ema,
        camera_calib=cam_calib)

    smoother    = OneEuroFilterVec2(
                      freq=args.osc_hz if args.osc_hz > 0 else 60.0,
                      mincutoff=getattr(config, 'OEF_SCREEN_MINCUTOFF', 1.5),
                      beta=getattr(config, 'OEF_SCREEN_BETA',      0.007),
                      dcutoff=getattr(config, 'OEF_SCREEN_DCUTOFF',  1.0))
    reliability = ReliabilityEstimator()

    WIN = "Calibration"
    screen: "ScreenPlane | None" = None
    logger: "CalibLogger | None" = None

    try:
        if args.load_calib:
            screen = ScreenPlane.load(args.load_calib)

        if args.calibrate:
            logger = CalibLogger()
            logger.log_session_start(W, H, args, config)

            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            screen = run_cursor_calibration(
                est, cam, W, H, WIN,
                max_vergence_dist_mm=args.max_vergence,
                logger=logger,
            )
            if screen is None:
                print("Calibration failed or aborted.")
                return

            reliability.finalize_normalization()

            if args.save_calib:
                screen.save(args.save_calib)

            if args.show_accuracy:
                show_calibration_accuracy(screen, W, H, WIN, 3.5)

            cv2.destroyWindow(WIN)
            cv2.waitKey(1)

        if screen is None:
            print("No calibration loaded. Run with --calibrate or --load-calib.")
            return

        if args.kappa:
            KAPPA_WIN = "Phase2"
            cv2.namedWindow(KAPPA_WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(KAPPA_WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            if logger is None:
                logger = CalibLogger()
                logger.log_session_start(W, H, args, config)
            kappa_result = run_kappa_phase(est, cam, screen, W, H, KAPPA_WIN,
                                           logger=logger)
            if kappa_result is None:
                print("Phase-2 aborted.")
                return
            kappa_yaw, kappa_pitch = kappa_result
            est.set_head_local_kappa(kappa_yaw, kappa_pitch)
            cv2.destroyWindow(KAPPA_WIN)
            cv2.waitKey(1)

        if args.validate:
            VAL_WIN = "Validation"
            cv2.namedWindow(VAL_WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(VAL_WIN, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            if logger is None:
                logger = CalibLogger()
                logger.log_session_start(W, H, args, config)
            run_validation(est, cam, screen, W, H, VAL_WIN,
                           capture_secs=args.val_capture_secs,
                           logger=logger,
                           mapper=None)
            cv2.destroyWindow(VAL_WIN)
            cv2.waitKey(1)

        _tracking_loop(est, cam, screen, smoother, reliability, osc, args, W, H)

    finally:
        if logger is not None:
            logger.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
