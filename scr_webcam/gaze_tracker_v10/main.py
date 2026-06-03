"""
Gaze Tracker v10 — main entry point
======================================
Geometric pipeline: binocular calibration → screen-plane → ray intersection.

Run directly:  ``python main.py --calibrate --preview``
Run as module:  ``python -m gaze_tracker_v10 --calibrate --preview``

Key differences from v9
------------------------
* Iris ellipse foreshortening replaces vEAR (avoids JP2021081788 patent risk).
* Optional camera distortion calibration (camera_calib.py).
* Tobii-like burst animation in cursor calibration.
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
    )
    from .calib_logger import CalibLogger
    from .validate import run_validation
    from .kappa_calib import ScreenCorrector, run_kappa_phase
    from .mapper import GazeMapper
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
    )
    from calib_logger import CalibLogger
    from validate import run_validation
    from kappa_calib import ScreenCorrector, run_kappa_phase
    from mapper import GazeMapper
    from camera_calib import load_calib


# ──────────────────────────────────────────────────────────────────────
# AsyncCamera  (identical to v7)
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


def _get_mouse_pos() -> tuple[int, int]:
    """Return current mouse cursor position in screen pixels (Windows)."""
    import ctypes
    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
    pt = _POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


def _parse_args():
    ap = argparse.ArgumentParser(
        description="Gaze Tracker v9: Binocular screen-plane calibration")
    ap.add_argument("--calibrate",    action="store_true")
    ap.add_argument("--preview",      action="store_true")
    ap.add_argument("--debug",        action="store_true")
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
                    help="Run Phase-2 kappa correction after calibration")
    ap.add_argument("--save-kappa",       type=str, default=None,
                    help="Save ScreenCorrector to this .pkl path")
    ap.add_argument("--load-kappa",       type=str, default=None,
                    help="Load ScreenCorrector from this .pkl path")
    ap.add_argument("--save-mapper",      type=str, default=None,
                    help="Save GazeMapper correction points to this .pkl path")
    ap.add_argument("--load-mapper",      type=str, default=None,
                    help="Load GazeMapper from this .pkl path")
    return ap.parse_args()


# ──────────────────────────────────────────────────────────────────────
# Tracking loop
# ──────────────────────────────────────────────────────────────────────
def _tracking_loop(est, cam, screen: ScreenPlane,
                   smoother, reliability, osc, args, W, H,
                   mapper: "GazeMapper | None" = None):
    """Real-time geometric tracking with optional interactive correction.

    Case-C controls (always active):
      SPACE  — add correction point  (mouse pos = where you're looking)
      Z      — undo last correction point
      ESC    — quit
    """
    last_x, last_y = W / 2.0, H / 2.0
    last_raw_x, last_raw_y = last_x, last_y   # before mapper
    MAX_JUMP_PX = math.hypot(W, H) * config.MAX_JUMP_DIAG_RATIO
    _osc_iv   = (1.0 / args.osc_hz) if args.osc_hz > 0 else 0.0
    _last_osc = 0.0
    tracking_face = False
    face_lost = 0
    GRACE = 8
    r = 0.5
    BLINK_HOLD = getattr(config, "BLINK_HOLD_MS", 150) / 1000.0
    blink_held_until = 0.0
    _n_kappa_pts = mapper.n_points() if mapper else 0  # seed points from kappa

    def _screen_from_rays(dbg):
        if dbg is None or dbg.gaze_rays is None:
            return None
        ray = mean_gaze_ray(dbg.gaze_rays)
        if ray is None:
            return None
        return screen.ray_to_screen_clamped(ray)

    if args.preview:
        cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)
    # Always keep a small status window for key-event capture and Case-C feedback
    cv2.namedWindow("GazeTracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("GazeTracker", 480, 80)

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
                jump = math.hypot(sx - last_raw_x, sy - last_raw_y)
                if jump > MAX_JUMP_PX:
                    sc = MAX_JUMP_PX / jump
                    sx = last_raw_x + (sx - last_raw_x) * sc
                    sy = last_raw_y + (sy - last_raw_y) * sc
                # Keep raw unclipped so the mapper can correct edge positions.
                # Final clip happens after mapper application.
                last_raw_x = float(sx)
                last_raw_y = float(sy)
                if mapper and mapper.is_fitted:
                    cx, cy = mapper.apply(last_raw_x, last_raw_y)
                else:
                    cx, cy = last_raw_x, last_raw_y
                last_x = float(np.clip(cx, 0, W))
                last_y = float(np.clip(cy, 0, H))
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

        # ── Status window (always shown) ──────────────────────────────
        n_pts  = mapper.n_points() if mapper else 0
        n_user = n_pts - _n_kappa_pts
        model  = (mapper._model_type or "none") if mapper else "none"
        bar_w  = min(int(n_user / 15.0 * 200), 200)
        status = np.zeros((80, 480, 3), np.uint8)
        cv2.putText(status,
                    f"Gaze ({last_x:.0f},{last_y:.0f})  "
                    f"pts:{n_pts}(+{n_user})  [{model}]",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 220, 120), 1)
        cv2.putText(status,
                    "SPACE=add correction  Z=undo  ESC=quit",
                    (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)
        cv2.rectangle(status, (8, 62), (8 + bar_w, 72), (80, 180, 255), -1)
        cv2.rectangle(status, (8, 62), (208, 72), (60, 60, 60), 1)
        cv2.imshow("GazeTracker", status)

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

        # ── Key handling ───────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == 27:   # ESC — quit
            break

        elif key == ord(' ') and mapper is not None:
            # Case-C: "I am looking at the mouse cursor right now"
            mx, my = _get_mouse_pos()
            mapper.add_point((last_raw_x, last_raw_y), (mx, my))
            mapper.fit()
            print(f"[Correction +{mapper.n_points() - _n_kappa_pts}] "
                  f"raw=({last_raw_x:.0f},{last_raw_y:.0f}) → "
                  f"mouse=({mx},{my})")

        elif key == ord('z') and mapper is not None:
            # Undo last user correction (don't remove kappa seed points)
            if mapper.n_points() > _n_kappa_pts:
                mapper.undo_last()
                if mapper.n_points() > 0:
                    mapper.fit()
                else:
                    mapper.is_fitted = False
                print(f"[Correction undo] {mapper.n_points() - _n_kappa_pts} user pts remain")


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
    corrector: "ScreenCorrector | None" = None
    mapper: "GazeMapper | None" = None
    try:
        if args.load_mapper:
            mapper = GazeMapper.load(args.load_mapper)

        if args.load_kappa:
            corrector = ScreenCorrector.load(args.load_kappa)

        if args.load_calib:
            screen = ScreenPlane.load(args.load_calib)
            rp = getattr(screen, "_reliability_params", None)
            if rp:
                reliability.load_norm_params(rp)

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

            # Seed GazeMapper from all cursor calibration targets.
            # For each calibration target, apply the fitted homography to the
            # mean 3-D fixation XY → get the raw screen estimate at that target.
            # This gives the mapper 15 well-distributed (raw, target) pairs
            # before the kappa phase adds its 5 correction points.
            if screen._H is not None:
                if mapper is None:
                    mapper = GazeMapper()
                for key, sample in screen._samples.items():
                    if len(sample.points_3d) < 3:
                        continue
                    mean_xy = sample.mean_3d()[:2]
                    pt = screen._H @ np.array([mean_xy[0], mean_xy[1], 1.0])
                    if abs(float(pt[2])) < 1e-9:
                        continue
                    raw_est = (float(pt[0] / pt[2]), float(pt[1] / pt[2]))
                    mapper.add_point(raw_est, (float(key[0]), float(key[1])))
                if mapper.n_points() >= 4:
                    mapper.fit()
                    print(f"[GazeMapper] Seeded from {mapper.n_points()} calibration targets")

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
            corrector, kappa_yaw, kappa_pitch = kappa_result
            # Apply head-local kappa immediately so the correction is
            # pose-invariant for any subsequent head orientations.
            est.set_head_local_kappa(kappa_yaw, kappa_pitch)
            if args.save_kappa:
                corrector.save(args.save_kappa)
            # Seed GazeMapper from kappa correction points
            if mapper is None:
                mapper = GazeMapper.from_corrector(corrector)
            else:
                for raw, tgt in zip(corrector._raw, corrector._tgt):
                    mapper.add_point(raw, tgt)
                mapper.fit()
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
                           mapper=mapper)
            cv2.destroyWindow(VAL_WIN)
            cv2.waitKey(1)

        _tracking_loop(est, cam, screen, smoother, reliability, osc, args, W, H,
                       mapper=mapper)

        if mapper and args.save_mapper:
            mapper.save(args.save_mapper)

    finally:
        if logger is not None:
            logger.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
