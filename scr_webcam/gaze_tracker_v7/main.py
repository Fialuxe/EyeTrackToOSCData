"""
Gaze Tracker v7 — main entry point
====================================
Orchestrates the full pipeline:
  capture → estimate → calibrate → smooth → render

Run directly:  ``python main.py --calibrate --preview``
Run as module:  ``python -m gaze_tracker_v7 --calibrate --preview``
"""

print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

import cv2
import numpy as np
import time

try:
    from . import config
except ImportError:
    import config

import math
import time
import argparse
import threading
import queue

try:
    from .estimate import GazeEstimatorV7
    from .calibrate import (
        GazeCalibrator, CALIB_PHASES,
        run_multi_pose_calibration, show_calibration_accuracy,
        wait_for_face_countdown,
    )
    from .smooth import AdaptiveEMAFilter, ReliabilityEstimator
    from .render import (
        draw_face_mesh, draw_head_pose_hud,
        draw_iris_and_sphere, _draw_debug_overlay,
    )
except ImportError:
    from estimate import GazeEstimatorV7
    from calibrate import (
        GazeCalibrator, CALIB_PHASES,
        run_multi_pose_calibration, show_calibration_accuracy,
        wait_for_face_countdown,
    )
    from smooth import AdaptiveEMAFilter, ReliabilityEstimator
    from render import (
        draw_face_mesh, draw_head_pose_hud,
        draw_iris_and_sphere, _draw_debug_overlay,
    )



# ──────────────────────────────────────────────────────────────────────
# AsyncCamera
# ──────────────────────────────────────────────────────────────────────
class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=1)
        self.running = True
        self._error = None
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
    def _update(self):
        while self.running:
            time.sleep(0.001)
            try: ret, frame = self.cap.read()
            except Exception as e: self._error = str(e); break
            if not ret: self._error = "cap.read() returned False"; break
            try: self.q.put_nowait(frame)
            except queue.Full:
                try: self.q.get_nowait()
                except queue.Empty: pass
                try: self.q.put_nowait(frame)
                except queue.Full: pass
    def read(self):
        try: return self.q.get_nowait()
        except queue.Empty: return None
    def stop(self):
        self.running = False; self.thread.join(); self.cap.release()



# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def get_screen_size():
    import tkinter as tk
    root=tk.Tk(); w,h=root.winfo_screenwidth(),root.winfo_screenheight(); root.destroy(); return w,h



def _parse_args():
    ap = argparse.ArgumentParser(description="Gaze Tracker v7: Sphere-Model + Starburst + vEAR")
    ap.add_argument('--calibrate',    action='store_true')
    ap.add_argument('--preview',      action='store_true')
    ap.add_argument('--debug',        action='store_true')
    ap.add_argument('--mesh',         action='store_true')
    ap.add_argument('--iris',         action='store_true', help='draw iris detection and sphere-model gaze')
    ap.add_argument('--osc_ip',       type=str,   default='127.0.0.1')
    ap.add_argument('--osc_port',     type=int,   default=8000)
    ap.add_argument('--osc_hz',       type=float, default=60.0)
    ap.add_argument('--outlier_k',    type=float, default=config.OUTLIER_MAD_K)
    ap.add_argument('--grid_rows',    type=int,   default=3)
    ap.add_argument('--grid_cols',    type=int,   default=3)
    ap.add_argument('--margin',       type=float, default=0.02)
    ap.add_argument('--edge-focus',   action='store_true')
    ap.add_argument('--pulse_secs',   type=float, default=0.8)
    ap.add_argument('--capture_secs', type=float, default=1.5)
    ap.add_argument('--min_frames',   type=int,   default=8)
    ap.add_argument('--show_accuracy',action='store_true', default=True)
    ap.add_argument('--save-calib',   type=str,   default=None)
    ap.add_argument('--load-calib',   type=str,   default=None)
    ap.add_argument('--blink-ratio',  type=float, default=0.75)
    ap.add_argument('--mp_scale',     type=float, default=1.0)
    ap.add_argument('--eval-models',  action='store_true')
    ap.add_argument('--ema_slow',     type=float, default=config.DEFAULT_EMA_ALPHA_SLOW)
    ap.add_argument('--ema_fast',     type=float, default=config.DEFAULT_EMA_ALPHA_FAST)
    ap.add_argument('--ema_vel',      type=float, default=config.DEFAULT_EMA_VEL_THRESHOLD_PX)
    ap.add_argument('--yaw_sign_flip',action='store_true')
    # v7-specific options
    ap.add_argument('--sb_rmin',  type=int,   default=4,  help='Starburst min search radius (px)')
    ap.add_argument('--sb_rmax',  type=int,   default=26, help='Starburst max search radius (px)')
    ap.add_argument('--sphere_ema',type=float,default=0.45,help='Sphere model output EMA alpha')
    ap.add_argument('--iris_ema', type=float, default=0.45, help='Iris centre EMA alpha')
    return ap.parse_args()


def _tracking_loop(est, cam, calib, smoother, reliability, osc, args, W, H):
    """Real-time tracking loop: estimate → calibrate → smooth → OSC send."""
    last_x, last_y = W / 2, H / 2
    MAX_JUMP_PX = math.hypot(W, H) * config.MAX_JUMP_DIAG_RATIO
    _osc_iv = (1.0 / args.osc_hz) if args.osc_hz > 0 else 0.0
    _last_osc = 0.0
    tracking_face = False; face_lost = 0; GRACE = 8; r = 0.5
    BLINK_HOLD_MS = getattr(config, 'BLINK_HOLD_MS', 150) / 1000.0  # seconds
    blink_held_until = 0.0

    if args.preview:
        cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)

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
            blink_held_until = now_t + BLINK_HOLD_MS
        in_blink_hold = (now_t < blink_held_until)

        if feat is not None and not in_blink_hold:
            face_lost = 0; tracking_face = True
            pred = calib.predict(feat)
            if pred is not None:
                sx, sy = smoother.update(pred[0], pred[1])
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
                tracking_face = False; est.reset_head_pose()

        fx, fy = last_x / W, last_y / H
        now = time.monotonic()
        if now - _last_osc >= _osc_iv:
            osc.send_message("/gaze", [fx, fy, float(r)]); _last_osc = now

        if args.preview:
            px_ = int(last_x * display.shape[1] / W)
            py_ = int(last_y * display.shape[0] / H)
            if args.mesh and dbg and hasattr(dbg, 'landmarks'):
                draw_face_mesh(display, dbg.landmarks,
                               display.shape[1], display.shape[0], flipped=True)
            if args.iris and dbg:
                draw_iris_and_sphere(display, dbg, flipped=True)
            col = (0, 80, 255) if blink else (0, 255, 60)
            cv2.circle(display, (px_, py_), 18, col, -1)
            cv2.circle(display, (px_, py_), 18, (255, 255, 255), 2)
            if dbg:
                draw_head_pose_hud(display, dbg.head_yaw, dbg.head_pitch)
            if args.debug and dbg:
                _draw_debug_overlay(display, dbg, fx, fy,
                                    feat if feat is not None else np.zeros(est.feat_dim),
                                    r=r)
            cv2.imshow("Preview", display)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        else:
            if cv2.waitKey(1) & 0xFF == 27:
                break


def main():
    args = _parse_args()

    from pythonosc.udp_client import SimpleUDPClient
    osc = SimpleUDPClient(args.osc_ip, args.osc_port)
    W, H = get_screen_size()
    cam = AsyncCamera(src=0, width=1280, height=720)

    est = GazeEstimatorV7(
        img_w=1280, img_h=720,
        blink_ratio=args.blink_ratio, mp_scale=args.mp_scale,
        starburst_rmin=args.sb_rmin, starburst_rmax=args.sb_rmax,
        sphere_ema=args.sphere_ema, iris_ema=args.iris_ema)
    calib = GazeCalibrator(outlier_mad_k=args.outlier_k, eval_models=args.eval_models)
    smoother = AdaptiveEMAFilter(
        alpha_slow=args.ema_slow, alpha_fast=args.ema_fast,
        vel_threshold_px=args.ema_vel)
    reliability = ReliabilityEstimator()

    if args.yaw_sign_flip:
        for ph in CALIB_PHASES:
            ph["yaw_center"] *= -1
        print("NOTE: yaw_center signs flipped")

    if args.load_calib:
        calib = GazeCalibrator.load(args.load_calib)
        rp = getattr(calib, '_reliability_params', None)
        if rp:
            reliability.load_norm_params(rp)
            print(f"[Reliability] Loaded from {args.load_calib}")

    WIN = "Calibration"
    try:
        if args.calibrate:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            if not wait_for_face_countdown(est, cam, W, H, WIN):
                return
            ok = run_multi_pose_calibration(
                est, cam, calib, W, H, WIN,
                rows=args.grid_rows, cols=args.grid_cols, margin=args.margin,
                pulse_secs=args.pulse_secs, capture_secs=args.capture_secs,
                min_frames=args.min_frames, edge_focus=args.edge_focus,
                reliability=reliability)
            if not ok or not calib.is_calibrated:
                fc = np.zeros((H, W, 3), np.uint8)
                cv2.putText(fc, "Calibration failed. Re-run with --calibrate.",
                            (W // 2 - 380, H // 2), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (50, 50, 255), 2)
                cv2.imshow(WIN, fc); cv2.waitKey(3000); return
            if args.save_calib:
                calib.save(args.save_calib, reliability=reliability)
            if args.show_accuracy:
                show_calibration_accuracy(calib, W, H, WIN, 3.5)
            cv2.destroyWindow(WIN); cv2.waitKey(1)

        _tracking_loop(est, cam, calib, smoother, reliability, osc, args, W, H)
    finally:
        cam.stop(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
