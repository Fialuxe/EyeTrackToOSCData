# =============================================================================
# file    : main.py
# role    : Entry point and tracking loop.  Glues everything together.
#
# run:
#   python -m gaze_tracker_v12 --calibrate --preview
#   python -m gaze_tracker_v12 --calibrate --osc_ip 127.0.0.1 --osc_port 9000
#   python -m gaze_tracker_v12 --calibrate --debug     # full debug overlay
#
# startup_order:
#   main() → AsyncCamera → GazeEstimatorV12 → run_calibration()
#          → _tracking_loop() (runs until ESC)
#
# state_machine (in _tracking_loop):
#   CALIBRATED  — normal tracking, OSC output active
#   CONVERGING  — soft drift detected; OSC suppressed for CONVERGE_WAIT_SECS
#   RECAL       — hard drift; runs run_mini_recalibration() then → CALIBRATED
#
# key_classes:
#   AsyncCamera  : reads webcam in a background thread; latest frame in queue
#   OSCSender    : sends /gaze [x,y], /gaze/r reliability, /head, /blink
#   State        : BOOT / CALIBRATED / CONVERGING / RECAL
#
# key_args:
#   --calibrate   run 9-point calibration on startup (required)
#   --preview     show camera window with gaze dot
#   --debug       show full debug overlay + 3-D geometry window
#   --mesh        overlay MediaPipe face mesh contours
#   --iris        overlay iris circles + sphere-model gaze arrows
#   --cam N       camera device index (default 0)
#   --width/height camera resolution (default 1280×720)
#   --no_drift    disable auto-recalibration
#
# per_frame_work:
#   est.process(frame) → feat, blink, dbg
#   screen.fuse_rays(dbg.gaze_rays.left, dbg.gaze_rays.right) → (x_px, y_px)
#   OneEuroFilter on screen coords → smooth gaze position
#   DriftMonitor.update() → state transitions
#   OSCSender.send_gaze(x_norm, y_norm, reliability)
# =============================================================================
"""
GazeTracker v12 — main.py
===========================
State machine: BOOT → CALIBRATED → (drift) → SOFT/HARD → CALIBRATED

Calibration estimates physical constants (screen geometry, camera position).
Tracking is pure geometry — no post-calibration mapping layer.
DriftMonitor triggers re-convergence or mini-recalibration automatically.

Run:
    python -m gaze_tracker_v12 --calibrate --preview
    python -m gaze_tracker_v12 --calibrate --osc_ip 127.0.0.1 --osc_port 9000
"""

print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

import argparse
import logging
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from . import config
    from .estimate import GazeEstimatorV12
    from .calibrate import run_calibration, run_mini_recalibration
    from .screen import ScreenPlane
    from .drift import DriftMonitor
    from .smooth import OneEuroFilterVec2
    from .camera_calib import load_calib
    from .render import (draw_face_mesh, draw_iris_sphere,
                         draw_debug_panel, draw_geometry_view, orbit_handle_key)
except ImportError:
    import config
    from estimate import GazeEstimatorV12
    from calibrate import run_calibration, run_mini_recalibration
    from screen import ScreenPlane
    from drift import DriftMonitor
    from smooth import OneEuroFilterVec2
    from camera_calib import load_calib
    from render import (draw_face_mesh, draw_iris_sphere,
                        draw_debug_panel, draw_geometry_view, orbit_handle_key)


# ── Logger setup ──────────────────────────────────────────────────────

def _setup_logger() -> logging.Logger:
    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"gaze_{stamp}.log"

    logger = logging.getLogger("gaze_v12")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                            datefmt="%H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    print(f"[Log] Writing to {log_path}")
    return logger


# ── State machine ─────────────────────────────────────────────────────

class State:
    BOOT       = "BOOT"
    CALIBRATED = "CALIBRATED"
    CONVERGING = "CONVERGING"   # SOFT drift — waiting for EKF re-convergence
    RECAL      = "RECAL"        # HARD drift — mini-recalibration requested


# ── Async camera ─────────────────────────────────────────────────────

class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=1)
        self.running = True
        self._error  = None
        self.thread  = threading.Thread(target=self._update, daemon=True)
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
        self.running = False
        self.thread.join()
        self.cap.release()


# ── Helpers ───────────────────────────────────────────────────────────

def get_screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        return 1920, 1080


def _parse_args():
    ap = argparse.ArgumentParser(description="GazeTracker v12")
    ap.add_argument("--calibrate",    action="store_true")
    ap.add_argument("--preview",      action="store_true")
    ap.add_argument("--debug",        action="store_true")
    ap.add_argument("--osc_ip",       type=str,   default=config.OSC_IP)
    ap.add_argument("--osc_port",     type=int,   default=config.OSC_PORT)
    ap.add_argument("--osc_hz",       type=float, default=60.0)
    ap.add_argument("--cam",          type=int,   default=0)
    ap.add_argument("--width",        type=int,   default=1280)
    ap.add_argument("--height",       type=int,   default=720)
    ap.add_argument("--mp_scale",     type=float, default=1.0)
    ap.add_argument("--blink_ratio",  type=float, default=0.75)
    ap.add_argument("--sb_rmin",      type=int,   default=4)
    ap.add_argument("--sb_rmax",      type=int,   default=26)
    ap.add_argument("--dz_mm",        type=float, default=None,
                    help="Camera z-offset mm (overrides config.SCKG_DZ_MM)")
    ap.add_argument("--diagonal",     type=float, default=None,
                    help="Screen diagonal in inches (overrides SCREEN_DIAGONAL_INCHES)")
    ap.add_argument("--load_calib",   type=str,   default=None)
    ap.add_argument("--no_drift",     action="store_true",
                    help="Disable drift monitor (always stay CALIBRATED)")
    ap.add_argument("--mesh",         action="store_true",
                    help="Overlay MediaPipe face-mesh contours")
    ap.add_argument("--iris",         action="store_true",
                    help="Overlay iris circles and sphere-model gaze arrows")
    return ap.parse_args()


# ── OSC sender ───────────────────────────────────────────────────────

class OSCSender:
    def __init__(self, ip: str, port: int):
        try:
            from pythonosc import udp_client
            self._client = udp_client.SimpleUDPClient(ip, port)
            self._ok = True
            print(f"[OSC] Sending to {ip}:{port}")
        except ImportError:
            print("[OSC] python-osc not installed — OSC output disabled")
            self._ok = False

    def send_gaze(self, x_norm: float, y_norm: float, reliability: float = 1.0):
        if not self._ok:
            return
        try:
            self._client.send_message("/gaze",   [float(x_norm), float(y_norm)])
            self._client.send_message("/gaze/r", float(reliability))
        except Exception:
            pass

    def send_blink(self):
        if not self._ok:
            return
        try:
            self._client.send_message("/blink", 1)
        except Exception:
            pass

    def send_head(self, yaw: float, pitch: float, roll: float):
        if not self._ok:
            return
        try:
            self._client.send_message("/head", [float(yaw), float(pitch), float(roll)])
        except Exception:
            pass


# ── Tracking loop ────────────────────────────────────────────────────

def _tracking_loop(est: GazeEstimatorV12, cam: AsyncCamera,
                   screen: ScreenPlane, osc: OSCSender,
                   W: int, H: int, args,
                   dz_mm: float,
                   logger: logging.Logger = None):
    """Main tracking loop with state machine and EKF kappa updates."""

    drift_mon = DriftMonitor()
    _oef_screen = OneEuroFilterVec2(
        freq=60.0,
        mincutoff=getattr(config, 'OEF_SCREEN_MINCUTOFF', 1.5),
        beta=getattr(config, 'OEF_SCREEN_BETA', 0.007),
        dcutoff=getattr(config, 'OEF_SCREEN_DCUTOFF', 1.0),
    )

    state = State.CALIBRATED
    _converge_start: float | None = None   # wall time when CONVERGING entered
    _osc_interval = 1.0 / args.osc_hz if args.osc_hz > 0 else 0.0
    _last_osc     = 0.0
    last_x, last_y = W / 2.0, H / 2.0
    MAX_JUMP_PX = math.hypot(W, H) * 0.15
    frame_count = 0
    _last_log_time = 0.0   # for periodic residual logging
    _LOG_INTERVAL  = 2.0   # seconds between periodic residual log entries
    _recal_count   = 0

    def _log(msg: str):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    def _logd(msg: str):
        if logger:
            logger.debug(msg)

    if logger:
        logger.info(
            f"[TrackLoop] start — DRIFT_SOFT={config.DRIFT_SOFT_PX}px "
            f"DRIFT_HARD={config.DRIFT_HARD_PX}px "
            f"CONVERGE_WAIT={config.CONVERGE_WAIT_SECS}s "
            f"screen={W}x{H}"
        )

    est.set_kappa(config.KAPPA_YAW_DEG, config.KAPPA_PITCH_DEG)

    _log("[Track] Running — ESC to quit, 'r' for mini-recal")

    while True:
        frame = cam.read()
        if frame is None:
            cv2.waitKey(1)
            continue

        feat, is_blinking, dbg = est.process(frame)
        frame_count += 1
        now = time.monotonic()

        # Gaze position — computed when face+screen both valid; else hold last.
        gx_s, gy_s = last_x, last_y
        gaze_valid = False

        if feat is not None:
            if is_blinking:
                osc.send_blink()

            head_yaw   = float(feat[2])
            head_pitch = float(feat[3])
            head_roll  = float(dbg.head_roll)
            osc.send_head(head_yaw, head_pitch, head_roll)

            # ── Gaze prediction ────────────────────────────────────
            gaze_rays = dbg.gaze_rays
            xy = screen.fuse_rays(
                gaze_rays.left,  gaze_rays.right,
                weight_l=float(dbg.eye_quality_l),
                weight_r=float(dbg.eye_quality_r),
            )

            if xy is not None:
                gx_raw, gy_raw = xy

                # Overflow guard
                gx_frac_raw = gx_raw / W
                gy_frac_raw = gy_raw / H
                _CLIP_MARGIN = 1.5
                if (abs(gx_frac_raw - 0.5) > _CLIP_MARGIN or
                        abs(gy_frac_raw - 0.5) > _CLIP_MARGIN):
                    gx_raw, gy_raw = last_x, last_y

                # Jump guard
                jump = math.hypot(gx_raw - last_x, gy_raw - last_y)
                if jump > MAX_JUMP_PX and frame_count > 10:
                    gx_raw = last_x + (gx_raw - last_x) * 0.3
                    gy_raw = last_y + (gy_raw - last_y) * 0.3

                gx_s, gy_s = _oef_screen(gx_raw, gy_raw, t=now)
                last_x, last_y = gx_s, gy_s
                gaze_valid = True

        # ── Drift monitor & state machine ─────────────────────────
        if not args.no_drift and gaze_valid:
            drift_mon.update((gx_s, gy_s))

            residual_px = drift_mon.rolling_residual()
            drift_state = drift_mon.drift_state

            if now - _last_log_time >= _LOG_INTERVAL:
                _logd(f"[Residual] frame={frame_count} state={state} "
                      f"residual={residual_px:.1f}px drift={drift_state} "
                      f"gaze=({gx_s/W:.3f},{gy_s/H:.3f})")
                _last_log_time = now

            if state == State.CALIBRATED:
                if drift_state == 'HARD':
                    _log(f"[State] HARD drift detected — residual={residual_px:.1f}px "
                         f"(threshold={config.DRIFT_HARD_PX}px) → mini-recalibration")
                    state = State.RECAL
                elif drift_state == 'SOFT':
                    _log(f"[State] SOFT drift detected — residual={residual_px:.1f}px "
                         f"(threshold={config.DRIFT_SOFT_PX}px) "
                         f"suppressing OSC for {config.CONVERGE_WAIT_SECS:.0f}s")
                    state = State.CONVERGING
                    _converge_start = now

            elif state == State.CONVERGING:
                if drift_state == 'HARD':
                    _log(f"[State] CONVERGING→RECAL: HARD drift during wait "
                         f"residual={residual_px:.1f}px")
                    state = State.RECAL
                elif now - _converge_start >= config.CONVERGE_WAIT_SECS:
                    if drift_state == 'OK':
                        _log(f"[State] Drift settled — residual={residual_px:.1f}px "
                             f"→ back to CALIBRATED")
                        drift_mon.reset()
                        state = State.CALIBRATED
                    else:
                        _log(f"[State] Drift persists after {config.CONVERGE_WAIT_SECS:.0f}s wait — "
                             f"residual={residual_px:.1f}px drift={drift_state} "
                             f"→ mini-recalibration")
                        state = State.RECAL

            elif state == State.RECAL:
                pass

            if state == State.RECAL:
                _recal_count += 1
                _log(f"[State] Running mini-recalibration #{_recal_count}...")
                new_plane = run_mini_recalibration(est, cam, W, H, screen,
                                                   dz_mm=dz_mm, logger=logger)
                screen = new_plane
                drift_mon.reset()
                state = State.CALIBRATED
                _last_log_time = 0.0
                _log(f"[State] Mini-recalibration #{_recal_count} complete")

        # ── OSC output ─────────────────────────────────────────────
        suppress = (state == State.CONVERGING)
        if gaze_valid and not suppress and (now - _last_osc) >= _osc_interval:
            x_norm = float(np.clip(gx_s / W, 0.0, 1.0))
            y_norm = float(np.clip(gy_s / H, 0.0, 1.0))
            reliability = 1.0 - min(1.0, drift_mon.rolling_residual() / config.DRIFT_HARD_PX)
            osc.send_gaze(x_norm, y_norm, reliability)
            _last_osc = now

        # ── Preview / debug windows — always rendered ──────────────
        if args.preview or args.debug or args.mesh or args.iris:
            canvas = frame.copy()

            if feat is not None and dbg is not None:
                if args.mesh:
                    draw_face_mesh(canvas, dbg, args.width, args.height)
                if args.iris:
                    draw_iris_sphere(canvas, dbg)

            if gaze_valid:
                # Scale screen-space coords to camera-frame coords for dot
                gx_frac = gx_s / W
                gy_frac = gy_s / H
                gx_i = int(np.clip(gx_frac * args.width,  0, args.width  - 1))
                gy_i = int(np.clip(gy_frac * args.height, 0, args.height - 1))
                cv2.circle(canvas, (gx_i, gy_i), 18, (0, 255, 0), -1)
                cv2.circle(canvas, (gx_i, gy_i),  6, (0,   0, 0), -1)
            else:
                gx_frac = gy_frac = 0.0

            state_color = ((0, 255, 0) if state == State.CALIBRATED else
                           (0, 165, 255) if state == State.CONVERGING else (0, 0, 255))
            cv2.putText(canvas, state, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

            if feat is not None and dbg is not None:
                if args.debug:
                    draw_debug_panel(canvas, dbg, gx_frac, gy_frac, state,
                                     drift_px=drift_mon.rolling_residual())
                else:
                    cv2.putText(canvas,
                                f"x={gx_frac:.3f} y={gy_frac:.3f}  Z={dbg.Z_mm:.0f}mm",
                                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            else:
                cv2.putText(canvas, "No face", (10, 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)

            cv2.imshow("GazeTracker v12", canvas)

            if args.debug and feat is not None and dbg is not None:
                geo_img = draw_geometry_view(screen, dbg, gx_frac, gy_frac)
                cv2.imshow("GazeTracker v12 — Geometry", geo_img)

        # Key handling — always runs so ESC is never missed
        key = cv2.waitKey(1) & 0xFF
        if key == 27:    # ESC
            break
        if key == ord('r'):
            _log("[Key] Manual mini-recal triggered")
            state = State.RECAL
        if args.debug:
            orbit_handle_key(key)

    cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────

def main():
    args = _parse_args()
    W, H = get_screen_size()

    logger = _setup_logger()

    # Apply command-line overrides to config
    if args.diagonal is not None:
        config.SCREEN_DIAGONAL_INCHES = args.diagonal
    dz_mm = args.dz_mm if args.dz_mm is not None else config.SCKG_DZ_MM

    cam_calib = load_calib(args.load_calib)
    cam       = AsyncCamera(src=args.cam, width=args.width, height=args.height)
    est       = GazeEstimatorV12(
        img_w=args.width, img_h=args.height,
        mp_scale=args.mp_scale,
        blink_ratio=args.blink_ratio,
        starburst_rmin=args.sb_rmin,
        starburst_rmax=args.sb_rmax,
        camera_calib=cam_calib,
    )
    osc = OSCSender(args.osc_ip, args.osc_port)

    screen: ScreenPlane | None = None

    if args.calibrate:
        screen = run_calibration(est, cam, W, H, dz_mm=dz_mm)
        if screen is None:
            print("[Main] Calibration aborted.")
            cam.stop()
            return

    if screen is None:
        print("[Main] No calibration — run with --calibrate")
        cam.stop()
        return

    h_str = f"H={screen.H_mm:.0f}mm" if not math.isnan(screen.H_mm) else "affine-mapper"
    logger.info(f"[Main] Screen ready — {h_str}  tracking loop starting...")

    _tracking_loop(est, cam, screen, osc, W, H, args, dz_mm, logger=logger)

    cam.stop()
    logger.info("[Main] Done.")


if __name__ == "__main__":
    main()
