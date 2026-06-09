# =============================================================================
# file    : main.py
# role    : Entry point, async camera, OSC, tracking loop.
#
# run:
#   python -m gaze_tracker_v13 --preview
#   python -m gaze_tracker_v13 --setup            # one-time screen config
#   python -m gaze_tracker_v13 --osc_ip 127.0.0.1 --osc_port 9000
#
# startup flow:
#   1. load screen config from ~/.gaze_v13/screen.json  (--setup if missing)
#   2. load kappa from ~/.gaze_v13/kappa.json  (run 3-pt calibration if missing)
#   3. tracking loop until ESC; 'c' = re-calibrate kappa
# =============================================================================
"""GazeTracker v13 — main.py"""

print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

import argparse
import math
import queue
import threading
import time

import cv2
import numpy as np

try:
    from . import config
    from .gaze      import GazeEstimatorV13
    from .screen    import ScreenPlane
    from .calibrate import build_screen, load_kappa, run_kappa_calibration, run_screen_setup
    from .filter    import OneEuroFilter2D
    from .camera_calib import load_calib
except ImportError:
    import config
    from gaze      import GazeEstimatorV13
    from screen    import ScreenPlane
    from calibrate import build_screen, load_kappa, run_kappa_calibration, run_screen_setup
    from filter    import OneEuroFilter2D
    from camera_calib import load_calib


# ── Async camera ──────────────────────────────────────────────────────

class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q       = queue.Queue(maxsize=1)
        self.running = True
        self._error  = None
        self.thread  = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            time.sleep(0.001)
            try:
                ok, frame = self.cap.read()
            except Exception as e:
                self._error = str(e); break
            if not ok:
                self._error = "cap.read() returned False"; break
            try:
                self.q.put_nowait(frame)
            except queue.Full:
                try: self.q.get_nowait()
                except queue.Empty: pass
                try: self.q.put_nowait(frame)
                except queue.Full: pass

    def read(self):
        try: return self.q.get_nowait()
        except queue.Empty: return None

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()


# ── OSC sender ────────────────────────────────────────────────────────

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

    def send_gaze(self, x: float, y: float, reliability: float = 1.0):
        if not self._ok: return
        try:
            self._client.send_message("/gaze",   [float(x), float(y)])
            self._client.send_message("/gaze/r", float(reliability))
        except Exception: pass

    def send_blink(self):
        if not self._ok: return
        try: self._client.send_message("/blink", 1)
        except Exception: pass

    def send_head(self, yaw: float, pitch: float, roll: float):
        if not self._ok: return
        try: self._client.send_message("/head", [float(yaw), float(pitch), float(roll)])
        except Exception: pass


# ── Helpers ───────────────────────────────────────────────────────────

def _screen_size():
    try:
        import tkinter as tk
        root = tk.Tk()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        return 1920, 1080


def _parse_args():
    ap = argparse.ArgumentParser(description="GazeTracker v13")
    ap.add_argument("--setup",     action="store_true",
                    help="Run one-time screen setup and exit")
    ap.add_argument("--calibrate", action="store_true",
                    help="Force new kappa calibration this session")
    ap.add_argument("--preview",   action="store_true")
    ap.add_argument("--osc_ip",    type=str,   default=config.OSC_IP)
    ap.add_argument("--osc_port",  type=int,   default=config.OSC_PORT)
    ap.add_argument("--osc_hz",    type=float, default=60.0)
    ap.add_argument("--cam",       type=int,   default=0)
    ap.add_argument("--width",     type=int,   default=1280)
    ap.add_argument("--height",    type=int,   default=720)
    ap.add_argument("--load_calib", type=str,  default=None,
                    help="Path to camera calibration JSON")
    return ap.parse_args()


# ── Tracking loop ─────────────────────────────────────────────────────

def _tracking_loop(est: GazeEstimatorV13, cam: AsyncCamera,
                   screen: ScreenPlane, osc: OSCSender,
                   W: int, H: int, args):
    oef_screen = OneEuroFilter2D(
        freq=60.0,
        mincutoff=config.OEF_SCREEN_MINCUTOFF,
        beta=config.OEF_SCREEN_BETA,
        dcutoff=config.OEF_SCREEN_DCUTOFF,
    )
    last_x, last_y = W / 2.0, H / 2.0
    MAX_JUMP  = math.hypot(W, H) * 0.15
    osc_dt    = 1.0 / args.osc_hz if args.osc_hz > 0 else 0.0
    last_osc  = 0.0
    frame_n   = 0

    print("[Track] Running — ESC to quit, 'c' to re-calibrate kappa")

    while True:
        frame = cam.read()
        if frame is None:
            cv2.waitKey(1); continue

        now = time.monotonic()
        gf  = est.process(frame)
        frame_n += 1

        gx, gy     = last_x, last_y
        gaze_valid = False

        if gf is not None:
            if gf.is_blinking:
                osc.send_blink()
            osc.send_head(gf.head_yaw_deg, gf.head_pitch_deg, gf.head_roll_deg)

            xy = screen.fuse_rays(gf.gaze_rays.left, gf.gaze_rays.right,
                                   weight_l=gf.eye_quality_l,
                                   weight_r=gf.eye_quality_r)
            if xy is not None:
                gx_raw, gy_raw = xy
                if abs(gx_raw / W - 0.5) < 1.5 and abs(gy_raw / H - 0.5) < 1.5:
                    jump = math.hypot(gx_raw - last_x, gy_raw - last_y)
                    if jump > MAX_JUMP and frame_n > 10:
                        gx_raw = last_x + (gx_raw - last_x) * 0.3
                        gy_raw = last_y + (gy_raw - last_y) * 0.3
                    gx, gy = oef_screen(gx_raw, gy_raw, t=now)
                    last_x, last_y = gx, gy
                    gaze_valid = True

        if gaze_valid and now - last_osc >= osc_dt:
            x_n = float(np.clip(gx / W, 0.0, 1.0))
            y_n = float(np.clip(gy / H, 0.0, 1.0))
            osc.send_gaze(x_n, y_n, 1.0)
            last_osc = now

        if args.preview:
            canvas = frame.copy()
            if gaze_valid:
                gxi = int(np.clip(gx / W * args.width,  0, args.width  - 1))
                gyi = int(np.clip(gy / H * args.height, 0, args.height - 1))
                cv2.circle(canvas, (gxi, gyi), 18, (0, 255, 0), -1)
                cv2.circle(canvas, (gxi, gyi),  6, (0,   0, 0), -1)
            if gf is not None:
                z_str = f"Z={gf.Z_mm:.0f}mm  yaw={gf.head_yaw_deg:.1f}°"
                cv2.putText(canvas, z_str, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            else:
                cv2.putText(canvas, "No face", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
            cv2.imshow("GazeTracker v13", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord('c'):
            print("[Key] Re-calibrating kappa...")
            res = run_kappa_calibration(est, cam, screen, W, H)
            if res:
                est.set_kappa(*res)

    cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────

def main():
    args  = _parse_args()
    W, H  = _screen_size()

    cam_calib = load_calib(args.load_calib)
    cam       = AsyncCamera(src=args.cam, width=args.width, height=args.height)

    # One-time screen setup mode
    if args.setup:
        run_screen_setup(cam, W, H)
        cam.stop()
        return

    # Build screen from stored config (runs setup UI if missing)
    screen = build_screen(cam, W, H)
    if screen is None:
        print("[Main] No screen config — run: python -m gaze_tracker_v13 --setup")
        cam.stop()
        return

    cam_K = cam_calib.K if cam_calib is not None else None
    est   = GazeEstimatorV13(
        img_w=args.width, img_h=args.height,
        camera_K=cam_K,
    )
    osc = OSCSender(args.osc_ip, args.osc_port)

    # Kappa: load saved or run 3-point calibration
    kappa = None if args.calibrate else load_kappa()
    if kappa is not None:
        print(f"[Kappa] Loaded from file: yaw={kappa[0]:.2f}° pitch={kappa[1]:.2f}°")
        est.set_kappa(*kappa)
    else:
        print("[Kappa] Running 3-point calibration...")
        kappa = run_kappa_calibration(est, cam, screen, W, H)
        if kappa:
            est.set_kappa(*kappa)

    _tracking_loop(est, cam, screen, osc, W, H, args)
    cam.stop()


if __name__ == "__main__":
    main()
