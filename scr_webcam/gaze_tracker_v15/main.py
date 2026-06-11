# =============================================================================
# file    : main.py
# role    : Entry point, async camera, OSC, tracking loop.
#
# run:
#   python -m gaze_tracker_v15 --preview
#   python -m gaze_tracker_v15 --setup              # one-time screen config
#   python -m gaze_tracker_v15 --camera-calibrate   # checkerboard camera calib
#   python -m gaze_tracker_v15 --osc_ip 127.0.0.1 --osc_port 9000
#
# startup flow:
#   1. load screen config from ~/.gaze_v15/screen.json  (--setup if missing)
#   2. load kappa from ~/.gaze_v15/kappa.json  (run 5-pt calibration if missing)
#   3. tracking loop until ESC; 'c' = re-calibrate kappa
# =============================================================================
"""GazeTracker v15 — main.py"""

print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

import argparse
import math
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

try:
    from . import config
    from .gaze         import GazeEstimatorV15
    from .screen       import ScreenPlane
    from .calibrate    import build_screen, load_kappa, run_kappa_calibration, run_screen_setup
    from .filter       import SaccadeGatedFilter2D
    from .camera_calib import load_calib, run_checkerboard_calib_interactive
except ImportError:
    import config
    from gaze         import GazeEstimatorV15
    from screen       import ScreenPlane
    from calibrate    import build_screen, load_kappa, run_kappa_calibration, run_screen_setup
    from filter       import SaccadeGatedFilter2D
    from camera_calib import load_calib, run_checkerboard_calib_interactive


# ── Async camera ──────────────────────────────────────────────────────

class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720, flip_code=None):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.flip_code = flip_code   # None=no flip, 1=H-flip, 0=V-flip, -1=both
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
            if self.flip_code is not None:
                frame = cv2.flip(frame, self.flip_code)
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
    ap = argparse.ArgumentParser(description="GazeTracker v15")
    ap.add_argument("--setup",     action="store_true",
                    help="Run one-time screen setup and exit")
    ap.add_argument("--camera-calibrate", action="store_true",
                    help="Run guided checkerboard camera calibration and exit")
    ap.add_argument("--calibrate", action="store_true",
                    help="Force new kappa calibration this session")
    ap.add_argument("--preview",   action="store_true")
    ap.add_argument("--debug",     action="store_true",
                    help="Verbose overlay: iris fits, head axes, depth sources, kappa")
    ap.add_argument("--osc_ip",    type=str,   default=config.OSC_IP)
    ap.add_argument("--osc_port",  type=int,   default=config.OSC_PORT)
    ap.add_argument("--osc_hz",    type=float, default=60.0)
    ap.add_argument("--cam",       type=int,   default=0)
    ap.add_argument("--width",     type=int,   default=1280)
    ap.add_argument("--height",    type=int,   default=720)
    ap.add_argument("--load_calib", type=str,  default=None,
                    help="Path to .npz camera calibration file")
    ap.add_argument("--flip",      choices=["h", "v", "hv"], default=None,
                    help="Flip camera: h=horizontal, v=vertical, hv=both (180°)")
    return ap.parse_args()


# ── Debug overlay ─────────────────────────────────────────────────────

_FACE_PLANE_IDX = [10, 109, 338, 234, 454, 93, 323, 152, 176, 400, 168, 6, 21, 251]

_FIT_COLORS = {
    "ellipse": (0, 255, 80),    # green
    "circle":  (0, 220, 255),   # yellow
    "seed":    (60, 60, 255),   # red-ish
}


def _raw_angles(gf) -> str:
    """Return pre-kappa pitch/yaw string for debug overlay."""
    import math
    def _ang(gl):
        if gl is None:
            return "—"
        yaw   = math.degrees(math.atan2(gl[0], -gl[2]))
        pitch = math.degrees(math.atan2(gl[1], math.sqrt(gl[0]**2 + gl[2]**2)))
        return f"y={yaw:+.1f} p={pitch:+.1f}"
    return f"  RawL:{_ang(gf.gaze_local_l)}  RawR:{_ang(gf.gaze_local_r)}"


def _draw_debug_overlay(canvas: np.ndarray, gf, est, focal: float) -> None:
    """Verbose diagnostic overlay drawn on top of --preview canvas."""
    lm = gf.landmarks
    h, w = canvas.shape[:2]

    # ── 14 face-plane landmarks (used for PnP) ────────────────────────
    for idx in _FACE_PLANE_IDX:
        pt = (int(lm[idx][0]), int(lm[idx][1]))
        cv2.circle(canvas, pt, 3, (255, 220, 0), -1)

    # ── Per-eye iris fits ─────────────────────────────────────────────
    for cx, cy, ir, dbg in [
        (gf.iris_cx_l, gf.iris_cy_l, gf.iris_r_l, est._dbg_l),
        (gf.iris_cx_r, gf.iris_cy_r, gf.iris_r_r, est._dbg_r),
    ]:
        if dbg is None:
            continue
        x1 = dbg.get("roi_x1", 0)
        y1 = dbg.get("roi_y1", 0)
        ft = dbg.get("fit_type", "seed")
        col = _FIT_COLORS.get(ft, (200, 200, 200))

        # Starburst boundary points
        for bpt in dbg.get("boundary", []):
            bx = int(x1 + bpt[0])
            by = int(y1 + bpt[1])
            if 0 <= bx < w and 0 <= by < h:
                cv2.circle(canvas, (bx, by), 1, (160, 160, 255), -1)

        # Iris circle / ellipse
        icx, icy = int(cx), int(cy)
        cv2.circle(canvas, (icx, icy), max(1, int(ir)), col, 2)
        cv2.circle(canvas, (icx, icy), 3, col, -1)

        # Ellipse contour when active
        fe = dbg.get("fit_e")
        if ft == "ellipse" and fe is not None:
            ecx, ecy, ra, rb, ang = fe
            cv2.ellipse(canvas,
                        (int(x1 + ecx), int(y1 + ecy)),
                        (max(1, int(ra)), max(1, int(rb))),
                        ang, 0, 360, (0, 180, 80), 1)

    # ── Head-pose axes from nose tip ──────────────────────────────────
    # R_head columns = camera-space directions of head X/Y/Z axes.
    # Project 40 mm axis: δpx = focal / Z * v_cam * 40
    nose = lm[4]
    nose_pt = (int(nose[0]), int(nose[1]))
    Z = max(gf.Z_mm, 100.0)
    scale = focal / Z * 40.0
    for col_idx, col in [(0, (0, 0, 255)), (1, (0, 255, 0)), (2, (255, 80, 0))]:
        v = gf.R_head[:, col_idx]
        end = (int(nose_pt[0] + v[0] * scale),
               int(nose_pt[1] - v[1] * scale))   # flip Y for screen
        cv2.arrowedLine(canvas, nose_pt, end, col, 2, tipLength=0.25)

    # ── Text panel ────────────────────────────────────────────────────
    zs = gf.Z_sources
    def _z(key):
        v = zs.get(key)
        return f"{v:.0f}" if v is not None else "—"

    lines = [
        f"Z  fused={gf.Z_mm:.0f}mm  iod_px={gf.iod_px:.1f}",
        f"   iod={_z('iod')}  face={_z('face')}  nose={_z('nose')}",
        f"   iris_l={_z('iris_l')}  iris_r={_z('iris_r')}",
        f"Head  yaw={gf.head_yaw_deg:.1f}  pitch={gf.head_pitch_deg:.1f}  roll={gf.head_roll_deg:.1f}",
        f"Q  L={gf.eye_quality_l:.2f}  R={gf.eye_quality_r:.2f}  blink={'Y' if gf.is_blinking else 'N'}",
        f"Occl  L={gf.occl_ratio_l:.2f}  R={gf.occl_ratio_r:.2f}",
        f"Iris  L r={gf.iris_r_l:.1f} [{est._dbg_l.get('fit_type','?') if est._dbg_l else '?'}]"
        f"  R r={gf.iris_r_r:.1f} [{est._dbg_r.get('fit_type','?') if est._dbg_r else '?'}]",
        f"Gaze  L={gf.gaze_method_l}  R={gf.gaze_method_r}",
        _raw_angles(gf),
        f"Kappa  ky_L={est._ky_l:.2f}  kp_L={est._kp_l:.2f}",
        f"       ky_R={est._ky_r:.2f}  kp_R={est._kp_r:.2f}",
        f"r_eye={est._r_eye_mm:.1f}mm  iod={est._iod_mm:.1f}mm  focal={focal:.0f}px",
    ]
    bg_h = len(lines) * 18 + 8
    cv2.rectangle(canvas, (0, 30), (340, 30 + bg_h), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (6, 50 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)

    # ── Colour legend ─────────────────────────────────────────────────
    legend = [("Ellipse", (0, 255, 80)), ("Circle", (0, 220, 255)), ("Seed", (60, 60, 255))]
    for j, (label, col) in enumerate(legend):
        lx, ly = w - 100, 10 + j * 18
        cv2.circle(canvas, (lx, ly + 6), 5, col, -1)
        cv2.putText(canvas, label, (lx + 12, ly + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)


# ── Tracking loop ─────────────────────────────────────────────────────

def _tracking_loop(est: GazeEstimatorV15, cam: AsyncCamera,
                   screen: ScreenPlane, osc: OSCSender,
                   W: int, H: int, args):
    diag_px = math.hypot(W, H)
    # F8 (v16): saccade-gated One Euro — velocity thresholds scale with the
    # screen diagonal so config values stay resolution-independent.
    oef_screen = SaccadeGatedFilter2D(
        freq=60.0,
        fix_mincutoff=config.OEF_SCREEN_MINCUTOFF,
        sac_mincutoff=config.SACCADE_MINCUTOFF_HZ,
        beta=config.OEF_SCREEN_BETA,
        dcutoff=config.OEF_SCREEN_DCUTOFF,
        vel_on=config.SACCADE_VEL_ON_FRAC * diag_px,
        vel_off=config.SACCADE_VEL_OFF_FRAC * diag_px,
    )
    last_x, last_y = W / 2.0, H / 2.0
    MAX_JUMP  = diag_px * 0.15
    osc_dt    = 1.0 / args.osc_hz if args.osc_hz > 0 else 0.0
    last_osc  = 0.0
    frame_n   = 0
    # v16 blink hold: freeze gaze output during a blink and shortly after
    # reopen, while the iris detection re-stabilises.
    hold_until  = 0.0
    was_holding = False

    # Drift detection (Phase 2c): 3-second rolling gaze variance
    _gaze_hist     = deque(maxlen=180)
    _drift_warn_n  = 0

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
        holding    = False
        conf       = 0.0

        if gf is not None:
            if gf.is_blinking:
                osc.send_blink()
                hold_until = now + config.BLINK_REOPEN_SUPPRESS_MS / 1000.0
            osc.send_head(gf.head_yaw_deg, gf.head_pitch_deg, gf.head_roll_deg)

            holding = gf.is_blinking or now < hold_until
            if holding:
                # Blink hold: keep the last gaze; don't feed the filter the
                # garbage iris positions produced while the lid moves.
                was_holding = True
            else:
                if was_holding:
                    # The raw gaze may have moved during the hold — drop the
                    # stale velocity so the beta term doesn't pass the jump.
                    oef_screen.reset_derivative()
                    was_holding = False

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
                        conf = float(np.clip(max(gf.eye_quality_l,
                                                 gf.eye_quality_r), 0.0, 1.0))

        if gaze_valid:
            _gaze_hist.append((gx / W, gy / H))
        if (gaze_valid or holding) and now - last_osc >= osc_dt:
            x_n = float(np.clip(gx / W, 0.0, 1.0))
            y_n = float(np.clip(gy / H, 0.0, 1.0))
            osc.send_gaze(x_n, y_n, conf if not holding else 0.0)
            last_osc = now

        # Drift warning: if 3-second gaze variance is suspiciously low
        if len(_gaze_hist) == 180:
            var = float(np.var(np.array(_gaze_hist), axis=0).sum())
            if var < config.DRIFT_WARN_VARIANCE:
                _drift_warn_n += 1
            else:
                _drift_warn_n = 0

        if args.preview or args.debug:
            canvas = frame.copy()
            if gaze_valid:
                gxi = int(np.clip(gx / W * args.width,  0, args.width  - 1))
                gyi = int(np.clip(gy / H * args.height, 0, args.height - 1))
                cv2.circle(canvas, (gxi, gyi), 18, (0, 255, 0), -1)
                cv2.circle(canvas, (gxi, gyi),  6, (0,   0, 0), -1)
            if gf is not None:
                if not args.debug:
                    cv2.putText(canvas,
                                f"Z={gf.Z_mm:.0f}mm  yaw={gf.head_yaw_deg:.1f}°",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                else:
                    _draw_debug_overlay(canvas, gf, est, est.focal_px)
            else:
                cv2.putText(canvas, "No face", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
            if _drift_warn_n > 300:
                cv2.putText(canvas, "Drift? Press 'c' to recalibrate",
                            (10, args.height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 255), 1)
            cv2.imshow("GazeTracker v15", canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == ord('c'):
            print("[Key] Re-calibrating kappa...")
            res = run_kappa_calibration(est, cam, screen, W, H)
            if res:
                est.set_kappa(
                    res["kappa_yaw_l"], res["kappa_pitch_l"],
                    res["kappa_yaw_r"], res["kappa_pitch_r"],
                    r_eye_mm=res["r_eye_mm"],
                    iod_mm=res.get("iod_mm"),
                    gain_yaw_l=res.get("gain_yaw_l"), gain_pitch_l=res.get("gain_pitch_l"),
                    gain_yaw_r=res.get("gain_yaw_r"), gain_pitch_r=res.get("gain_pitch_r"),
                )

    cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────

def main():
    args  = _parse_args()
    W, H  = _screen_size()

    flip_code = {"h": 1, "v": 0, "hv": -1}.get(args.flip)
    cam = AsyncCamera(src=args.cam, width=args.width, height=args.height,
                      flip_code=flip_code)

    if args.camera_calibrate:
        run_checkerboard_calib_interactive(cam, args.width, args.height)
        cam.stop()
        return

    cam_calib = load_calib(args.load_calib)

    if args.setup:
        run_screen_setup(cam, W, H)
        cam.stop()
        return

    screen = build_screen(cam, W, H)
    if screen is None:
        print("[Main] No screen config — run: python -m gaze_tracker_v15 --setup")
        cam.stop()
        return

    cam_K = cam_calib.K if cam_calib.available else None
    est   = GazeEstimatorV15(
        img_w=args.width, img_h=args.height,
        camera_K=cam_K,
    )
    osc = OSCSender(args.osc_ip, args.osc_port)

    kappa = None if args.calibrate else load_kappa()
    if kappa is not None:
        print(f"[Kappa] Loaded: "
              f"L=({kappa['kappa_yaw_l']:.2f}°, {kappa['kappa_pitch_l']:.2f}°)  "
              f"R=({kappa['kappa_yaw_r']:.2f}°, {kappa['kappa_pitch_r']:.2f}°)  "
              f"r_eye={kappa['r_eye_mm']:.1f}mm  iod={kappa.get('iod_mm', 90.0):.1f}mm  "
              f"gain L={kappa.get('gain_yaw_l', 1.0):.2f}/{kappa.get('gain_pitch_l', 1.0):.2f} "
              f"R={kappa.get('gain_yaw_r', 1.0):.2f}/{kappa.get('gain_pitch_r', 1.0):.2f}")
        est.set_kappa(
            kappa["kappa_yaw_l"], kappa["kappa_pitch_l"],
            kappa["kappa_yaw_r"], kappa["kappa_pitch_r"],
            r_eye_mm=kappa["r_eye_mm"],
            iod_mm=kappa.get("iod_mm"),
            gain_yaw_l=kappa.get("gain_yaw_l"), gain_pitch_l=kappa.get("gain_pitch_l"),
            gain_yaw_r=kappa.get("gain_yaw_r"), gain_pitch_r=kappa.get("gain_pitch_r"),
        )
    else:
        print("[Kappa] Running 5-point calibration...")
        kappa = run_kappa_calibration(est, cam, screen, W, H)
        if kappa:
            est.set_kappa(
                kappa["kappa_yaw_l"], kappa["kappa_pitch_l"],
                kappa["kappa_yaw_r"], kappa["kappa_pitch_r"],
                r_eye_mm=kappa["r_eye_mm"],
                iod_mm=kappa.get("iod_mm"),
                gain_yaw_l=kappa.get("gain_yaw_l"), gain_pitch_l=kappa.get("gain_pitch_l"),
                gain_yaw_r=kappa.get("gain_yaw_r"), gain_pitch_r=kappa.get("gain_pitch_r"),
            )

    _tracking_loop(est, cam, screen, osc, W, H, args)
    cam.stop()


if __name__ == "__main__":
    main()
