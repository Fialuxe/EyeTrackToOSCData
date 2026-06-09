# =============================================================================
# file    : camera_calib.py
# role    : Camera intrinsics calibration helpers.
#           Without calibration the system falls back to a 70° FOV estimate.
#
# one-off checkerboard calibration:
#   python -m gaze_tracker_v14 --camera-calibrate
#
# main_class    : CameraCalib  (.K, .dist, .available, .undistort())
# main_functions: load_calib(), save_calib(), run_checkerboard_calib(),
#                 run_checkerboard_calib_interactive()
# =============================================================================
"""GazeTracker v14 — camera_calib.py"""

from __future__ import annotations

import pathlib

import cv2
import numpy as np

__all__ = [
    "load_calib",
    "save_calib",
    "run_checkerboard_calib",
    "run_checkerboard_calib_interactive",
    "undistort_points",
    "CameraCalib",
]

_CALIB_JSON = pathlib.Path.home() / ".gaze_v14" / "camera.json"


class CameraCalib:
    def __init__(self, K: np.ndarray | None, dist: np.ndarray | None):
        self.K    = K
        self.dist = dist

    @property
    def available(self) -> bool:
        return self.K is not None and self.dist is not None

    def undistort(self, pts_2d: np.ndarray) -> np.ndarray:
        return undistort_points(pts_2d, self.K, self.dist)

    @classmethod
    def identity(cls) -> "CameraCalib":
        return cls(None, None)


def save_calib(path: str | pathlib.Path, K: np.ndarray, dist: np.ndarray) -> None:
    np.savez(str(path), K=K.astype(np.float64), dist=dist.astype(np.float64))
    print(f"[camera_calib] Saved to {path}")


def load_calib(path: str | pathlib.Path | None) -> CameraCalib:
    """Load from .npz or None → identity (no undistortion)."""
    if path is None:
        if _CALIB_JSON.with_suffix(".npz").exists():
            path = _CALIB_JSON.with_suffix(".npz")
        else:
            return CameraCalib.identity()
    p = pathlib.Path(path)
    if not p.exists():
        print(f"[camera_calib] {p} not found — using identity")
        return CameraCalib.identity()
    data = np.load(str(p))
    K    = data["K"].astype(np.float64)
    dist = data["dist"].astype(np.float64)
    print(f"[camera_calib] Loaded from {p}")
    return CameraCalib(K, dist)


def undistort_points(pts_2d: np.ndarray,
                     K: np.ndarray | None,
                     dist: np.ndarray | None) -> np.ndarray:
    if K is None or dist is None:
        return pts_2d
    pts = pts_2d.reshape(-1, 1, 2).astype(np.float32)
    out = cv2.undistortPoints(pts, K.astype(np.float32),
                              dist.astype(np.float32), P=K.astype(np.float32))
    return out.reshape(-1, 2).astype(pts_2d.dtype)


def run_checkerboard_calib(
        image_sources,
        board: tuple[int, int] = (9, 6),
        square_mm: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrate from an iterable of BGR arrays or file paths."""
    cols, rows = board
    obj_single = np.zeros((rows * cols, 3), np.float32)
    obj_single[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm

    obj_pts: list = []
    img_pts: list = []
    img_size       = None

    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
             | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)

    for src in image_sources:
        if isinstance(src, (str, pathlib.Path)):
            img = cv2.imread(str(src))
            if img is None:
                continue
        else:
            img = src
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
        if not ok:
            continue
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners  = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_pts.append(obj_single.copy())
        img_pts.append(corners)

    if len(obj_pts) < 6:
        raise ValueError(f"Only {len(obj_pts)} usable frames (need ≥ 6).")

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, img_size, None, None)
    print(f"[camera_calib] {len(obj_pts)} frames, RMS={rms:.3f} px")
    return K.astype(np.float64), dist.astype(np.float64), float(rms)


def run_checkerboard_calib_interactive(cam, width: int = 1280, height: int = 720,
                                        board: tuple[int, int] = (9, 6),
                                        square_mm: float = 25.0,
                                        target_frames: int = 20) -> CameraCalib:
    """Live guided checkerboard calibration.

    Press SPACE to capture a frame, ESC to finish early (needs ≥ 6 good frames).
    Result is saved to ~/.gaze_v14/camera.npz.
    Returns CameraCalib (identity if calibration fails).
    """
    WIN = "Camera Calibration — GazeTracker v14"
    cv2.namedWindow(WIN, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cols, rows = board
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
             | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)

    captured: list[np.ndarray] = []
    flash_until = 0.0
    import time

    while True:
        frame = cam.read()
        if frame is None:
            cv2.waitKey(1); continue

        canvas = cv2.resize(frame, (width, height))
        gray   = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)

        n = len(captured)
        status_color = (0, 255, 0) if ok else (0, 80, 220)
        status_text  = f"Board {'FOUND' if ok else 'not found'}  —  {n}/{target_frames} captured"

        import time as _time
        if _time.monotonic() < flash_until:
            canvas[:] = (255, 255, 255)
        else:
            if ok:
                cv2.drawChessboardCorners(canvas, (cols, rows), corners, ok)
            cv2.putText(canvas, status_text, (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
            cv2.putText(canvas, "SPACE: capture   ESC: finish",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(16) & 0xFF

        if key == 27:
            break
        if key == ord(' ') and ok:
            captured.append(canvas.copy())
            flash_until = _time.monotonic() + 0.1
            print(f"[camera_calib] Captured {len(captured)}/{target_frames}")
            if len(captured) >= target_frames:
                break

    cv2.destroyWindow(WIN)

    if len(captured) < 6:
        print("[camera_calib] Not enough frames — calibration skipped")
        return CameraCalib.identity()

    try:
        K, dist, rms = run_checkerboard_calib(captured, board=board, square_mm=square_mm)
    except ValueError as e:
        print(f"[camera_calib] {e}")
        return CameraCalib.identity()

    out_path = _CALIB_JSON.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_calib(out_path, K, dist)
    print(f"[camera_calib] Saved to {out_path}  (RMS={rms:.3f} px)")
    return CameraCalib(K, dist)
