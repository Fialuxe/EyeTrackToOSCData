# =============================================================================
# file    : camera_calib.py
# role    : Camera intrinsics (focal length + distortion).
#           Optional but improves accuracy.  Without it the system assumes a
#           70° horizontal FOV to estimate focal length.
#
# when_needed:
#   If your webcam has significant lens distortion (barrel / pincushion),
#   iris detection and the sphere model will be more accurate with
#   a proper calibration file.
#
# one_off_calibration (run once, save the file):
#   from gaze_tracker_v12.camera_calib import run_checkerboard_calib, save_calib
#   K, dist, rms = run_checkerboard_calib(image_paths, board=(9,6))
#   save_calib("my_camera.npz", K, dist)
#
# runtime_usage:
#   Pass --load_calib my_camera.npz to main.py.
#   GazeEstimatorV12 uses K[0,0] as focal length and dist for undistortion.
#   Without the file: CameraCalib.identity() is used → no undistortion.
#
# main_class    : CameraCalib  (.K, .dist, .available, .undistort())
# main_functions: load_calib(), save_calib(), run_checkerboard_calib()
# =============================================================================
"""
camera_calib.py — OpenCV camera calibration helpers
====================================================
Provides checkerboard-based camera calibration, save/load of the camera
matrix (K) and distortion coefficients (dist), and an undistortPoints()
wrapper used by the gaze estimator to remove lens distortion from iris
ring landmarks before foreshortening computation.

Usage — one-off calibration (run interactively or offline):
    from gaze_tracker_v10.camera_calib import run_checkerboard_calib, save_calib
    K, dist, rms = run_checkerboard_calib(image_paths, board=(9,6))
    save_calib("camera_calib.npz", K, dist)

Usage — runtime undistortion:
    from gaze_tracker_v10.camera_calib import load_calib, undistort_points
    K, dist = load_calib("camera_calib.npz")
    pts_corrected = undistort_points(pts_2d, K, dist)   # (N,2) float32
"""

from __future__ import annotations
import pathlib
import numpy as np
import cv2

__all__ = [
    "load_calib",
    "save_calib",
    "run_checkerboard_calib",
    "undistort_points",
    "CameraCalib",
]


class CameraCalib:
    """Thin container for a camera intrinsics + distortion pair.

    Both attributes are ``None`` when calibration data is unavailable,
    which causes ``undistort_points()`` to return the input unchanged.
    """

    def __init__(self, K: np.ndarray | None, dist: np.ndarray | None):
        self.K    = K     # (3,3) float64 camera matrix
        self.dist = dist  # (1,5) or (1,4) distortion coefficients

    @property
    def available(self) -> bool:
        return self.K is not None and self.dist is not None

    def undistort(self, pts_2d: np.ndarray) -> np.ndarray:
        """Undistort (N,2) pixel points.  Returns unchanged if no calib."""
        return undistort_points(pts_2d, self.K, self.dist)

    @classmethod
    def identity(cls) -> "CameraCalib":
        return cls(None, None)


# ── I/O ──────────────────────────────────────────────────────────────────

def save_calib(path: str | pathlib.Path,
               K: np.ndarray,
               dist: np.ndarray) -> None:
    """Save camera matrix and distortion coefficients to a .npz file."""
    np.savez(str(path), K=K.astype(np.float64), dist=dist.astype(np.float64))
    print(f"[camera_calib] Saved to {path}")


def load_calib(path: str | pathlib.Path | None) -> CameraCalib:
    """Load calibration from a .npz file.

    Returns ``CameraCalib.identity()`` when path is None or the file does
    not exist — undistortion is then skipped automatically.
    """
    if path is None:
        return CameraCalib.identity()
    p = pathlib.Path(path)
    if not p.exists():
        print(f"[camera_calib] File not found: {p} — using identity (no undistortion)")
        return CameraCalib.identity()
    data = np.load(str(p))
    K    = data["K"].astype(np.float64)
    dist = data["dist"].astype(np.float64)
    print(f"[camera_calib] Loaded from {p}")
    return CameraCalib(K, dist)


# ── Undistortion ─────────────────────────────────────────────────────────

def undistort_points(pts_2d: np.ndarray,
                     K: np.ndarray | None,
                     dist: np.ndarray | None) -> np.ndarray:
    """Undistort (N,2) pixel coordinates.

    Returns the input array unchanged when K or dist is None.
    Uses cv2.undistortPoints with P=K so the output stays in the
    same pixel coordinate space (not normalised camera coordinates).
    """
    if K is None or dist is None:
        return pts_2d
    pts = pts_2d.reshape(-1, 1, 2).astype(np.float32)
    out = cv2.undistortPoints(pts, K.astype(np.float32),
                              dist.astype(np.float32), P=K.astype(np.float32))
    return out.reshape(-1, 2).astype(pts_2d.dtype)


# ── Checkerboard calibration ─────────────────────────────────────────────

def run_checkerboard_calib(
        image_sources,
        board: tuple[int, int] = (9, 6),
        square_mm: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibrate camera from checkerboard images.

    Args:
        image_sources: Iterable of file paths (str/Path) *or* BGR numpy
                       arrays (e.g. captured from cv2.VideoCapture).
        board:         Inner-corner count (cols, rows) of the checkerboard.
                       Default (9,6) fits a standard 10×7 board.
        square_mm:     Physical side length of each square in mm.

    Returns:
        (K, dist, rms_px) — camera matrix, distortion coefficients, and
        the mean reprojection error in pixels.

    Raises:
        ValueError: if fewer than 6 usable images are found.
    """
    cols, rows = board
    obj_pts_single = np.zeros((rows * cols, 3), np.float32)
    obj_pts_single[:, :2] = (
        np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    )

    obj_pts_all: list[np.ndarray] = []
    img_pts_all: list[np.ndarray] = []
    img_size: tuple[int, int] | None = None

    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
             | cv2.CALIB_CB_NORMALIZE_IMAGE
             | cv2.CALIB_CB_FAST_CHECK)

    for src in image_sources:
        if isinstance(src, (str, pathlib.Path)):
            img = cv2.imread(str(src))
            if img is None:
                print(f"[camera_calib] Could not read {src} — skipped")
                continue
        else:
            img = src  # assume BGR ndarray

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_size is None:
            img_size = (gray.shape[1], gray.shape[0])

        ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
        if not ok:
            continue

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        obj_pts_all.append(obj_pts_single.copy())
        img_pts_all.append(corners)

    if len(obj_pts_all) < 6:
        raise ValueError(
            f"[camera_calib] Only {len(obj_pts_all)} usable images found "
            f"(need ≥ 6).  Check board size ({cols}×{rows}) and image paths."
        )

    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_pts_all, img_pts_all, img_size, None, None
    )
    print(f"[camera_calib] Calibrated from {len(obj_pts_all)} images — "
          f"RMS reprojection error: {rms:.3f} px")
    return K.astype(np.float64), dist.astype(np.float64), float(rms)
