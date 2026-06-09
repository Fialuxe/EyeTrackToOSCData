# =============================================================================
# file    : gaze.py
# role    : GazeEstimatorV13 — per-frame pipeline.
#
# pipeline (per frame):
#   1. MediaPipe FaceMesh → 478 pixel landmarks + 5-point iris rings
#   2. Blink detection (EAR)
#   3. Iris detection — detect.detect_iris() per eye (RANSAC-Kasa, v13 new)
#   4. Head pose + depth — pose.estimate_head_pose() (4-source depth, v13 new)
#   5. Sphere model — geometry.iris_sphere_gaze() → gaze_local per eye
#   6. One Euro Filter on per-eye (yaw, pitch) in head-local space
#   7. Kappa correction → apply_kappa() in head-local space
#   8. GazeRay assembly — camera-space unit vector + eyeball origin
#
# public methods:
#   process(frame)              → GazeFrame | None
#   set_kappa(yaw_deg, pitch_deg)
#   get_socket_pts(side)        → np.ndarray of socket pixel coords (calibrate use)
# =============================================================================
"""GazeTracker v13 — gaze.py"""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    from . import config
    from .geometry import GazeRay, iris_sphere_gaze, apply_kappa
    from .detect   import detect_iris
    from .pose     import estimate_head_pose
    from .filter   import OneEuroFilter2D
except ImportError:
    import config
    from geometry import GazeRay, iris_sphere_gaze, apply_kappa
    from detect   import detect_iris
    from pose     import estimate_head_pose
    from filter   import OneEuroFilter2D


# ── MediaPipe landmark indices ────────────────────────────────────────

_L_OUTER  = 33;  _L_INNER  = 133
_L_TOP    = 159; _L_BOT    = 145
_L_IRIS   = 468  # iris centre

_R_OUTER  = 263; _R_INNER  = 362
_R_TOP    = 386; _R_BOT    = 374
_R_IRIS   = 473

_L_SOCKET = np.array([33, 133], dtype=np.int32)
_R_SOCKET = np.array([263, 362], dtype=np.int32)
_L_IRIS_RING = [468, 469, 470, 471, 472]
_R_IRIS_RING = [473, 474, 475, 476, 477]

_EAR_L_TOP = 160; _EAR_L_BOT = 144
_EAR_R_TOP = 387; _EAR_R_BOT = 373


# ── Output types ──────────────────────────────────────────────────────

@dataclass
class GazeRays:
    left:  GazeRay | None
    right: GazeRay | None


@dataclass
class GazeFrame:
    """All outputs for one frame."""
    gaze_rays:      GazeRays
    is_blinking:    bool
    Z_mm:           float
    head_yaw_deg:   float
    head_pitch_deg: float
    head_roll_deg:  float
    eye_quality_l:  float   # 0–1 iris confidence
    eye_quality_r:  float
    # diagnostic
    iris_cx_l:      float = 0.0
    iris_cy_l:      float = 0.0
    iris_r_l:       float = 0.0
    iris_cx_r:      float = 0.0
    iris_cy_r:      float = 0.0
    iris_r_r:       float = 0.0
    occl_ratio_l:   float = 0.0
    occl_ratio_r:   float = 0.0
    landmarks:      np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


# ── Estimator ─────────────────────────────────────────────────────────

class GazeEstimatorV13:

    def __init__(self, img_w: int = 1280, img_h: int = 720,
                 mp_scale: float = 1.0,
                 camera_K: np.ndarray = None):
        """
        Args:
            img_w/h      : expected frame size (pixels)
            mp_scale     : scale factor for MediaPipe input (1.0 = full res)
            camera_K     : 3×3 camera matrix from calibration, or None
        """
        self._img_w   = img_w
        self._img_h   = img_h
        self._mp_scale = mp_scale
        self._cam_K    = camera_K

        self._kappa_yaw   = config.KAPPA_YAW_DEG
        self._kappa_pitch = config.KAPPA_PITCH_DEG

        # One Euro Filter per eye (yaw, pitch) in head-local space
        oef_kw = dict(freq=60.0,
                      mincutoff=config.OEF_MINCUTOFF_HZ,
                      beta=config.OEF_BETA,
                      dcutoff=config.OEF_DCUTOFF_HZ)
        self._oef_l = OneEuroFilter2D(**oef_kw)
        self._oef_r = OneEuroFilter2D(**oef_kw)

        # EAR history for adaptive blink threshold
        self._ear_hist  = []
        self._blink_end = 0.0

        # MediaPipe
        import mediapipe as mp
        self._mp_face = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Cached last landmarks (for calibrate to read socket positions)
        self._last_lm: np.ndarray | None = None

    def set_kappa(self, kappa_yaw_deg: float, kappa_pitch_deg: float):
        self._kappa_yaw   = kappa_yaw_deg
        self._kappa_pitch = kappa_pitch_deg

    @property
    def focal_px(self) -> float:
        if self._cam_K is not None:
            return float(self._cam_K[0, 0])
        # 70° horizontal FOV fallback
        return self._img_w / (2.0 * math.tan(math.radians(35.0)))

    def get_socket_pts(self, side: str) -> np.ndarray | None:
        """Return (N, 2) socket landmark pixels from the last processed frame."""
        if self._last_lm is None:
            return None
        idx = _L_SOCKET if side == 'left' else _R_SOCKET
        return self._last_lm[idx].astype(np.float64)

    # ── Per-frame pipeline ────────────────────────────────────────

    def process(self, frame: np.ndarray) -> GazeFrame | None:
        """Process one BGR frame. Returns GazeFrame or None if no face."""
        img_w, img_h = self._img_w, self._img_h
        focal        = self.focal_px

        # MediaPipe
        small = cv2.resize(frame, (0, 0), fx=self._mp_scale, fy=self._mp_scale) \
                if self._mp_scale != 1.0 else frame
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res   = self._mp_face.process(rgb)
        if not res.multi_face_landmarks:
            return None

        mp_lm  = res.multi_face_landmarks[0].landmark
        mp_w   = int(small.shape[1])
        mp_h   = int(small.shape[0])
        scale  = 1.0 / self._mp_scale

        lm = np.array([[lk.x * mp_w * scale, lk.y * mp_h * scale]
                        for lk in mp_lm], dtype=np.float64)
        self._last_lm = lm

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Blink (EAR) ────────────────────────────────────────────
        def _ear(o, i, t, b):
            return (abs(lm[t][1]-lm[b][1])) / (abs(lm[o][0]-lm[i][0]) + 1e-6)
        ear = (_ear(_EAR_L_TOP, _EAR_L_BOT, _L_TOP, _L_BOT) +
               _ear(_EAR_R_TOP, _EAR_R_BOT, _R_TOP, _R_BOT)) / 2.0
        self._ear_hist.append(ear)
        if len(self._ear_hist) > 300:
            self._ear_hist.pop(0)
        ear_mean = float(np.mean(self._ear_hist)) if self._ear_hist else 0.3
        blink_thresh = ear_mean * 0.75
        now = time.monotonic()
        if ear < blink_thresh:
            self._blink_end = now + config.BLINK_HOLD_MS * 1e-3
        is_blinking = now < self._blink_end

        # ── Iris detection ─────────────────────────────────────────
        def _iris(o_idx, i_idx, t_idx, b_idx, mp_c_idx, ring_idx):
            return detect_iris(
                gray,
                lm[o_idx], lm[i_idx], lm[t_idx], lm[b_idx],
                lm[mp_c_idx],
                starburst_rmin=4, starburst_rmax=26,
            )

        icx_l, icy_l, ir_l, occ_l, _ = _iris(_L_OUTER, _L_INNER, _L_TOP, _L_BOT,
                                               _L_IRIS, _L_IRIS_RING)
        icx_r, icy_r, ir_r, occ_r, _ = _iris(_R_OUTER, _R_INNER, _R_TOP, _R_BOT,
                                               _R_IRIS, _R_IRIS_RING)

        # Eye quality: penalise occlusion and blink
        eq_l = float(np.clip(1.0 - occ_l, 0.0, 1.0)) * (0.0 if is_blinking else 1.0)
        eq_r = float(np.clip(1.0 - occ_r, 0.0, 1.0)) * (0.0 if is_blinking else 1.0)

        # ── Head pose + depth ──────────────────────────────────────
        pose = estimate_head_pose(lm, img_w, img_h, focal,
                                   iris_r_l=ir_l if not is_blinking else None,
                                   iris_r_r=ir_r if not is_blinking else None)
        R_head    = pose["R_head"]
        Z_mm      = pose["Z_mm"]
        yaw_deg   = pose["yaw_deg"]
        pitch_deg = pose["pitch_deg"]
        roll_deg  = pose["roll_deg"]

        # ── Sphere model ───────────────────────────────────────────
        t_now = now

        def _sphere_ray(iris_cx, iris_cy, iris_r, socket_idx, oef):
            sock_px = lm[socket_idx]
            sock_3d = np.column_stack([sock_px, np.zeros(len(sock_px))])
            result  = iris_sphere_gaze(
                iris_cx, iris_cy, sock_3d, iris_r,
                R_head, Z_mm, img_w, img_h, focal=focal)
            if result is None:
                return None, None, None
            yaw_r, pitch_r, gaze_cam, gaze_local, C_mm = result
            # Smooth in head-local space
            yaw_s, pitch_s = oef(yaw_r, pitch_r, t=t_now)
            # Kappa in head-local space → back to camera space
            gl_s = np.array([
                math.sin(math.radians(yaw_s)) * math.cos(math.radians(pitch_s)),
                math.sin(math.radians(pitch_s)),
                -math.cos(math.radians(yaw_s)) * math.cos(math.radians(pitch_s)),
            ])
            gl_k = apply_kappa(gl_s, self._kappa_yaw, self._kappa_pitch)
            gc_k = R_head @ gl_k
            gc_k /= np.linalg.norm(gc_k) + 1e-9
            return GazeRay(origin=C_mm, direction=gc_k), C_mm, gaze_cam

        ray_l = ray_r = None
        if not is_blinking and eq_l > 0.1:
            ray_l, _, _ = _sphere_ray(icx_l, icy_l, ir_l, _L_SOCKET, self._oef_l)
        if not is_blinking and eq_r > 0.1:
            ray_r, _, _ = _sphere_ray(icx_r, icy_r, ir_r, _R_SOCKET, self._oef_r)

        return GazeFrame(
            gaze_rays      = GazeRays(left=ray_l, right=ray_r),
            is_blinking    = is_blinking,
            Z_mm           = Z_mm,
            head_yaw_deg   = yaw_deg,
            head_pitch_deg = pitch_deg,
            head_roll_deg  = roll_deg,
            eye_quality_l  = eq_l,
            eye_quality_r  = eq_r,
            iris_cx_l=icx_l, iris_cy_l=icy_l, iris_r_l=ir_l,
            iris_cx_r=icx_r, iris_cy_r=icy_r, iris_r_r=ir_r,
            occl_ratio_l=occ_l, occl_ratio_r=occ_r,
            landmarks=lm,
        )
