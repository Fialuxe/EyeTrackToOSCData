# =============================================================================
# file    : gaze.py
# role    : GazeEstimatorV14 — per-frame pipeline.
#
# pipeline (per frame):
#   1. MediaPipe FaceMesh → 478 pixel landmarks + 5-point iris rings
#   2. Blink detection (EAR); reset One Euro Filters on blink onset
#   3. Iris detection — detect.detect_iris() (starburst + RANSAC-Kasa + ellipse)
#   4. Head pose + depth — pose.estimate_head_pose() (PnP with SVD fallback)
#   5. Sphere model — geometry.iris_sphere_gaze() → gaze_local per eye
#   6. One Euro Filter on per-eye (yaw, pitch) in head-local space
#   7. Per-eye kappa correction → apply_kappa()
#   8. GazeRay assembly — camera-space unit vector + eyeball origin
#
# v14 vs v13:
#   - PnP head pose (pose.py) — passes camera_K
#   - Per-eye kappa (kappa_yaw_l/r, kappa_pitch_l/r)
#   - Personalised eyeball radius (r_eye_mm from calibration)
#   - Blink-onset OEF reset (prevents filter memory bleed after blink)
#   - GazeFrame now carries R_head (needed for calibration)
#
# public methods:
#   process(frame)              → GazeFrame | None
#   set_kappa(ky_l, kp_l, ky_r, kp_r, r_eye_mm=None)
#   get_socket_pts(side)        → np.ndarray of socket pixel coords
# =============================================================================
"""GazeTracker v14 — gaze.py"""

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


_L_OUTER  = 33;  _L_INNER  = 133
_L_TOP    = 159; _L_BOT    = 145
_L_IRIS   = 468

_R_OUTER  = 263; _R_INNER  = 362
_R_TOP    = 386; _R_BOT    = 374
_R_IRIS   = 473

_L_SOCKET = np.array([33, 133], dtype=np.int32)
_R_SOCKET = np.array([263, 362], dtype=np.int32)

_EAR_L_TOP = 160; _EAR_L_BOT = 144
_EAR_R_TOP = 387; _EAR_R_BOT = 373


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
    eye_quality_l:  float
    eye_quality_r:  float
    R_head:         np.ndarray = field(default_factory=lambda: np.eye(3))
    iris_cx_l:      float = 0.0
    iris_cy_l:      float = 0.0
    iris_r_l:       float = 0.0
    iris_cx_r:      float = 0.0
    iris_cy_r:      float = 0.0
    iris_r_r:       float = 0.0
    occl_ratio_l:   float = 0.0
    occl_ratio_r:   float = 0.0
    landmarks:      np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    Z_sources:      dict = field(default_factory=dict)


class GazeEstimatorV14:

    def __init__(self, img_w: int = 1280, img_h: int = 720,
                 mp_scale: float = 1.0,
                 camera_K: np.ndarray = None):
        self._img_w    = img_w
        self._img_h    = img_h
        self._mp_scale = mp_scale
        self._cam_K    = camera_K

        # Per-eye kappa angles (degrees) — set via set_kappa()
        self._ky_l = config.KAPPA_YAW_DEG
        self._kp_l = config.KAPPA_PITCH_DEG
        self._ky_r = config.KAPPA_YAW_DEG
        self._kp_r = config.KAPPA_PITCH_DEG
        self._r_eye_mm = config.R_EYE_MM

        oef_kw = dict(freq=60.0,
                      mincutoff=config.OEF_MINCUTOFF_HZ,
                      beta=config.OEF_BETA,
                      dcutoff=config.OEF_DCUTOFF_HZ)
        self._oef_l = OneEuroFilter2D(**oef_kw)
        self._oef_r = OneEuroFilter2D(**oef_kw)

        self._ear_hist    = []
        self._blink_end   = 0.0
        self._was_blinking = False

        import mediapipe as mp
        self._mp_face = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._last_lm: np.ndarray | None = None
        self._dbg_l:   dict | None = None
        self._dbg_r:   dict | None = None

    def set_kappa(self, kappa_yaw_l: float, kappa_pitch_l: float,
                  kappa_yaw_r: float, kappa_pitch_r: float,
                  r_eye_mm: float = None):
        self._ky_l = kappa_yaw_l
        self._kp_l = kappa_pitch_l
        self._ky_r = kappa_yaw_r
        self._kp_r = kappa_pitch_r
        if r_eye_mm is not None:
            self._r_eye_mm = r_eye_mm

    @property
    def focal_px(self) -> float:
        if self._cam_K is not None:
            return float(self._cam_K[0, 0])
        return self._img_w / (2.0 * math.tan(math.radians(35.0)))

    def get_socket_pts(self, side: str) -> np.ndarray | None:
        if self._last_lm is None:
            return None
        idx = _L_SOCKET if side == 'left' else _R_SOCKET
        return self._last_lm[idx].astype(np.float64)

    def process(self, frame: np.ndarray) -> GazeFrame | None:
        img_w, img_h = self._img_w, self._img_h
        focal        = self.focal_px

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

        # Blink (EAR)
        def _ear(o, i, t, b):
            return abs(lm[t][1] - lm[b][1]) / (abs(lm[o][0] - lm[i][0]) + 1e-6)
        ear = (_ear(_L_OUTER, _L_INNER, _L_TOP, _L_BOT) +
               _ear(_R_OUTER, _R_INNER, _R_TOP, _R_BOT)) / 2.0
        self._ear_hist.append(ear)
        if len(self._ear_hist) > 300:
            self._ear_hist.pop(0)
        ear_mean = float(np.mean(self._ear_hist)) if self._ear_hist else 0.3
        now = time.monotonic()
        if ear < ear_mean * 0.75:
            self._blink_end = now + config.BLINK_HOLD_MS * 1e-3
        is_blinking = now < self._blink_end

        # Reset OEF on blink onset (prevents filter bleed-through)
        if is_blinking and not self._was_blinking:
            self._oef_l.reset()
            self._oef_r.reset()
        self._was_blinking = is_blinking

        # Iris detection
        def _iris(o_idx, i_idx, t_idx, b_idx, mp_c_idx):
            return detect_iris(
                gray,
                lm[o_idx], lm[i_idx], lm[t_idx], lm[b_idx],
                lm[mp_c_idx],
                starburst_rmin=4, starburst_rmax=26,
            )

        icx_l, icy_l, ir_l, occ_l, dbg_l = _iris(_L_OUTER, _L_INNER, _L_TOP, _L_BOT, _L_IRIS)
        icx_r, icy_r, ir_r, occ_r, dbg_r = _iris(_R_OUTER, _R_INNER, _R_TOP, _R_BOT, _R_IRIS)
        self._dbg_l = dbg_l
        self._dbg_r = dbg_r

        eq_l = float(np.clip(1.0 - occ_l, 0.0, 1.0)) * (0.0 if is_blinking else 1.0)
        eq_r = float(np.clip(1.0 - occ_r, 0.0, 1.0)) * (0.0 if is_blinking else 1.0)

        # Head pose + depth (PnP with camera_K or pseudo-K)
        pose = estimate_head_pose(
            lm, img_w, img_h, focal,
            camera_K=self._cam_K,
            iris_r_l=ir_l if not is_blinking else None,
            iris_r_r=ir_r if not is_blinking else None,
        )
        R_head    = pose["R_head"]
        Z_mm      = pose["Z_mm"]
        yaw_deg   = pose["yaw_deg"]
        pitch_deg = pose["pitch_deg"]
        roll_deg  = pose["roll_deg"]

        # Sphere model with per-eye kappa
        t_now = now

        def _sphere_ray(iris_cx, iris_cy, iris_r, socket_idx, oef, ky, kp):
            sock_px = lm[socket_idx]
            sock_3d = np.column_stack([sock_px, np.zeros(len(sock_px))])
            result  = iris_sphere_gaze(
                iris_cx, iris_cy, sock_3d, iris_r,
                R_head, Z_mm, img_w, img_h,
                focal=focal, r_eye_mm=self._r_eye_mm,
            )
            if result is None:
                return None
            yaw_r, pitch_r, _, _, C_mm = result
            yaw_s, pitch_s = oef(yaw_r, pitch_r, t=t_now)
            gl_s = np.array([
                math.sin(math.radians(yaw_s)) * math.cos(math.radians(pitch_s)),
                math.sin(math.radians(pitch_s)),
                -math.cos(math.radians(yaw_s)) * math.cos(math.radians(pitch_s)),
            ])
            gl_k = apply_kappa(gl_s, ky, kp)
            gc_k = R_head @ gl_k
            gc_k /= np.linalg.norm(gc_k) + 1e-9
            return GazeRay(origin=C_mm, direction=gc_k)

        ray_l = ray_r = None
        if not is_blinking and eq_l > 0.1:
            ray_l = _sphere_ray(icx_l, icy_l, ir_l, _L_SOCKET,
                                 self._oef_l, self._ky_l, self._kp_l)
        if not is_blinking and eq_r > 0.1:
            ray_r = _sphere_ray(icx_r, icy_r, ir_r, _R_SOCKET,
                                 self._oef_r, self._ky_r, self._kp_r)

        return GazeFrame(
            gaze_rays      = GazeRays(left=ray_l, right=ray_r),
            is_blinking    = is_blinking,
            Z_mm           = Z_mm,
            head_yaw_deg   = yaw_deg,
            head_pitch_deg = pitch_deg,
            head_roll_deg  = roll_deg,
            eye_quality_l  = eq_l,
            eye_quality_r  = eq_r,
            R_head         = R_head,
            iris_cx_l=icx_l, iris_cy_l=icy_l, iris_r_l=ir_l,
            iris_cx_r=icx_r, iris_cy_r=icy_r, iris_r_r=ir_r,
            occl_ratio_l=occ_l, occl_ratio_r=occ_r,
            landmarks=lm,
            Z_sources=pose["Z_sources"],
        )
