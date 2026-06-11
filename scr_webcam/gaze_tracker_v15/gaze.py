# =============================================================================
# file    : gaze.py
# role    : GazeEstimatorV15 — per-frame pipeline.
#
# pipeline (per frame):
#   1. MediaPipe FaceMesh → 478 pixel landmarks + 5-point iris rings
#   2. Blink detection (EAR); reset One Euro Filters on blink onset
#   3. Iris detection — detect.detect_iris() → (cx, cy, r, occl, dbg, ellipse_params)
#   4. Head pose + depth — pose.estimate_head_pose() (PnP with calibrated iod_mm)
#   5. Gaze direction per eye (priority order):
#      5a. F1: iris_gaze_from_ellipse() — conic 3D unprojection (Świrski 2013)
#      5b. Fallback: iris_sphere_gaze() — classic sphere-ray intersection
#   6. F3: apply_corneal_refraction() on raw gaze direction
#   7. One Euro Filter on per-eye (yaw, pitch) in head-local space
#   8. F5: apply_kappa_with_ocr() — OCR-aware kappa correction
#   9. F6 (optional): appearance CNN residual correction
#  10. GazeRay assembly — camera-space unit vector + eyeball origin
#
# v15 vs v14:
#   - F1: iris ellipse 3D unprojection (iris_gaze_from_ellipse)
#   - F3: corneal refraction correction (apply_corneal_refraction)
#   - F5: OCR-aware kappa (apply_kappa_with_ocr + roll_deg)
#   - F4: calibrated iod_mm passed to estimate_head_pose
#   - F6: optional AppearanceModel from appearance.py
# =============================================================================
"""GazeTracker v15 — gaze.py"""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    from . import config
    from .geometry import (GazeRay, iris_sphere_gaze,
                            apply_kappa_with_ocr,
                            apply_corneal_refraction,
                            iris_gaze_from_ellipse)
    from .detect   import detect_iris
    from .pose     import estimate_head_pose
    from .filter   import OneEuroFilter2D
except ImportError:
    import config
    from geometry import (GazeRay, iris_sphere_gaze,
                          apply_kappa_with_ocr,
                          apply_corneal_refraction,
                          iris_gaze_from_ellipse)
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
    iod_px:         float = 0.0
    gaze_method_l:  str = "sphere"   # "ellipse" | "sphere" | "none"
    gaze_method_r:  str = "sphere"
    gaze_local_l:   np.ndarray | None = None  # head-local pre-kappa direction (for calibration)
    gaze_local_r:   np.ndarray | None = None


class GazeEstimatorV15:

    def __init__(self, img_w: int = 1280, img_h: int = 720,
                 mp_scale: float = 1.0,
                 camera_K: np.ndarray = None):
        self._img_w    = img_w
        self._img_h    = img_h
        self._mp_scale = mp_scale
        self._cam_K    = camera_K

        self._ky_l = config.KAPPA_YAW_DEG
        self._kp_l = config.KAPPA_PITCH_DEG
        self._ky_r = config.KAPPA_YAW_DEG
        self._kp_r = config.KAPPA_PITCH_DEG
        self._r_eye_mm = config.R_EYE_MM
        self._iod_mm   = config.IOD_MM
        # v16: per-eye angular gains from calibration. The geometric pipeline
        # has a systematic gain bias that a constant kappa offset cannot absorb
        # (ablation 2026-06-11: it railed every calibration variable to its
        # bound); these scale the pre-kappa (yaw, pitch) directly.
        self._gy_l = self._gp_l = 1.0
        self._gy_r = self._gp_r = 1.0

        oef_kw = dict(freq=60.0,
                      mincutoff=config.OEF_MINCUTOFF_HZ,
                      beta=config.OEF_BETA,
                      dcutoff=config.OEF_DCUTOFF_HZ)
        self._oef_l = OneEuroFilter2D(**oef_kw)
        self._oef_r = OneEuroFilter2D(**oef_kw)

        self._ear_hist     = []
        self._blink_end    = 0.0
        self._was_blinking = False

        self._appear_model = None
        # v16: APPEARANCE_ENABLED is the master switch (ablation: --no_appearance
        # sets it False before init); the model still only activates if the
        # ONNX file exists. Previously nothing ever set it True, so F6 could
        # never fire even with a deployed model.
        if config.APPEARANCE_ENABLED:
            self._try_load_appearance()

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

    def _try_load_appearance(self):
        """Load ONNX appearance model from ~/.gaze_v15/appearance.onnx if present."""
        try:
            from pathlib import Path
            model_path = Path.home() / ".gaze_v15" / "appearance.onnx"
            if model_path.exists():
                try:
                    from .appearance import AppearanceModel
                except ImportError:
                    from appearance import AppearanceModel
                self._appear_model = AppearanceModel(str(model_path))
                print(f"[v15] Appearance model loaded: {model_path}")
        except Exception:
            pass

    def set_kappa(self, kappa_yaw_l: float, kappa_pitch_l: float,
                  kappa_yaw_r: float, kappa_pitch_r: float,
                  r_eye_mm: float = None,
                  iod_mm: float = None,
                  gain_yaw_l: float = None, gain_pitch_l: float = None,
                  gain_yaw_r: float = None, gain_pitch_r: float = None):
        self._ky_l = kappa_yaw_l
        self._kp_l = kappa_pitch_l
        self._ky_r = kappa_yaw_r
        self._kp_r = kappa_pitch_r
        if r_eye_mm is not None:
            self._r_eye_mm = r_eye_mm
        if iod_mm is not None:
            self._iod_mm = iod_mm
        if gain_yaw_l   is not None: self._gy_l = gain_yaw_l
        if gain_pitch_l is not None: self._gp_l = gain_pitch_l
        if gain_yaw_r   is not None: self._gy_r = gain_yaw_r
        if gain_pitch_r is not None: self._gp_r = gain_pitch_r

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

        if is_blinking and not self._was_blinking:
            self._oef_l.reset()
            self._oef_r.reset()
        self._was_blinking = is_blinking

        # Iris detection — 6-tuple (cx, cy, r, occl, dbg, ellipse_params)
        def _iris(o_idx, i_idx, t_idx, b_idx, mp_c_idx):
            return detect_iris(
                gray,
                lm[o_idx], lm[i_idx], lm[t_idx], lm[b_idx],
                lm[mp_c_idx],
                starburst_rmin=4, starburst_rmax=26,
            )

        icx_l, icy_l, ir_l, occ_l, dbg_l, ell_l = _iris(_L_OUTER, _L_INNER, _L_TOP, _L_BOT, _L_IRIS)
        icx_r, icy_r, ir_r, occ_r, dbg_r, ell_r = _iris(_R_OUTER, _R_INNER, _R_TOP, _R_BOT, _R_IRIS)
        self._dbg_l = dbg_l
        self._dbg_r = dbg_r

        eq_l = float(np.clip(1.0 - occ_l, 0.0, 1.0)) * (0.0 if is_blinking else 1.0)
        eq_r = float(np.clip(1.0 - occ_r, 0.0, 1.0)) * (0.0 if is_blinking else 1.0)

        # Head pose + depth (F4: calibrated iod_mm)
        pose = estimate_head_pose(
            lm, img_w, img_h, focal,
            camera_K=self._cam_K,
            iris_r_l=ir_l if not is_blinking else None,
            iris_r_r=ir_r if not is_blinking else None,
            iod_mm=self._iod_mm,
        )
        R_head    = pose["R_head"]
        Z_mm      = pose["Z_mm"]
        yaw_deg   = pose["yaw_deg"]
        pitch_deg = pose["pitch_deg"]
        roll_deg  = pose["roll_deg"]
        iod_px    = pose["iod_px"]

        t_now  = now
        img_cx = img_w / 2.0
        img_cy = img_h / 2.0

        def _compute_gaze_ray(iris_cx, iris_cy, iris_r, ellipse_params,
                               socket_idx, oef, ky, kp, gy=1.0, gp=1.0):
            """Compute gaze ray for one eye. Returns (GazeRay|None, method_str)."""
            sock_px = lm[socket_idx]
            sock_3d = np.column_stack([sock_px, np.zeros(len(sock_px))])

            # Sanity check: iris radius should be < 45% of eye width.
            # Larger values mean a blink or a bad RANSAC fit on the eyelid.
            eye_w_px = float(np.linalg.norm(sock_px[0] - sock_px[1]))
            if iris_r > eye_w_px * 0.45 or iris_r < 2.0:
                return None, "none", None

            # Always run sphere model to get C_mm
            sphere_result = iris_sphere_gaze(
                iris_cx, iris_cy, sock_3d, iris_r,
                R_head, Z_mm, img_w, img_h,
                focal=focal, r_eye_mm=self._r_eye_mm,
            )
            if sphere_result is None:
                return None, "none", None
            _, _, gaze_cam_sphere, _, C_mm = sphere_result

            # F1: ellipse 3D unprojection (preferred when available)
            gaze_cam_raw = None
            method = "sphere"
            if ellipse_params is not None:
                e_cx, e_cy, semi_a, semi_b, angle_deg = ellipse_params
                gaze_ellipse = iris_gaze_from_ellipse(
                    semi_a, semi_b, angle_deg,
                    e_cx, e_cy,
                    C_mm, R_head,
                    focal, img_cx, img_cy,
                    self._r_eye_mm,
                )
                if gaze_ellipse is not None:
                    gaze_cam_raw = gaze_ellipse
                    method = "ellipse"

            if gaze_cam_raw is None:
                gaze_cam_raw = gaze_cam_sphere

            # F3: corneal refraction correction
            if config.CORNEAL_REFRACTION_ENABLED:
                gaze_cam_raw = apply_corneal_refraction(gaze_cam_raw, R_head)

            # Head-local space for One Euro Filter
            gaze_local = R_head.T @ gaze_cam_raw
            yaw_r   = math.degrees(math.atan2(gaze_local[0], -gaze_local[2]))
            pitch_r = math.degrees(math.atan2(
                gaze_local[1], math.sqrt(gaze_local[0]**2 + gaze_local[2]**2)))
            yaw_s, pitch_s = oef(yaw_r, pitch_r, t=t_now)

            # Smoothed PRE-GAIN direction in head-local space. This is what
            # gets stored in GazeFrame.gaze_local_* for calibration — the
            # calibrator fits its own trial gains on it, so applying our
            # current gains here would double-apply them.
            gl_s = np.array([
                math.sin(math.radians(yaw_s)) * math.cos(math.radians(pitch_s)),
                math.sin(math.radians(pitch_s)),
                -math.cos(math.radians(yaw_s)) * math.cos(math.radians(pitch_s)),
            ])

            # v16: calibrated angular gains (absorb the pipeline's systematic
            # gain bias), then F5: OCR-aware kappa
            yaw_g   = gy * yaw_s
            pitch_g = gp * pitch_s
            gl_g = np.array([
                math.sin(math.radians(yaw_g)) * math.cos(math.radians(pitch_g)),
                math.sin(math.radians(pitch_g)),
                -math.cos(math.radians(yaw_g)) * math.cos(math.radians(pitch_g)),
            ])
            gl_k = apply_kappa_with_ocr(gl_g, ky, kp, roll_deg)

            # F6: optional appearance residual
            if self._appear_model is not None and config.APPEARANCE_ENABLED:
                try:
                    try:
                        from .appearance import normalize_eye_crop
                    except ImportError:
                        from appearance import normalize_eye_crop
                    K_use = self._cam_K if self._cam_K is not None else np.array(
                        [[focal, 0, img_cx], [0, focal, img_cy], [0, 0, 1.0]])
                    side = 'left' if socket_idx[0] == _L_SOCKET[0] else 'right'
                    crop = normalize_eye_crop(frame, lm, R_head, K_use, side=side,
                                              target_size=config.APPEARANCE_CROP_SIZE)
                    if crop is not None:
                        d_yaw, d_pitch = self._appear_model.predict(crop, yaw_g, pitch_g)
                        yaw_corr   = yaw_g  + d_yaw
                        pitch_corr = pitch_g + d_pitch
                        gl_s_corr  = np.array([
                            math.sin(math.radians(yaw_corr)) * math.cos(math.radians(pitch_corr)),
                            math.sin(math.radians(pitch_corr)),
                            -math.cos(math.radians(yaw_corr)) * math.cos(math.radians(pitch_corr)),
                        ])
                        gl_k = apply_kappa_with_ocr(gl_s_corr, ky, kp, roll_deg)
                except Exception:
                    pass   # appearance is optional — degrade silently

            # Back to camera space
            gc_k = R_head @ gl_k
            gc_n = np.linalg.norm(gc_k)
            if gc_n < 1e-9:
                return None, "none", None
            gc_k /= gc_n
            return GazeRay(origin=C_mm, direction=gc_k), method, gl_s.copy()

        ray_l = ray_r = None
        gl_l  = gl_r  = None
        method_l = method_r = "none"
        if not is_blinking and eq_l > 0.1:
            ray_l, method_l, gl_l = _compute_gaze_ray(
                icx_l, icy_l, ir_l, ell_l,
                _L_SOCKET, self._oef_l, self._ky_l, self._kp_l,
                self._gy_l, self._gp_l)
        if not is_blinking and eq_r > 0.1:
            ray_r, method_r, gl_r = _compute_gaze_ray(
                icx_r, icy_r, ir_r, ell_r,
                _R_SOCKET, self._oef_r, self._ky_r, self._kp_r,
                self._gy_r, self._gp_r)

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
            iod_px=iod_px,
            gaze_method_l=method_l,
            gaze_method_r=method_r,
            gaze_local_l=gl_l,
            gaze_local_r=gl_r,
        )
