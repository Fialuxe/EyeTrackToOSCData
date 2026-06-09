# =============================================================================
# file    : appearance.py
# role    : F6 — Hybrid 3D appearance component.
#
# Components:
#   - normalize_eye_crop(): 3D pose-normalized eye crop (Zhang 2015 / Sugano 2014)
#   - AppearanceModel: runtime inference wrapper (ONNX first, PyTorch fallback)
#   - GazeResidualNet: MobileNetV3-Small + geometric head → (Δyaw, Δpitch) residual
#
# Model path:  ~/.gaze_v15/appearance.onnx  (ONNX, CPU inference)
#              ~/.gaze_v15/appearance.pth   (PyTorch fallback)
#
# Training:    see train_appearance.py (offline, requires MPIIFaceGaze + torch)
# =============================================================================
"""GazeTracker v15 — appearance.py"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

try:
    from . import config
except ImportError:
    import config

# ── Eye socket landmark indices ───────────────────────────────────────
_L_OUTER, _L_INNER = 33,  133
_R_OUTER, _R_INNER = 263, 362


# ── 3D pose-normalized eye crop ───────────────────────────────────────

def normalize_eye_crop(frame: np.ndarray,
                        landmarks: np.ndarray,
                        R_head: np.ndarray,
                        camera_K: np.ndarray,
                        side: str = 'left',
                        target_size: int = 48,
                        Z_mm: float | None = None,
                        d_norm_mm: float = 600.0) -> np.ndarray | None:
    """3D pose-normalized eye crop following Zhang 2015 / Sugano 2014.

    Warps the input frame by un-rotating the head pose (R_head.T), optionally
    scaling for a fixed virtual depth d_norm_mm, then crops and resizes the
    eye region to (target_size × target_size) grayscale.

    Args:
        frame      : BGR input frame (H×W×3)
        landmarks  : (478, 2) pixel landmark coords from MediaPipe
        R_head     : 3×3 head rotation matrix from pose.py
        camera_K   : 3×3 camera matrix (calibrated or pseudo)
        side       : 'left' | 'right'
        target_size: output crop size (px)
        Z_mm       : depth of the face in mm; if None, depth scaling is skipped
        d_norm_mm  : target normalized depth (mm) when Z_mm is provided

    Returns:
        float32 array of shape (target_size, target_size) in [0, 1], or None on failure.
    """
    h, w = frame.shape[:2]
    if landmarks is None or len(landmarks) < 468:
        return None

    # Eye socket centre and approximate width
    if side == 'left':
        outer_px = landmarks[_L_OUTER].astype(np.float64)
        inner_px = landmarks[_L_INNER].astype(np.float64)
    else:
        outer_px = landmarks[_R_OUTER].astype(np.float64)
        inner_px = landmarks[_R_INNER].astype(np.float64)

    center_px = (outer_px + inner_px) * 0.5
    eye_w_px  = float(np.linalg.norm(outer_px - inner_px))
    if eye_w_px < 4.0:
        return None

    # Normalization: R_norm = R_head.T (un-rotate head pose)
    R_norm = R_head.T.copy()

    # Optionally scale focal length for virtual depth
    focal = float(camera_K[0, 0])
    cx    = float(camera_K[0, 2])
    cy    = float(camera_K[1, 2])
    if Z_mm is not None and Z_mm > 50.0:
        s = d_norm_mm / Z_mm
        K_n = np.array([[focal * s, 0.0,       cx],
                         [0.0,       focal * s, cy],
                         [0.0,       0.0,       1.0]], dtype=np.float64)
    else:
        s   = 1.0
        K_n = camera_K.astype(np.float64).copy()

    # Perspective warp M = K_n @ R_norm @ K^{-1}
    K_inv = np.linalg.inv(camera_K.astype(np.float64))
    M = K_n @ R_norm @ K_inv

    warped = cv2.warpPerspective(frame, M, (w, h))

    # Eye centre in warped frame
    c_hom = M @ np.array([center_px[0], center_px[1], 1.0])
    if abs(c_hom[2]) < 1e-9:
        return None
    c_hom /= c_hom[2]
    cx_w, cy_w = float(c_hom[0]), float(c_hom[1])

    # Crop radius: scale eye width by depth-scale factor, add ×2 margin
    r = max(int(eye_w_px * s * 2.2), target_size // 2 + 4)

    x1 = max(0, int(cx_w) - r)
    y1 = max(0, int(cy_w) - r)
    x2 = min(w, int(cx_w) + r)
    y2 = min(h, int(cy_w) + r)

    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    crop = warped[y1:y2, x1:x2]
    if len(crop.shape) == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (target_size, target_size)).astype(np.float32) / 255.0
    return crop


# ── Runtime inference wrapper ─────────────────────────────────────────

class AppearanceModel:
    """Load and run a GazeResidualNet for (Δyaw, Δpitch) residual prediction.

    Tries ONNX runtime first (no PyTorch needed at inference time), then falls
    back to torch if onnxruntime is not installed.
    """

    def __init__(self, model_path: str):
        self._session    = None
        self._torch_model = None
        self._use_onnx   = False
        self._load(model_path)

    def _load(self, path: str):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Appearance model not found: {path}")

        if p.suffix == ".onnx":
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.inter_op_num_threads = 1
                opts.intra_op_num_threads = 2
                self._session  = ort.InferenceSession(str(p), opts,
                                                       providers=["CPUExecutionProvider"])
                self._use_onnx = True
                return
            except ImportError:
                print("[Appear] onnxruntime not found — trying PyTorch")
        self._load_torch(str(p))

    def _load_torch(self, path: str):
        import torch
        model = GazeResidualNet()
        ckpt  = torch.load(path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state)
        model.eval()
        self._torch_model = model

    def predict(self, crop: np.ndarray,
                yaw_deg: float, pitch_deg: float) -> tuple[float, float]:
        """Predict gaze residual (Δyaw_deg, Δpitch_deg).

        Args:
            crop     : (H, W) float32 in [0, 1]
            yaw_deg  : geometric gaze yaw in head-local space
            pitch_deg: geometric gaze pitch in head-local space

        Returns:
            (delta_yaw_deg, delta_pitch_deg)
        """
        crop_in = np.stack([crop, crop, crop], axis=0)[None].astype(np.float32)  # 1×3×H×W
        # Model trained with zero geo input (pure crop→absolute gaze regression).
        # Delta = model_output_degrees - geometric_estimate.
        geo_in  = np.zeros((1, 2), dtype=np.float32)

        if self._use_onnx:
            raw = self._session.run(None,
                                    {"crop": crop_in, "geo": geo_in})[0][0]
        else:
            import torch
            with torch.no_grad():
                t_crop = torch.from_numpy(crop_in)
                t_geo  = torch.from_numpy(geo_in)
                raw    = self._torch_model(t_crop, t_geo).numpy()[0]

        pred_yaw   = float(raw[0]) * 90.0  # un-normalise to degrees
        pred_pitch = float(raw[1]) * 90.0
        d_yaw   = float(np.clip(pred_yaw   - yaw_deg,   -10.0, 10.0))
        d_pitch = float(np.clip(pred_pitch - pitch_deg, -10.0, 10.0))
        return d_yaw, d_pitch


# ── GazeResidualNet (PyTorch — needed for training only) ─────────────

def _build_gaze_residual_net():
    """Build GazeResidualNet (deferred import to avoid hard torch dependency)."""
    import torch
    import torch.nn as nn
    try:
        import torchvision.models as tvm
        backbone = tvm.mobilenet_v3_small(weights="IMAGENET1K_V1")
    except Exception:
        import torchvision.models as tvm
        backbone = tvm.mobilenet_v3_small(pretrained=True)
    # Strip classifier head; keep AdaptiveAvgPool + flatten → 576-dim features
    backbone.classifier = nn.Identity()

    class _GazeResidualNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.geo_head = nn.Sequential(nn.Linear(2, 32), nn.Hardswish())
            self.fusion   = nn.Sequential(
                nn.Linear(576 + 32, 128), nn.Hardswish(),
                nn.Dropout(p=0.3),
                nn.Linear(128, 2),
            )

        def forward(self, crop, geo):
            feat    = self.backbone(crop)          # (B, 576)
            geo_f   = self.geo_head(geo)           # (B, 32)
            return self.fusion(torch.cat([feat, geo_f], dim=1))  # (B, 2)

    return _GazeResidualNet()


class GazeResidualNet:
    """Lazy proxy — only instantiates when PyTorch is actually available."""

    def __new__(cls):
        return _build_gaze_residual_net()


# ── Model path helpers ────────────────────────────────────────────────

def default_model_dir() -> Path:
    return Path.home() / ".gaze_v15"


def find_appearance_model() -> Path | None:
    """Return ONNX or .pth path from ~/.gaze_v15/, or None."""
    d = default_model_dir()
    for name in ("appearance.onnx", "appearance.pth"):
        p = d / name
        if p.exists():
            return p
    return None


def load_appearance_model(model_path: str | None = None) -> AppearanceModel | None:
    """Load AppearanceModel from path, or scan default dir if path is None."""
    p = Path(model_path) if model_path else find_appearance_model()
    if p is None:
        return None
    try:
        return AppearanceModel(str(p))
    except Exception as e:
        print(f"[Appear] Failed to load {p}: {e}")
        return None
