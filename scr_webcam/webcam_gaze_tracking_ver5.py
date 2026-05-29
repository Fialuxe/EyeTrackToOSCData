"""
webcam_gaze_tracking_ver5.py  ── 3-D Eyeball Sphere Model + Reliability Signal
=================================================
[Reliability Signal — added per CoGaze paper (Section 3)]
  - ReliabilityEstimator: computes r ∈ [0,1] from two complementary sources:
    (1) Velocity variance of sphere-model gaze angles over N=12 frame rolling
        window (200 ms at 60 Hz, consistent with Salvucci & Goldberg minimum
        fixation duration). Low variance → stable fixation → r↑.
    (2) Cross-model angular disagreement between L2CS-Net (appearance CNN) and
        MediaPipe sphere model (geometry), both projected into head-local frame.
        Agreement → r↑; divergence → r↓.
    Both components normalized per user by 95th-percentile of the calibration
    session distribution and combined as weighted sum (default 0.5/0.5).
  - OSC message updated: /gaze [fx, fy, r] (r is 3rd element; OSC receivers
    that only read the first two values are unaffected).
  - Reliability normalization saved to / loaded from calibration file.

Improvements over webcam_gaze_tracking_ver4.py:

[Estimation Quality — Sphere Model]
  - iris_dx/dy (linear 2-D image displacement) replaced by sphere-model gaze angles.
    Principle: the eye is a sphere (R_eye ≈ 2 × R_iris). The iris center traces the sphere
    surface as the eye rotates. Gaze direction = normalize(iris_3D – C_eye).
    Why better: linear iris displacement has sphere-foreshortening nonlinearity
    (same 10° rotation produces different image displacement at 0° vs 30° eccentricity).
    atan2(dx, sqrt(R²-dx²-dy²)) recovers the true angle directly.

  - Eyeball center (C_eye) estimated from eye-socket landmarks (33,133,159,145 / 263,362,386,374).
    These are larger structures than the iris ring, so MediaPipe's monocular depth (z) is more
    reliable. Iris z is NEVER read directly — it is derived from the sphere constraint.
    Noise strategy: only 2-D (x,y) of the iris is used (accurate); z is algebraically computed.

  - Individual R_eye variation is self-cancelling: atan2(k·dx, k·sqrt(...)) = atan2(dx, sqrt(...)).
    Population variation (±5 %) has zero effect on computed gaze angle.

  - Kappa angle (offset between optical axis and foveal/visual axis, ~3–7° individual) is NOT
    modelled geometrically — it is absorbed by the calibration regression, same as before.

  - Fallback when sphere discriminant < 0 (extreme eccentricity / partial occlusion):
    arcsin-corrected 2-D displacement used instead; calibration compensates scale.

[Bug Fixes]
  - Spike-rejection logic: smoother.update() now gated BEHIND spike check. Previously the
    smoother state was corrupted by spike predictions, causing cascading rejections that looked
    like a mid-tracking freeze. Fix: check raw_jump BEFORE calling smoother.update().
  - Bootstrap fix: first valid prediction skips spike check (smoother.pos is None) to avoid
    rejecting the first real position when last_x/last_y is still at screen-centre init.

[Performance]
  - GazeEstimator(mp_scale=1.0 default): exposes CLI --mp_scale for optional downscaling;
    default kept at full resolution — 0.5 degraded landmark stability and caused tracking drops
  - SVD computed every frame (cached version caused visible jumps at 3-frame update boundaries)
  - cv2.resize to 224×224 before ToTensor — removes torchvision antialias Resize (~3× faster)
  - FACEMESH_CONTOURS / IRISES / ALL_LANDMARK_IDX precomputed as numpy arrays (no frozenset
    iteration overhead per frame in draw_face_mesh)
  - AdaptiveEMAFilter replaces Kalman+EMA double-smoother: velocity-adaptive alpha removes
    ~3-frame saccade lag while keeping fixation smoothing

Improvements over webcam_gaze_tracking_ver2.py:

[Critical Fixes]
  - AsyncCamera.read(): replaced empty-then-get TOCTOU with get_nowait()
    (old code could deadlock if background thread drained queue between check and get)
  - AsyncCamera._update(): exception handling + _error flag; silent thread death now
    surfaces as RuntimeError in the main loop instead of a frozen/empty display
  - AsyncCamera: maxsize=1 + put_nowait/discard pattern — guarantees "latest frame only"
    without a second TOCTOU window

[Performance]
  - GazeCalibrator.per_point_accuracy(): batched model.predict() instead of per-sample loop;
    mathematically equivalent (corrector is affine: mean(A*xi+b) = A*mean(xi)+b)
  - Tracking loop: math.hypot() instead of np.hypot() for scalar inputs (~2μs saved/frame)
  - --osc_hz N: rate-limit OSC sends (default 60 Hz); reduces UDP traffic at high camera fps

Improvements over webcam_gaze_tracker_opt.py:

[Performance]
  - Slim 10-dim features by default (vs 522-dim); --full-features to restore
  - Ridge+Poly2 by default; --eval-models benchmarks Ridge/Ridge+Poly2/Ridge+Poly3/MLP
    at calibration time and deploys the winner only
  - Japanese text rendered as cached BGRA sprites — no full-frame PIL
    round-trips per call
  - AsyncCamera thread yields CPU via 1 ms sleep per loop

[Stability]
  - --save-calib FILE / --load-calib FILE: persist trained model (joblib)
  - /gaze/lost OSC sent when face tracking drops; Kalman smoother is reset
  - --blink-ratio FLOAT (default 0.75): tune blink detection for your eyes
  - EAR adaptive threshold requires >= 30 history frames before activating (was 15)
  - BBoxStabilizer alpha raised to 0.40 (was 0.20) — face crop tracks faster
"""
print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

# Fast stdlib / lightweight libs — always imported at module level
print("Loading cv2...")
import cv2
print("Loading numpy...")
import numpy as np
print("Loading PIL...")
from PIL import Image, ImageDraw, ImageFont as _PILImageFont
print("Loading math...")
import math
print("Loading threading...")
import threading
print("Loading queue...")
import queue
print("Loading time...")
import time
print("Loading argparse...")
import argparse
print("Loading deque...")
from collections import deque
print("Loading lru_cache...")
from functools import lru_cache

# ── Heavy ML libraries are imported LAZILY inside the classes that use them ──
# torch + torchvision : 15–40 s cold-start on Windows
# mediapipe           : 3–8 s
# sklearn             : 2–5 s
# joblib / pythonosc  : <1 s each
# Moving them inside __init__ / fit() means:
#   - `python script.py --help`  → instant
#   - Bad-arg errors             → instant (argparse runs before any ML import)
#   - Normal run                 → ML loads once, cached in sys.modules forever after

# ──────────────────────────────────────────────────────────────────────
# Japanese/Unicode text rendering via Pillow
# ──────────────────────────────────────────────────────────────────────
_ja_font_cache: dict = {}

def _get_ja_font(size: int):
    if size not in _ja_font_cache:
        for path in [
            r"C:\Windows\Fonts\meiryo.ttc",
            r"C:\Windows\Fonts\YuGothM.ttc",
            r"C:\Windows\Fonts\msgothic.ttc",
            r"C:\Windows\Fonts\msmincho.ttc",
        ]:
            try:
                _ja_font_cache[size] = _PILImageFont.truetype(path, size)
                break
            except OSError:
                pass
        if size not in _ja_font_cache:
            _ja_font_cache[size] = _PILImageFont.load_default()
    return _ja_font_cache[size]


@lru_cache(maxsize=512)
def _render_text_sprite(text: str, font_size: int, color_bgr: tuple) -> np.ndarray:
    """Render text once into a minimal BGRA sprite, cached by content."""
    font = _get_ja_font(font_size)
    fill_rgba = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    dummy = Image.new("RGBA", (1, 1))
    draw  = ImageDraw.Draw(dummy)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        w  = max(1, bbox[2] - bbox[0] + 2)
        h  = max(1, bbox[3] - bbox[1] + 2)
        ox = -bbox[0] + 1
        oy = -bbox[1] + 1
    except AttributeError:          # Pillow < 9 fallback
        tw, th = draw.textsize(text, font=font)
        w, h, ox, oy = max(1, tw + 2), max(1, th + 2), 1, 1
    sprite_pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sprite_pil).text((ox, oy), text, font=font, fill=fill_rgba)
    arr = np.array(sprite_pil, dtype=np.uint8)   # H×W×4 RGBA
    return arr[:, :, [2, 1, 0, 3]]               # → BGRA

def put_text_ja(img: np.ndarray, text: str, org: tuple,
                font_size: int = 24, color_bgr=(255, 255, 255)) -> None:
    """Alpha-blit a cached text sprite onto a BGR image in-place."""
    if not text:
        return
    sprite = _render_text_sprite(text, font_size, tuple(color_bgr))
    sh, sw = sprite.shape[:2]
    h,  w  = img.shape[:2]
    x0, y0 = int(org[0]), int(org[1])
    dx0 = max(0, x0);       dy0 = max(0, y0)
    dx1 = min(w, x0 + sw);  dy1 = min(h, y0 + sh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx0 = dx0 - x0;  sy0 = dy0 - y0
    roi   = img[dy0:dy1, dx0:dx1].astype(np.float32)
    patch = sprite[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    img[dy0:dy1, dx0:dx1] = (roi * (1.0 - alpha)
                               + patch[:, :, :3].astype(np.float32) * alpha
                               ).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────
# Landmark Indices
# ──────────────────────────────────────────────────────────────────────
# This project uses mediapipe Face Mesh


LEFT_EYE_IDX = [
    107, 66, 105, 63, 70, 55, 65, 52, 53, 46,
    468, 469, 470, 471, 472,
    133, 33,
    173, 157, 158, 159, 160, 161, 246,
    155, 154, 153, 145, 144, 163, 7,
    243, 190, 56, 28, 27, 29, 30, 247,
    130, 25, 110, 24, 23, 22, 26, 112,
    244, 189, 221, 222, 223, 224, 225, 113,
    226, 31, 228, 229, 230, 231, 232, 233,
    193, 245, 128, 121, 120, 119, 118, 117,
    111, 35, 124, 143, 156,
]
RIGHT_EYE_IDX = [
    336, 296, 334, 293, 300, 285, 295, 282, 283, 276,
    473, 476, 475, 474, 477,
    362, 263,
    398, 384, 385, 386, 387, 388, 466,
    382, 381, 380, 374, 373, 390, 249,
    463, 414, 286, 258, 257, 259, 260, 467,
    359, 255, 339, 254, 253, 252, 256, 341,
    464, 413, 441, 442, 443, 444, 445, 342,
    446, 261, 448, 449, 450, 451, 452, 453,
    417, 465, 357, 350, 349, 348, 347, 346,
    340, 265, 353, 372, 383,
]
MUTUAL_IDX = [4, 10, 151, 9, 152, 234, 454, 58, 288]
ALL_LANDMARK_IDX = LEFT_EYE_IDX + RIGHT_EYE_IDX + MUTUAL_IDX

FACE_OVAL_IDS = [10,338,297,332,284,251,389,356,454,323,361,288,
                 397,365,379,378,400,377,152,148,176,149,150,136,
                 172,58,132,93,234,127,162,21,54,103,67,109]

# Define contours of face mesh
# Uses frozenset to ensure fast lookups
FACEMESH_CONTOURS = frozenset([
    #-------------------------------------Face Oval (顔の輪郭)---------------------------------
    (10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),
    (356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),
    (379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),
    (149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),
    (234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10), 

    #-------------------------------------Right Eye (右目)---------------------------------
    (33,7),(7,163),(163,144),(144,145),(145,153),(153,154),(154,155),
    (155,133),(133,173),(173,157),(157,158),(158,159),(159,160),(160,161),
    (161,246),(246,33),

    #-------------------------------------Left Eye (左目)--------------------------------
    (362,382),(382,381),(381,380),(380,374),(374,373),(373,390),(390,249),
    (249,263),(263,466),(466,388),(388,387),(387,386),(386,385),(385,384),
    (384,398),(398,362),

    #-------------------------------------Lips (唇・口)--------------------------------
    (61,146),(146,91),(91,181),(181,84),(84,17),(17,314),(314,405),(405,321),
    (321,375),(375,291),(291,409),(409,270),(270,269),(269,267),(267,0),
    (0,37),(37,39),(39,40),(40,185),(185,61),

    #-------------------------------------Right Eyebrow (右眉)--------------------------------
    (46,53),(53,52),(52,65),(65,55),(55,70),(70,63),(63,105),(105,66),(66,107),(107,46),

    #-------------------------------------Left Eyebrow (左眉)--------------------------------
    (276,283),(283,282),(282,295),(295,285),(285,300),(300,293),(293,334),
    (334,296),(296,336),(336,276),
])
FACEMESH_IRISES = frozenset([
    (468,469),(469,470),(470,471),(471,472),(472,468),
    (473,474),(474,475),(475,476),(476,477),(477,473),
])

# Precomputed as numpy arrays — eliminates frozenset iteration overhead in draw_face_mesh
_CONTOUR_IDX  = np.array(sorted(FACEMESH_CONTOURS), dtype=np.int32)   # M×2
_IRIS_IDX     = np.array(sorted(FACEMESH_IRISES),   dtype=np.int32)   # K×2
_ALL_FEAT_IDX = np.array(ALL_LANDMARK_IDX,           dtype=np.int32)   # N

# Iris ring landmark indices (center + 4 ring points per eye)
L_IRIS_RING = [468, 469, 470, 471, 472]
R_IRIS_RING = [473, 474, 475, 476, 477]

# Eye-socket landmarks used to estimate the 3-D eyeball centre (C_eye).
# Only the canthal corners (outer / inner) are used — they are anchored to the
# bony orbit and do NOT move when the eye rotates vertically.
# The eyelid-midpoint landmarks (159, 145 / 386, 374) were previously included
# but they track the iris edge as the eye moves up/down, making C_eye[1]
# partially follow the iris and systematically underestimating vertical gaze angle.
L_SOCKET_IDX = np.array([33,  133], dtype=np.int32)   # outer, inner canthi (left)
R_SOCKET_IDX = np.array([263, 362], dtype=np.int32)   # outer, inner canthi (right)

# Landmarks on the face plane surface (not protruding, expression-stable).
# Used for SVD-based face normal estimation — more robust than 4-point cross product.
FACE_PLANE_IDX = np.array([
    10, 109, 338,          # forehead (left, centre, right)
    234, 454,              # cheek outer (left, right)
    93,  323,              # cheek inner
    152, 176, 400,         # chin and jaw corners
    168, 6,                # nose bridge
    21,  251,              # temple
], dtype=np.int32)
# Reverted to the original 14 verified-stable landmarks from ver2.
# 116/345/123/352 were unverified against the actual MediaPipe 478-point topology.

# ──────────────────────────────────────────────────────────────────────
# Multi-Pose Phase Definitions
# ──────────────────────────────────────────────────────────────────────
CALIB_PHASES = [
    dict(
        name="FRONTAL",
        label_ja="正面",
        instruction_ja="正面をまっすぐ見てください",
        instruction_en="Face STRAIGHT to camera",
        yaw_center=0, yaw_tol=15,          # [-15, +15]
        pitch_center=0, pitch_tol=15,      # [-15, +15]
        color=(0, 220, 80),
    ),
    dict(
        name="LEFT",
        label_ja="左向き",
        instruction_ja="顔を左に向けてください（約20°）",
        instruction_en="Turn face LEFT ~20°",
        yaw_center=-20, yaw_tol=10,        # [-30, -10]
        pitch_center=0, pitch_tol=15,      # [-15, +15]
        color=(80, 180, 255),
    ),
    dict(
        name="RIGHT",
        label_ja="右向き",
        instruction_ja="顔を右に向けてください（約20°）",
        instruction_en="Turn face RIGHT ~20°",
        yaw_center=+20, yaw_tol=10,        # [+10, +30]
        pitch_center=0, pitch_tol=15,      # [-15, +15]
        color=(255, 160, 60),
    ),
    dict(
        name="UP",
        label_ja="上向き",
        instruction_ja="顔を少し上に向けてください",
        instruction_en="Tilt face slightly UP",
        yaw_center=0, yaw_tol=15,          # [-15, +15]
        pitch_center=-10, pitch_tol=10,    # [-20, 0]
        color=(255, 180, 180),
    ),
    dict(
        name="DOWN",
        label_ja="下向き",
        instruction_ja="顔を少し下に向けてください",
        instruction_en="Tilt face DOWN",
        yaw_center=0, yaw_tol=15,          # [-15, +15]
        pitch_center=+12, pitch_tol=8,     # [+4, +20]
        color=(120, 180, 255),
    ),
]

def phase_yaw_range(phase):
    c, t = phase["yaw_center"], phase["yaw_tol"]
    return c - t, c + t

def phase_pitch_range(phase):
    c, t = phase["pitch_center"], phase["pitch_tol"]
    return c - t, c + t


# ──────────────────────────────────────────────────────────────────────
# FaceMesh Drawing
# ──────────────────────────────────────────────────────────────────────
def draw_face_mesh(frame, landmarks, img_w, img_h,
                   draw_contours=True, draw_irises=True,
                   draw_all_points=True,
                   flipped=False, alpha=0.55):
    h, w = frame.shape[:2]

    def px(lm):
        x = (1.0 - lm.x) if flipped else lm.x
        return int(x * img_w), int(lm.y * img_h)

    pts = np.array([px(lm) for lm in landmarks], dtype=np.int32)
    overlay = frame.copy()

    if draw_all_points:
        for p in pts:
            if 0 <= p[0] < w and 0 <= p[1] < h:
                cv2.circle(overlay, tuple(p), 1, (80, 80, 80), -1)
                
    if draw_contours:
        valid_c = _CONTOUR_IDX[(_CONTOUR_IDX < len(pts)).all(axis=1)]
        for i, j in valid_c:
            cv2.line(overlay, tuple(pts[i]), tuple(pts[j]), (0, 200, 60), 1, cv2.LINE_AA)

    if draw_irises:
        valid_ir = _IRIS_IDX[(_IRIS_IDX < len(pts)).all(axis=1)]
        for i, j in valid_ir:
            cv2.line(overlay, tuple(pts[i]), tuple(pts[j]), (0, 220, 220), 1, cv2.LINE_AA)
        for idx, col in [(468, (0,255,255)), (473, (0,255,255))]:
            if idx < len(pts):
                cv2.drawMarker(overlay, tuple(pts[idx]), col, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    valid_f = _ALL_FEAT_IDX[_ALL_FEAT_IDX < len(pts)]
    for idx in valid_f:
        p = tuple(pts[idx])
        if 0 <= p[0] < w and 0 <= p[1] < h:
            cv2.circle(frame, p, 2, (180, 100, 255), -1)


# ──────────────────────────────────────────────────────────────────────
# Head Pose HUD & Pose Bars
# ──────────────────────────────────────────────────────────────────────
def draw_head_pose_hud(canvas, head_yaw_deg, head_pitch_deg,
                       cx=None, cy=None, radius=55,
                       phase=None, in_gate=False):
    """ヘッドポーズ矢印サークルをキャンバスに描画する。"""
    h, w = canvas.shape[:2]
    if cx is None: cx = w - radius - 20
    if cy is None: cy = radius + 20

    # 背景円
    cv2.circle(canvas, (cx, cy), radius, (30, 30, 30), -1)
    rim_color = (0, 220, 80) if in_gate else (100, 100, 100)
    cv2.circle(canvas, (cx, cy), radius, rim_color, 2)

    # 十字線
    cv2.line(canvas, (cx - radius, cy), (cx + radius, cy), (50,50,50), 1)
    cv2.line(canvas, (cx, cy - radius), (cx, cy + radius), (50,50,50), 1)

    # 矢印（ヨー=水平、ピッチ=垂直）
    yaw_r   = np.radians(head_yaw_deg)
    pitch_r = np.radians(head_pitch_deg)
    arrow_len = int(radius * 0.78)
    dx =  int(np.sin(yaw_r)    * arrow_len)
    dy =  int(np.sin(pitch_r)  * arrow_len)   # 下向き正
    ex, ey = cx + dx, cy + dy
    arr_col = phase["color"] if phase else (0, 220, 80)
    cv2.arrowedLine(canvas, (cx, cy), (ex, ey), arr_col, 2, tipLength=0.35)
    cv2.circle(canvas, (cx, cy), 4, (255, 255, 255), -1)

    # 数値
    txt = f"Y{head_yaw_deg:+.0f} P{head_pitch_deg:+.0f}"
    cv2.putText(canvas, txt,
                (cx - radius + 5, cy + radius + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, arr_col, 1, cv2.LINE_AA)

def draw_pose_bars(canvas, head_yaw_deg, head_pitch_deg, phase,
                   bar_x=None, bar_y=None, bar_w=None, bar_h=10,
                   yaw_range=(-50, 50), pitch_range=(-50, 50)):
    """
    ヨーとピッチ両方のバーを描画する。
    緑のゾーン = ターゲット範囲、カーソル = 現在の角度。
    """
    h, w = canvas.shape[:2]
    if bar_w is None: bar_w = w - 80
    if bar_x is None: bar_x = 40
    if bar_y is None: bar_y = h - (bar_h * 2) - 45  # 下部へ配置

    y_lo, y_hi = phase_yaw_range(phase)
    p_lo, p_hi = phase_pitch_range(phase)

    def draw_single_bar(val, v_min, v_max, t_lo, t_hi, y_offset, label_prefix):
        # バー背景
        cv2.rectangle(canvas, (bar_x, y_offset), (bar_x + bar_w, y_offset + bar_h),
                      (30, 30, 30), -1)
        cv2.rectangle(canvas, (bar_x, y_offset), (bar_x + bar_w, y_offset + bar_h),
                      (70, 70, 70), 1)

        def to_px(deg):
            t = (deg - v_min) / (v_max - v_min)
            return bar_x + int(np.clip(t, 0, 1) * bar_w)

        # ターゲットゾーン（フィルド）
        lo_px = to_px(t_lo)
        hi_px = to_px(t_hi)
        cv2.rectangle(canvas, (lo_px, y_offset), (hi_px, y_offset + bar_h),
                      (0, 60, 0), -1)
        cv2.rectangle(canvas, (lo_px, y_offset), (hi_px, y_offset + bar_h),
                      phase["color"], 1)

        # カーソル
        cur_px = to_px(val)
        in_zone = t_lo <= val <= t_hi
        cur_col = phase["color"] if in_zone else (80, 80, 255)
        cv2.line(canvas, (cur_px, y_offset - 4), (cur_px, y_offset + bar_h + 4),
                 cur_col, 3)

        # 0° マーク
        zero_px = to_px(0)
        cv2.line(canvas, (zero_px, y_offset), (zero_px, y_offset + bar_h),
                 (120, 120, 120), 1)

        # ラベル
        label_col = phase["color"] if in_zone else (150, 150, 150)
        txt = f"{label_prefix} {val:+.1f} deg   target [{t_lo:.0f} ~ {t_hi:.0f}]"
        cv2.putText(canvas, txt, (bar_x, y_offset - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, label_col, 1, cv2.LINE_AA)

    # 上段にYaw、下段にPitchを描画
    draw_single_bar(head_yaw_deg, yaw_range[0], yaw_range[1], y_lo, y_hi, bar_y, "Yaw")
    draw_single_bar(head_pitch_deg, pitch_range[0], pitch_range[1], p_lo, p_hi, bar_y + bar_h + 24, "Pitch")


# ──────────────────────────────────────────────────────────────────────
# AsyncCamera
# ──────────────────────────────────────────────────────────────────────
class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=1)   # maxsize=1: "latest frame only"
        self.running = True
        self._error: str | None = None
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            time.sleep(0.001)
            try:
                ret, frame = self.cap.read()
            except Exception as e:
                self._error = str(e)
                break
            if not ret:
                self._error = "cap.read() returned False — camera may be disconnected"
                break
            # put_nowait + discard-oldest: avoids TOCTOU between empty-check and get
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
        # get_nowait avoids TOCTOU race (empty-then-get could block forever if
        # background thread drains the queue between the two calls)
        try:
            return self.q.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()


# ──────────────────────────────────────────────────────────────────────
# Kalman + EMA Filter
# ──────────────────────────────────────────────────────────────────────
class KalmanEMAFilter:
    def __init__(self, ema_alpha=0.35, Q=1e-2, R=0.5):
        self.ema_alpha = ema_alpha
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix   = np.array(
                                                [[1,0,0,0],
                                                [0,1,0,0]],
                                                np.float32)
        self.kf.transitionMatrix    = np.array(
                                                [[1,0,1,0],
                                                [0,1,0,1],
                                                [0,0,1,0],
                                                [0,0,0,1]],
                                                np.float32)
        self.kf.processNoiseCov     = np.diag([Q, Q, Q*10, Q*10]).astype(np.float32)
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * float(R)
        self.kf.errorCovPost        = np.eye(4, dtype=np.float32)
        self.ema  = None
        self.init = False

    def reset(self):
        """Fix 7: no-arg reset — clears state; update() re-initializes on next call."""
        self.ema  = None
        self.init = False

    def update(self, x, y):
        if not self.init:
            self.kf.statePre  = np.array([[x],[y],[0],[0]], np.float32)
            self.kf.statePost = np.array([[x],[y],[0],[0]], np.float32)
            self.ema  = np.array([x, y], np.float32)
            self.init = True
            return x, y
        m = np.array([[x],[y]], np.float32)
        self.kf.predict()
        e = self.kf.correct(m)
        kx, ky = float(e[0,0]), float(e[1,0])
        self.ema = self.ema_alpha * np.array([kx, ky], np.float32) \
                 + (1 - self.ema_alpha) * self.ema
        return float(self.ema[0]), float(self.ema[1])


# ──────────────────────────────────────────────────────────────────────
# AdaptiveEMAFilter  (replaces Kalman+EMA double-smoother)
# ──────────────────────────────────────────────────────────────────────
class AdaptiveEMAFilter:
    """Velocity-adaptive EMA: fast alpha on saccades, slow alpha on fixations.

    Eliminates the ~3-frame lag that the prior Kalman+EMA double-smoother
    introduced on fast eye movements, while keeping fixation smoothing.
    """
    def __init__(self, alpha_slow: float = 0.2, alpha_fast: float = 0.9,
                 vel_threshold_px: float = 40.0):
        self.alpha_slow = alpha_slow
        self.alpha_fast = alpha_fast
        self.vel_thr    = vel_threshold_px
        self.pos: np.ndarray | None = None

    def reset(self):
        self.pos = None

    def update(self, x: float, y: float) -> tuple[float, float]:
        if self.pos is None:
            self.pos = np.array([x, y], np.float32)
            return x, y
        new = np.array([x, y], np.float32)
        t     = min(1.0, float(np.linalg.norm(new - self.pos)) / self.vel_thr)
        alpha = self.alpha_slow + t * (self.alpha_fast - self.alpha_slow)
        self.pos = alpha * new + (1.0 - alpha) * self.pos
        return float(self.pos[0]), float(self.pos[1])


# ──────────────────────────────────────────────────────────────────────
# ReliabilityEstimator
# ──────────────────────────────────────────────────────────────────────
class ReliabilityEstimator:
    """Computes gaze reliability r ∈ [0, 1] from two complementary sources.

    Component 1 — temporal stability (velocity variance):
        Variance of frame-to-frame sphere-model angle displacement over a
        rolling N_WINDOW=12-frame window (200 ms at 60 Hz, per Salvucci &
        Goldberg minimum fixation duration). Stable fixation → low variance
        → r↑; noise-driven drift → high variance → r↓.

    Component 2 — cross-model consistency (L2CS vs sphere):
        Angular disagreement between L2CS-Net and the MediaPipe sphere model,
        both projected into head-local frame. When two structurally different
        estimators agree the estimate is treated as reliable; when they diverge
        reliability is lower. Provides a signal-level validity check independent
        of temporal dynamics.

    Both components are normalized by the 95th-percentile of their distribution
    collected during the calibration session (per-user).  Combined:
        r = 1 − (w_vel · vel_norm + w_con · dis_norm)
    """
    N_WINDOW = 12   # 200 ms at 60 Hz

    def __init__(self, w_velocity: float = 0.5, w_consistency: float = 0.5):
        self.w_vel = w_velocity
        self.w_con = w_consistency
        self._angle_history: deque = deque(maxlen=self.N_WINDOW)
        self._calib_vel: list = []
        self._calib_dis: list = []
        # Conservative defaults — overwritten after finalize_normalization()
        self._p95_vel: float = 4.0    # deg² typical webcam fixation noise
        self._p95_dis: float = 8.0    # deg  typical L2CS–sphere gap
        self.is_normalized: bool = False

    @staticmethod
    def _sphere_avg(dbg) -> 'tuple[float, float] | None':
        """Average sphere-model yaw/pitch across both eyes; None if unavailable."""
        sl = getattr(dbg, 'sphere_l', None)
        sr = getattr(dbg, 'sphere_r', None)
        if sl is None and sr is None:
            return None
        yaws    = [s['yaw']   for s in (sl, sr) if s is not None]
        pitches = [s['pitch'] for s in (sl, sr) if s is not None]
        return float(np.mean(yaws)), float(np.mean(pitches))

    def _vel_variance(self) -> float:
        if len(self._angle_history) < 2:
            return 0.0
        h = list(self._angle_history)
        vels = [math.hypot(h[i+1][0] - h[i][0], h[i+1][1] - h[i][1])
                for i in range(len(h) - 1)]
        return float(np.var(vels))

    # ── calibration phase ───────────────────────────────────────────────
    def add_calibration_sample(self, dbg) -> None:
        """Collect one sample during calibration for 95th-percentile normalization."""
        sphere = self._sphere_avg(dbg)
        if sphere is None:
            return
        self._angle_history.append(sphere)
        self._calib_vel.append(self._vel_variance())
        disagreement = math.sqrt(
            (dbg.world_yaw   - sphere[0]) ** 2 +
            (dbg.world_pitch - sphere[1]) ** 2
        )
        self._calib_dis.append(disagreement)

    def finalize_normalization(self) -> None:
        """Compute 95th-percentile normalization constants from calibration samples."""
        if len(self._calib_vel) >= 10:
            self._p95_vel = max(float(np.percentile(self._calib_vel, 95)), 0.01)
        if len(self._calib_dis) >= 10:
            self._p95_dis = max(float(np.percentile(self._calib_dis, 95)), 0.01)
        self.is_normalized = True
        print(f"[Reliability] p95 vel_var={self._p95_vel:.3f} deg²  "
              f"p95 disagreement={self._p95_dis:.1f} deg  "
              f"(n_samples={len(self._calib_vel)})")

    # ── tracking phase ──────────────────────────────────────────────────
    def update(self, dbg) -> float:
        """Compute r ∈ [0, 1]. Returns 0.5 if sphere estimate unavailable."""
        sphere = self._sphere_avg(dbg)
        if sphere is None:
            return 0.5
        self._angle_history.append(sphere)
        vel_var      = self._vel_variance()
        disagreement = math.sqrt(
            (dbg.world_yaw   - sphere[0]) ** 2 +
            (dbg.world_pitch - sphere[1]) ** 2
        )
        vel_norm = min(1.0, vel_var      / self._p95_vel)
        dis_norm = min(1.0, disagreement / self._p95_dis)
        r = 1.0 - (self.w_vel * vel_norm + self.w_con * dis_norm)
        return float(max(0.0, r))

    # ── persistence ─────────────────────────────────────────────────────
    def norm_params(self) -> dict:
        return {
            'p95_vel':      self._p95_vel,
            'p95_dis':      self._p95_dis,
            'w_vel':        self.w_vel,
            'w_con':        self.w_con,
            'is_normalized': self.is_normalized,
        }

    def load_norm_params(self, d: dict) -> None:
        self._p95_vel      = d.get('p95_vel',      self._p95_vel)
        self._p95_dis      = d.get('p95_dis',      self._p95_dis)
        self.w_vel         = d.get('w_vel',         self.w_vel)
        self.w_con         = d.get('w_con',         self.w_con)
        self.is_normalized = d.get('is_normalized', False)


# ──────────────────────────────────────────────────────────────────────
# BBoxStabilizer
# ──────────────────────────────────────────────────────────────────────
class BBoxStabilizer:
    def __init__(self, alpha=0.40):   # Fix 3: raised from 0.20 to 0.40
        self.alpha = alpha
        self.bbox  = None

    def update(self, b):
        if self.bbox is None:
            self.bbox = np.array(b, np.float32)
        else:
            self.bbox = self.alpha * np.array(b, np.float32) + (1-self.alpha)*self.bbox
        return [int(v) for v in self.bbox]


# ──────────────────────────────────────────────────────────────────────
# GazeEstimator
# ──────────────────────────────────────────────────────────────────────
class GazeEstimator:
    FEAT_FACE_NORM = slice(0,   513)
    FEAT_HEAD_POS  = slice(513, 516)
    FEAT_L2CS      = slice(516, 518)
    FEAT_IRIS      = slice(518, 522)
    FEAT_DIM       = 522

    # Slim feature layout (12 dims) — ver5 replaces iris_dx/dy with sphere-model angles:
    #   [0,1]  l2cs_yaw/pitch          — CNN appearance estimate (camera-frame, strong signal)
    #   [2,3]  l_yaw_sphere/l_pitch_sphere
    #                                  — left eye rotation angles from 3-D sphere model,
    #                                    head-local frame (R_head.T applied).
    #                                    Geometrically correct: atan2(dx, sqrt(R²-r²))
    #                                    recovers true angle, eliminating cos(θ) foreshortening.
    #   [4,5]  r_yaw_sphere/r_pitch_sphere — same for right eye
    #   [6,7]  head_yaw/pitch (deg)    — face orientation conditioning
    #   [8]    head_size               — inter-eye distance proxy for viewing distance
    #   [9]    l_yaw_sphere + r_yaw_sphere — vergence (binocular horizontal disparity, sphere-space)
    #   [10]   head_roll (deg)         — head tilt: without this a tilted head mixes x/y gaze
    #                                    in feature space and the regression cannot compensate.
    #   [11]   head_x [0,1]            — face horizontal position in frame; corrects for camera
    #                                    parallax (same gaze angle maps to different screen px
    #                                    depending on where the face sits in the camera view).
    #
    # Design rationale:
    #   ver4 used image-space iris_dx/dy. These have a sphere-foreshortening nonlinearity:
    #   the same 10° rotation produces ~0.174·R displacement near centre but ~0.143·R at 30°.
    #   Ridge+Poly2 must learn this curve from calibration data.
    #   ver5 removes the nonlinearity analytically so the regression only needs to learn a
    #   near-linear kappa-angle offset + scale, reducing calibration sample requirements.
    SLIM_FEAT_DIM = 12
    FULL_FEAT_DIM = 522

    def __init__(self, img_w, img_h, model_path="models/L2CSNet_gaze360.pkl",
                 slim_features: bool = True, blink_ratio: float = 0.75,
                 l2cs_every: int = 1, mp_scale: float = 1.0):
        # Deferred heavy imports — first call takes 15–50 s; subsequent calls are
        # a sys.modules dict lookup (~50 ns) because Python caches loaded modules.
        print("[Loading] torch ...", flush=True)
        import torch
        print("[Loading] torchvision ...", flush=True)
        import torchvision                          # needed for torchvision.models.resnet
        import torchvision.transforms as transforms
        print("[Loading] mediapipe ...", flush=True)
        import mediapipe as mp
        print("[Loading] L2CS ...", flush=True)
        from l2cs import L2CS

        # MediaPipe runs on a downscaled frame; landmarks stay in [0,1] normalized space
        self.mp_w = max(1, int(img_w * mp_scale))
        self.mp_h = max(1, int(img_h * mp_scale))
        self.img_w = self.mp_w   # _tight_crop slices from the downscaled rgb frame
        self.img_h = self.mp_h
        self.slim_features = slim_features
        self.blink_ratio   = blink_ratio
        self.l2cs_every    = max(1, l2cs_every)
        self._l2cs_frame   = 0
        self._l2cs_yaw_cache   = 0.0
        self._l2cs_pitch_cache = 0.0
        self.feat_dim = self.SLIM_FEAT_DIM if slim_features else self.FULL_FEAT_DIM
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,   # easier initial acquisition
            min_tracking_confidence=0.6,    # reverted — 0.8 caused more re-detections → jumps
        )
        self.bbox_stab = BBoxStabilizer(alpha=0.40)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16   = torch.cuda.is_available()
        self.l2cs   = L2CS(block=torchvision.models.resnet.Bottleneck,
                           layers=[3,4,6,3], num_bins=90)
        print(f"[Loading] L2CS weights ({model_path}) ...", flush=True)
        try:
            state = torch.load(model_path, map_location=self.device, weights_only=True)
        except TypeError:   # PyTorch < 2.0 lacks weights_only param
            state = torch.load(model_path, map_location=self.device)
        self.l2cs.load_state_dict(state)
        self.l2cs.to(self.device).eval()
        if self.fp16: self.l2cs.half()
        print("[Loading] Ready.", flush=True)
        # Resize omitted here — cv2.resize(crop, (224,224)) before ToTensor is
        # ~3× faster than torchvision antialias Resize on variable-size crops
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ])
        self.idx_tensor = None
        self._ear_history = deque(maxlen=60)
        # EMA caches for sphere-model gaze angles (left/right eye, [yaw_deg, pitch_deg]).
        # Sphere angles are computed from single-frame MediaPipe landmarks which carry
        # per-frame noise (~0.5–2 px). EMA with α=0.45 gives a ~2-frame effective window —
        # enough to kill single-frame spikes without adding perceptible lag.
        # Separate from L2CS EMA (α=0.4) because the two signals have different noise profiles.
        self._sphere_l_cache = np.zeros(2, dtype=np.float64)  # [yaw, pitch] left eye
        self._sphere_r_cache = np.zeros(2, dtype=np.float64)  # [yaw, pitch] right eye
        # Separate init flags per eye: using a shared flag caused _sphere_r_cache to be
        # initialised with the left-eye values (raw_l) on the first frame, corrupting the
        # first right-eye EMA step with the wrong starting point.
        self._sphere_l_init = False
        self._sphere_r_init = False
        # World gaze EMA state (display only — does not affect calibration features).
        self._world_yaw_ema   = 0.0
        self._world_pitch_ema = 0.0
        self._world_ema_init  = False
        # Head-pose rotation matrix EMA (SO(3) stabilization).
        # Anchoring SVD axes to absolute image directions breaks at non-frontal
        # angles: far-side landmark z noise can flip y_axis[1] around 0,
        # causing the flip guard to trigger inconsistently → frame-to-frame
        # R_head jumps → yaw/pitch jitter specifically at ~20° left yaw.
        # This EMA + polar-decomposition re-projection absorbs that noise.
        self._R_head_ema: np.ndarray | None = None

    def reset_head_pose(self) -> None:
        """Reset R_head EMA so the next detected face bootstraps cleanly."""
        self._R_head_ema = None

    def _ear(self, lm):
        """6-point EAR (Soukupová & Čech 2016) — two vertical chords per eye.
        More robust than 2-point: single lid-centre point is the noisiest landmark."""
        def _e6(o, i, t1, t2, b1, b2):
            pts   = np.array([[lm[k].x, lm[k].y] for k in [o, i, t1, t2, b1, b2]])
            horiz = np.linalg.norm(pts[0] - pts[1]) + 1e-9
            v1    = np.linalg.norm(pts[2] - pts[4])   # t1–b1
            v2    = np.linalg.norm(pts[3] - pts[5])   # t2–b2
            return (v1 + v2) / (2.0 * horiz)
        left  = _e6(33,  133, 160, 158, 144, 153)
        right = _e6(263, 362, 387, 385, 373, 380)
        return (left + right) / 2.0

    def _face_normalized_features(self, lm_list, all_points_px):
        left_corner  = all_points_px[33]
        right_corner = all_points_px[263]
        top_of_head  = all_points_px[10]
        eye_center = (left_corner + right_corner) / 2.0

        x_axis = right_corner - left_corner
        x_axis /= np.linalg.norm(x_axis) + 1e-9

        y_approx = eye_center - top_of_head
        y_approx /= np.linalg.norm(y_approx) + 1e-9
        y_axis = y_approx - np.dot(y_approx, x_axis) * x_axis
        y_axis /= np.linalg.norm(y_axis) + 1e-9

        z_axis = np.cross(x_axis, y_axis)
        z_axis /= np.linalg.norm(z_axis) + 1e-9

        R_face = np.column_stack((x_axis, y_axis, z_axis))

        shifted = all_points_px - eye_center
        rotated = (R_face.T @ shifted.T).T

        inter_eye = np.linalg.norm(right_corner - left_corner)
        if inter_eye > 1e-7:
            rotated /= inter_eye

        subset = rotated[ALL_LANDMARK_IDX]
        flat   = subset.flatten()

        yaw   = np.arctan2( R_face[0, 2], R_face[2, 2])
        pitch = np.arctan2(-R_face[1, 2], np.sqrt(R_face[0,2]**2 + R_face[2,2]**2))
        roll  = np.arctan2( R_face[1, 0], R_face[0, 0])

        features = np.concatenate([flat, [yaw, pitch, roll]])  # (513,)
        return features.astype(np.float64), R_face

    def _fit_iris_center(self, all_points: np.ndarray, ring_idx: list) -> np.ndarray:
        """Algebraic circle fit (Coope 1993) on 4 iris ring boundary points.

        When the ring is partially occluded (eyelid covers iris edge during up/down
        gaze), one or more ring points drift off the true boundary and skew the
        algebraic fit.  Guard: if the Coope centre diverges from MediaPipe's own
        deep-learned iris centre (landmark 468/473) by more than the fitted radius,
        blend toward the MediaPipe centre proportionally.  MediaPipe's centre
        estimate is robust to partial occlusion; the ring fit is more precise when
        the iris is fully visible.
        """
        mp_center = all_points[ring_idx[0], :2].astype(np.float64)   # lm 468/473
        pts = all_points[ring_idx[1:], :2].astype(np.float64)         # 4×2 ring pts
        A = np.column_stack([2.0 * pts, np.ones(4)])
        b = (pts ** 2).sum(axis=1)
        try:
            res, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
            if rank < 3:
                raise ValueError("degenerate")
            cx, cy = res[0], res[1]
            # Fitted iris radius — mean distance from Coope centre to ring pts.
            R_fit = float(np.mean(np.linalg.norm(pts - np.array([cx, cy]), axis=1)))
            # Occlusion guard: if Coope result is more than R_fit away from the
            # MediaPipe centre, ring points are likely occluded on one side.
            # Blend toward MP centre; the further the divergence, the more weight
            # given to the occlusion-robust deep-learned estimate.
            dist = math.hypot(cx - mp_center[0], cy - mp_center[1])
            # Raised threshold to 1.5 * R_fit to reduce false-positive blending.
            # The stricter 1.0 * R_fit was triggering too early on valid partial-occlusion
            # situations, pulling the Coope centre toward the (less precise) MediaPipe centre.
            if dist > 1.5 * R_fit:
                t = min(1.0, dist / (2.0 * R_fit + 1e-9))
                cx = (1.0 - t) * cx + t * float(mp_center[0])
                cy = (1.0 - t) * cy + t * float(mp_center[1])
            return np.array([cx, cy, float(all_points[ring_idx[0], 2])], dtype=np.float32)
        except (ValueError, np.linalg.LinAlgError):
            return all_points[ring_idx[0]]

    @staticmethod
    def _iris_sphere_gaze(
        iris_cx: float, iris_cy: float,
        socket_pts_3d: np.ndarray,
        R_iris_2d: float,
        R_head: np.ndarray,
    ):
        """Compute head-local eye-rotation angles via the eyeball sphere model.

        ── PRINCIPLE ────────────────────────────────────────────────────────
        The eye is a sphere of radius R_eye ≈ 2 × R_iris (anatomical mean:
        11.7 mm / 5.9 mm ≈ 1.98). The iris centre lies on the front of that
        sphere. As the eye rotates, the iris centre traces an arc on the sphere
        surface. Gaze direction = normalize(iris_3D − C_eye).

        ── WHY BETTER THAN LINEAR iris_dx/dy ────────────────────────────────
        Linear: iris_dx = (x_iris − x_socket) / eye_width
        Problem: the same 10° eye rotation produces sin(10°)·R ≈ 0.174·R
        lateral shift at the centre, but only sin(40°)−sin(30°) ≈ 0.143·R
        when the eye is already at 30°. Same angle, different pixel movement.
        This "sphere foreshortening" makes the linear feature nonlinear w.r.t.
        the true gaze angle — Ridge+Poly2 must learn the curve from calibration
        data, wasting regression capacity.

        Sphere model: θ = atan2(dx, sqrt(R_eye²−dx²−dy²))
        This is exact and requires no learning to undo the nonlinearity.

        ── WHY INDIVIDUAL R_eye DIFFERENCES DO NOT MATTER ───────────────────
        gaze_x = dx,  gaze_z = sqrt(R_eye²−dx²−dy²)
        tan(θ_h) = dx / gaze_z
        If the actual R_eye = k·R_eye_assumed:
            dx → k·dx,  gaze_z → k·sqrt(...)  →  k cancels in tan(θ_h).
        Population variation ±5 % has ZERO effect on the recovered angle.
        (Residual error from the C_eye depth offset ≈ R_eye·0.65 is a constant
        that calibration absorbs together with the kappa angle.)

        ── NOISE STRATEGY: why iris z is never read ─────────────────────────
        MediaPipe estimates depth (z) from monocular cues — essentially the
        apparent size of facial structures in the image.
        • Iris ring diameter ≈ 12 mm  →  tiny in image  →  high z noise
        • Eye-socket span   ≈ 30 mm  →  large in image  →  good z SNR
        Therefore: iris (x, y) only (Coope-fit accurate), eye-socket (x,y,z)
        for the eyeball centre. Iris z is DERIVED from the sphere equation:
            iris_3D_z = C_eye_z − sqrt(R_eye² − dx² − dy²)
        (minus: iris is closer to camera than C_eye, i.e. smaller z in
        MediaPipe's convention where z decreases toward the camera.)

        ── KAPPA ANGLE ──────────────────────────────────────────────────────
        The optical axis (sphere centre → iris) differs from the visual axis
        (foveal direction) by ≈3–7° horizontally, ≈1–3° vertically, varying
        by individual. This is NOT modelled here — it is a constant per person
        that the calibration regression absorbs as part of the bias term.

        ── COORDINATE CONVENTION ────────────────────────────────────────────
        This codebase uses z INCREASES toward camera (face-outward = +z).
        Proof: SVD gives x_axis ≈ [1,0,0] (right), y_axis ≈ [0,1,0] (down),
        z_axis = cross(x,y) = [0,0,+1]. head_yaw = atan2(R_head[0,2], R_head[2,2])
        gives 0° for a frontal face only if R_head[2,2] > 0, i.e. z_axis[2] > 0 ✓.
        L2CS convention confirms: gaze_cam=[0,0,1] = "looking forward at camera" = +z.
        Iris is on the FRONT of the eyeball (closest to camera) → iris.z > C_eye.z
        → dz = iris.z − C_eye.z > 0 → use +sqrt.

        Returns
        -------
        (yaw_deg, pitch_deg) in head-local frame, or None if discriminant < 0
        (extreme eccentricity / occlusion — caller uses arcsin fallback).
        """
        # ── Step 1: Eyeball radius in image-normalised units ─────────────────
        # R_iris_2d is measured in [0,1] image space via the Coope circle fit.
        # Anatomical ratio R_eye/R_iris = 11.7/5.9 ≈ 1.98.
        # R_eye appears symmetrically in atan2(dx, sqrt(R_eye²−r²)), so it
        # cancels; the absolute value only sets the scale of C_eye depth offset.
        R_eye = R_iris_2d * 1.98

        # ── Step 2: Eyeball centre (C_eye) ───────────────────────────────────
        # Mean of canthal corner socket landmarks — bony-orbit anchored, stable
        # under vertical gaze rotation.  Eyelid-midpoint landmarks were previously
        # included here but they follow the iris edge up/down, biasing dy toward
        # zero and systematically underestimating vertical gaze angle.
        socket_3d = socket_pts_3d.mean(axis=0)          # shape (3,)

        # The optical rotation centre is ~0.65·R_eye BEHIND the corneal plane.
        # R_head[:,2] = face outward normal (toward camera = +z in MediaPipe).
        # Subtracting it moves C_eye away from the camera, into the skull.
        # Units: R_head[:,2] is a unit vector in 3-D MediaPipe space;
        # R_eye is in [0,1] 2-D image units. These mix coordinate systems, but
        # MediaPipe's z scale ≈ x,y scale for typical face sizes, so the error
        # is small (< 10 %) and calibration absorbs the remainder.
        face_outward = R_head[:, 2]
        C_eye = socket_3d - face_outward * (R_eye * 0.65)

        # ── Step 3: Lateral displacement of iris from eyeball centre ─────────
        # Use 2-D (x, y) only — z not needed and not used.
        dx = iris_cx - C_eye[0]
        dy = iris_cy - C_eye[1]
        r_lat_sq = dx * dx + dy * dy

        # Sphere validity: if r_lat² ≥ R_eye² the iris is "outside" the sphere
        # in the 2-D projection, which means extreme eccentricity or noise.
        # Use 0.98 guard to avoid sqrt of near-zero.
        if r_lat_sq >= R_eye * R_eye * 0.98:
            return None   # fallback to arcsin in caller

        # ── Step 4: Derive iris z from sphere equation ────────────────────────
        # iris_3D lies on the FRONT of the sphere (closest to camera = highest z).
        # C_eye is behind the iris → C_eye.z < iris.z
        # dz = iris.z − C_eye.z = +sqrt(R_eye²−r_lat²)  [positive]
        # Verification: straight-ahead gaze → dx=0, dy=0 → dz=+R_eye
        #   gaze_cam = [0, 0, +1]  →  gaze_local = [0, 0, +1]
        #   yaw = atan2(0, +1) = 0°  ✓
        dz = +math.sqrt(R_eye * R_eye - r_lat_sq)

        # ── Step 5: Gaze vector in camera frame → head-local frame ───────────
        gaze_cam = np.array([dx, dy, dz], dtype=np.float64)
        gaze_cam /= np.linalg.norm(gaze_cam)

        # R_head.T removes head rotation so the remaining angle is pure eye rotation.
        gaze_local = R_head.T @ gaze_cam

        yaw_deg   = math.degrees(math.atan2(gaze_local[0], gaze_local[2]))
        pitch_deg = math.degrees(math.atan2(
            gaze_local[1],
            math.sqrt(gaze_local[0] ** 2 + gaze_local[2] ** 2),
        ))
        debug_info = {
            'model': 'S',
            'C_eye': C_eye.copy(),
            'R_eye': R_eye,
            'R_iris': R_iris_2d,
            'iris_cx': iris_cx,
            'iris_cy': iris_cy,
            'socket_3d': socket_pts_3d.copy(),
            'dx': dx, 'dy': dy, 'dz': dz,
            'gaze_cam':   gaze_cam.copy(),
            'gaze_local': gaze_local.copy(),  # head-rotation-removed; use for display
            'yaw': yaw_deg,
            'pitch': pitch_deg,
        }
        return yaw_deg, pitch_deg, debug_info

    def _tight_crop(self, lm, rgb):
        pts = np.array([[lm[i].x*self.img_w, lm[i].y*self.img_h]
                        for i in FACE_OVAL_IDS], np.float32)
        x0,y0 = pts[:,0].min(), pts[:,1].min()
        x1,y1 = pts[:,0].max(), pts[:,1].max()
        pw = (x1-x0)*0.20; ph = (y1-y0)*0.20   # 20% matches L2CS training distribution
        x0,y0 = max(0,x0-pw), max(0,y0-ph)
        x1,y1 = min(self.img_w,x1+pw), min(self.img_h,y1+ph)
        sx0,sy0,sx1,sy1 = self.bbox_stab.update([x0,y0,x1,y1])
        sx0,sy0 = max(0,sx0), max(0,sy0)
        sx1,sy1 = min(self.img_w,sx1), min(self.img_h,sy1)
        return rgb[sy0:sy1, sx0:sx1]

    def process(self, frame):
        import torch   # cached after __init__; this lookup is ~50 ns
        # Downscale before MediaPipe — 35–50% CPU reduction; landmarks stay in [0,1] space
        small = cv2.resize(frame, (self.mp_w, self.mp_h), interpolation=cv2.INTER_LINEAR)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res   = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None, False, None

        lm = res.multi_face_landmarks[0].landmark
        all_points = np.array([[l.x, l.y, l.z] for l in lm], np.float32)

        ear = self._ear(lm)
        self._ear_history.append(ear)
        # Fix 4: raise minimum EAR history from 15 to 30
        thr = (float(np.mean(self._ear_history)) * self.blink_ratio
               if len(self._ear_history) >= 30 else 0.18)
        is_blinking = ear < thr

        # Head pose — SVD plane fit every frame. The SVD on 14×3 takes ~0.05 ms;
        # caching caused visible jumps at cache-update boundaries (reverted from ver4 draft).
        plane_pts = all_points[FACE_PLANE_IDX].astype(np.float64)
        centroid  = plane_pts.mean(axis=0)
        _, _, Vt  = np.linalg.svd(plane_pts - centroid, full_matrices=False)
        # Vt rows: decreasing variance; axis-to-direction assignment done below via EMA
        x_axis = Vt[0]; y_axis = Vt[1]; z_axis = Vt[2]

        # ── Axis assignment: handles both sign flips and axis swaps ─────────
        # At ~20° left yaw, far-side landmark z-noise makes SVD eigenvalues
        # for Vt[1] (up-down) and Vt[2] (face normal) nearly equal, causing
        # random swaps between frames.  A simple sign-flip check (dot < 0)
        # cannot detect a 90° axis swap because the dot product is ~0, not
        # negative — so the wrong axis passes through as y_axis.  The previous
        # z-correction (z_axis = -z, y_axis = -y) also actively defeated the
        # y-axis anchoring it just applied.
        #
        # Fix: for each EMA column, pick the SVD axis with maximum |dot product|
        # (handles swaps) and correct its sign.  For the first frame, fall back
        # to image-space anchoring and derive z = cross(x, y).
        if self._R_head_ema is not None:
            svd_axes = [Vt[0].copy(), Vt[1].copy(), Vt[2].copy()]
            used = [False, False, False]
            result = [None, None, None]
            for col_i in range(3):
                ref = self._R_head_ema[:, col_i]
                best_j = max(
                    (j for j in range(3) if not used[j]),
                    key=lambda j: abs(float(np.dot(svd_axes[j], ref)))
                )
                used[best_j] = True
                ax = svd_axes[best_j]
                result[col_i] = ax if float(np.dot(ax, ref)) > 0.0 else -ax
            x_axis, y_axis, z_axis = result
        else:
            # First frame: image-space anchoring; derive z deterministically
            if x_axis[0] < 0: x_axis = -x_axis
            if y_axis[1] < 0: y_axis = -y_axis
            z_axis = np.cross(x_axis, y_axis)
            z_axis /= np.linalg.norm(z_axis) + 1e-9
            if z_axis[2] < 0:
                z_axis = -z_axis
                y_axis = -y_axis

        R_head_raw = np.column_stack([x_axis, y_axis, z_axis]).astype(np.float64)

        # ── R_head EMA + SO(3) projection ───────────────────────────────
        # Blend current frame with the EMA estimate, then project the blended
        # matrix back onto SO(3) via polar decomposition. This:
        #   (a) absorbs residual per-frame SVD noise (MediaPipe z unreliable
        #       for occluded far-side landmarks at non-frontal angles), and
        #   (b) ensures R_head stays a valid rotation matrix after blending.
        # det-correction: if SVD gives a reflection (det=-1), negate last
        # singular value to get the nearest proper rotation.
        _R_EMA = 0.4
        if self._R_head_ema is None:
            self._R_head_ema = R_head_raw.copy()
        else:
            blended = _R_EMA * R_head_raw + (1.0 - _R_EMA) * self._R_head_ema
            U, _, Vt2 = np.linalg.svd(blended)
            det = np.linalg.det(U @ Vt2)
            self._R_head_ema = U @ np.diag([1.0, 1.0, float(det)]) @ Vt2
        R_head = self._R_head_ema

        head_yaw_deg   = float(np.degrees(np.arctan2( R_head[0,2], R_head[2,2])))
        head_pitch_deg = float(np.degrees(np.arctan2(-R_head[1,2],
                                          np.sqrt(R_head[0,2]**2 + R_head[2,2]**2))))
        head_roll_deg  = float(np.degrees(np.arctan2( R_head[1,0], R_head[0,0])))

        # L2CS — run every l2cs_every frames; use cached values on skipped frames
        self._l2cs_frame += 1
        l2cs_yaw_local   = self._l2cs_yaw_cache
        l2cs_pitch_local = self._l2cs_pitch_cache
        if self._l2cs_frame % self.l2cs_every == 0:
            crop = self._tight_crop(lm, rgb)
            if crop.size > 0:
                if self.idx_tensor is None:
                    self.idx_tensor = torch.arange(90, dtype=torch.float32, device=self.device)
                with torch.inference_mode():
                    crop_224 = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)
                    t = self.transform(crop_224).unsqueeze(0).to(self.device)
                    if self.fp16: t = t.half()
                    gp, gy = self.l2cs(t)
                    p_s = torch.softmax(gp, dim=1)
                    y_s = torch.softmax(gy, dim=1)
                    l2cs_pitch_local = (torch.sum(p_s * self.idx_tensor) * 4 - 180).item()
                    l2cs_yaw_local   = (torch.sum(y_s * self.idx_tensor) * 4 - 180).item()
                    # EMA smoothing on L2CS output — absorbs single-frame spikes
                    # from non-frontal face crops (α=0.4: ~3-frame effective window)
                    α = 0.4
                    self._l2cs_yaw_cache   = α * l2cs_yaw_local   + (1-α) * self._l2cs_yaw_cache
                    self._l2cs_pitch_cache = α * l2cs_pitch_local + (1-α) * self._l2cs_pitch_cache
                    l2cs_yaw_local   = self._l2cs_yaw_cache
                    l2cs_pitch_local = self._l2cs_pitch_cache

        # World-compensated gaze
        # L2CS/Gaze360 uses elevation convention: positive pitch = looking UP.
        # Image/camera space uses y-down: positive y = downward.
        # Negate the y component so world_pitch_deg < 0 when looking UP — consistent
        # with head_pitch_deg (which uses the same y-down sign via -R_head[1,2]).
        yaw_r   = np.radians(l2cs_yaw_local)
        pitch_r = np.radians(l2cs_pitch_local)
        gaze_cam = np.array([
             np.cos(pitch_r) * np.sin(yaw_r),
            -np.sin(pitch_r),                   # negate: L2CS positive=up → y-down space
             np.cos(pitch_r) * np.cos(yaw_r),
        ], dtype=np.float64)
        gaze_face_local = R_head.T @ gaze_cam
        world_yaw_deg   = float(np.degrees(np.arctan2(gaze_face_local[0], gaze_face_local[2])))
        world_pitch_deg = float(np.degrees(np.arctan2(gaze_face_local[1],
                                           np.sqrt(gaze_face_local[0]**2 + gaze_face_local[2]**2))))
        # EMA smoothing on world gaze for display stability.
        # R_head can jump at borderline SVD angles; smoothing prevents the debug
        # arrows from flickering without affecting calibration features.
        _WEMA = 0.5
        if not self._world_ema_init:
            self._world_yaw_ema   = world_yaw_deg
            self._world_pitch_ema = world_pitch_deg
            self._world_ema_init  = True
        else:
            self._world_yaw_ema   = _WEMA * world_yaw_deg   + (1 - _WEMA) * self._world_yaw_ema
            self._world_pitch_ema = _WEMA * world_pitch_deg + (1 - _WEMA) * self._world_pitch_ema
        world_yaw_deg   = self._world_yaw_ema
        world_pitch_deg = self._world_pitch_ema

        # Iris ring features — 5 landmarks per eye in head-local normalized coordinates
        # Gives ellipse shape (center + orientation + axis ratio) = pure geometric gaze signal
        l_eye_center = (all_points[33]  + all_points[133]) / 2.0
        r_eye_center = (all_points[362] + all_points[263]) / 2.0
        l_eye_width  = np.linalg.norm(all_points[33]  - all_points[133]) + 1e-9
        r_eye_width  = np.linalg.norm(all_points[362] - all_points[263]) + 1e-9

        iris_l_ring = []
        for idx in L_IRIS_RING:
            v = R_head.T @ (all_points[idx] - l_eye_center)
            iris_l_ring.extend([v[0] / l_eye_width, v[1] / l_eye_width])

        iris_r_ring = []
        for idx in R_IRIS_RING:
            v = R_head.T @ (all_points[idx] - r_eye_center)
            iris_r_ring.extend([v[0] / r_eye_width, v[1] / r_eye_width])

        eye_center_global = (all_points[33] + all_points[263]) / 2.0
        head_x    = float(eye_center_global[0])
        head_y    = float(eye_center_global[1])
        head_size = float(np.linalg.norm(all_points[263] - all_points[33]))

        sdbg_l = sdbg_r = None   # populated only in slim_features path

        if self.slim_features:
            # ── Iris centre (Coope algebraic circle fit on 4 ring points) ────
            # More accurate than raw landmark 468/473 (~0.5–1 px gain in [0,1] space).
            iris_l_center = self._fit_iris_center(all_points, L_IRIS_RING)
            iris_r_center = self._fit_iris_center(all_points, R_IRIS_RING)

            # ── Iris radius in 2-D image-normalised space ─────────────────────
            # Mean distance from the Coope-fit centre to the 4 ring boundary points.
            # This radius is in the same [0,1] units as iris_cx/cy, so it is the
            # correct input to _iris_sphere_gaze which needs R_iris in those units.
            # WHY NOT eye_width/4: eye_width measures corner-to-corner distance
            # (≈4·R_iris anatomically) but varies with expression; ring-fit radius
            # is expression-stable and directly measured from the iris boundary.
            ring_l_pts = all_points[L_IRIS_RING[1:], :2]   # 4×2, skip centre idx
            ring_r_pts = all_points[R_IRIS_RING[1:], :2]
            R_iris_l = float(np.mean(np.linalg.norm(
                ring_l_pts - iris_l_center[:2], axis=1))) + 1e-9
            R_iris_r = float(np.mean(np.linalg.norm(
                ring_r_pts - iris_r_center[:2], axis=1))) + 1e-9

            # ── Eye-socket 3-D centroids for eyeball centre estimation ────────
            socket_l_3d = all_points[L_SOCKET_IDX]   # 2×3
            socket_r_3d = all_points[R_SOCKET_IDX]

            # ── Project socket landmarks onto the face plane ──────────────────
            # MediaPipe's per-landmark z is unreliable at non-frontal angles
            # (monocular depth estimation degrades). x,y are accurate.
            # Replace each socket landmark's z with its face-plane z, derived from
            # the plane equation (p - centroid)·z_axis = 0 → z = centroid[2]
            # - (z_axis[0]*(x-cx) + z_axis[1]*(y-cy)) / z_axis[2].
            # z_axis[2] > 0 is guaranteed by the SVD guard above.
            # Clamp to 0.1 (face angle ≤ ~84°) — beyond that the face-plane
            # projection amplifies noise faster than it helps.
            _denom = max(float(z_axis[2]), 0.1)
            def _proj_z(pts):
                out = pts.copy()
                out[:, 2] = centroid[2] - (
                    z_axis[0] * (out[:, 0] - centroid[0]) +
                    z_axis[1] * (out[:, 1] - centroid[1])
                ) / _denom
                return out
            socket_l_3d_proj = _proj_z(socket_l_3d)
            socket_r_3d_proj = _proj_z(socket_r_3d)

            # ── Sphere model — attempt full 3-D gaze angle recovery ───────────
            sphere_l = self._iris_sphere_gaze(
                iris_l_center[0], iris_l_center[1],
                socket_l_3d_proj, R_iris_l, R_head)
            sphere_r = self._iris_sphere_gaze(
                iris_r_center[0], iris_r_center[1],
                socket_r_3d_proj, R_iris_r, R_head)

            # ── Fallback: arcsin-corrected 2-D displacement ───────────────────
            # Used when discriminant < 0 (iris outside sphere projection = extreme
            # eccentricity or MediaPipe noise during partial occlusion / blink edge).
            #
            # WHY arcsin AND NOT linear:
            #   iris_dx = dx / eye_width ≈ sin(θ) / (R_eye/R_iris·2) ≈ sin(θ) / 3.96
            #   So sin(θ) ≈ iris_dx · 3.96, and θ = arcsin(...) corrects for the
            #   same cos(θ) foreshortening as the sphere model, in 2-D only.
            #   Result is in image space (not head-local); calibration compensates.
            #   This path activates only for extreme/occluded gaze — rarely.
            iris_l_dx = (iris_l_center[0] - l_eye_center[0]) / (l_eye_width + 1e-9)
            iris_l_dy = (iris_l_center[1] - l_eye_center[1]) / (l_eye_width + 1e-9)
            iris_r_dx = (iris_r_center[0] - r_eye_center[0]) / (r_eye_width + 1e-9)
            iris_r_dy = (iris_r_center[1] - r_eye_center[1]) / (r_eye_width + 1e-9)
            # Scale ≈ 3.96: eye_width ≈ 2×R_iris, R_eye ≈ 1.98×R_iris → eye_width/R_eye ≈ 2/1.98
            # iris_dx = sin(θ)/3.96 → θ = arcsin(iris_dx × 3.96)
            _S = 3.96

            # ── Sphere EMA — noise suppression for sphere-model outputs ──────
            # Single-frame MediaPipe landmarks carry ~0.5–2 px jitter.
            # EMA with α=0.45 (≈2-frame window) kills spikes without adding
            # perceptible lag. Applied only when sphere succeeds; fallback
            # values are used directly (they're already an approximation).
            _SPHERE_EMA = 0.45
            if sphere_l is not None:
                s_yaw_l, s_pitch_l, sdbg_l = sphere_l
                raw_l = np.array([s_yaw_l, s_pitch_l], dtype=np.float64)
                if not self._sphere_l_init:
                    self._sphere_l_cache[:] = raw_l
                    self._sphere_l_init = True
                self._sphere_l_cache = _SPHERE_EMA * raw_l + (1 - _SPHERE_EMA) * self._sphere_l_cache
                l_yaw, l_pitch = float(self._sphere_l_cache[0]), float(self._sphere_l_cache[1])
                sdbg_l['yaw'] = l_yaw    # store EMA-smoothed value in debug dict
                sdbg_l['pitch'] = l_pitch
            else:
                l_yaw  = math.degrees(math.asin(max(-0.97, min(0.97, iris_l_dx * _S))))
                l_pitch = math.degrees(math.asin(max(-0.97, min(0.97, iris_l_dy * _S))))
                sdbg_l = {'model': 'A', 'iris_cx': iris_l_center[0], 'iris_cy': iris_l_center[1],
                          'R_iris': R_iris_l, 'socket_3d': socket_l_3d.copy(),
                          'yaw': l_yaw, 'pitch': l_pitch}

            if sphere_r is not None:
                s_yaw_r, s_pitch_r, sdbg_r = sphere_r
                raw_r = np.array([s_yaw_r, s_pitch_r], dtype=np.float64)
                if not self._sphere_r_init:
                    self._sphere_r_cache[:] = raw_r
                    self._sphere_r_init = True
                self._sphere_r_cache = _SPHERE_EMA * raw_r + (1 - _SPHERE_EMA) * self._sphere_r_cache
                r_yaw, r_pitch = float(self._sphere_r_cache[0]), float(self._sphere_r_cache[1])
                sdbg_r['yaw'] = r_yaw
                sdbg_r['pitch'] = r_pitch
            else:
                r_yaw  = math.degrees(math.asin(max(-0.97, min(0.97, iris_r_dx * _S))))
                r_pitch = math.degrees(math.asin(max(-0.97, min(0.97, iris_r_dy * _S))))
                sdbg_r = {'model': 'A', 'iris_cx': iris_r_center[0], 'iris_cy': iris_r_center[1],
                          'R_iris': R_iris_r, 'socket_3d': socket_r_3d.copy(),
                          'yaw': r_yaw, 'pitch': r_pitch}

            # Vergence = horizontal binocular disparity in sphere-angle space.
            # Positive vergence → eyes converging (near target).
            vergence = l_yaw + r_yaw

            features = np.array([
                l2cs_yaw_local, l2cs_pitch_local,   # [0,1]  L2CS neural-net gaze
                l_yaw,          l_pitch,             # [2,3]  left-eye sphere angles
                r_yaw,          r_pitch,             # [4,5]  right-eye sphere angles
                head_yaw_deg,   head_pitch_deg,      # [6,7]  head orientation
                head_size,                           # [8]    viewing-distance proxy
                vergence,                            # [9]    binocular disparity
                head_roll_deg,                       # [10]   head roll (tilt compensation)
                head_x,                              # [11]   face x position (parallax correction)
            ], dtype=np.float64)
        else:
            # full 522-dim path — _face_normalized_features only computed here
            all_points_px = all_points.copy()
            all_points_px[:, 0] *= self.img_w
            all_points_px[:, 1] *= self.img_h
            face_norm_feats, _ = self._face_normalized_features(lm, all_points_px)
            features = np.concatenate([
                face_norm_feats,
                [head_x, head_y, head_size],
                [l2cs_yaw_local, l2cs_pitch_local],
                iris_l_ring[:2], iris_r_ring[:2],  # center point (landmark 468/473)
            ]).astype(np.float64)

        dbg = GazeDebugInfo(
            head_yaw=head_yaw_deg, head_pitch=head_pitch_deg, head_roll=head_roll_deg,
            l2cs_yaw=l2cs_yaw_local, l2cs_pitch=l2cs_pitch_local,
            world_yaw=world_yaw_deg, world_pitch=world_pitch_deg,
            ear=ear, is_blinking=is_blinking,
            landmarks=lm,
            R_head=R_head,
            sphere_l=sdbg_l,
            sphere_r=sdbg_r,
        )
        return features, is_blinking, dbg


# ──────────────────────────────────────────────────────────────────────
# GazeCalibrator (Ridge+Poly2 default; optional multi-model eval)
# ──────────────────────────────────────────────────────────────────────
class GazeCalibrator:
    def __init__(self, outlier_mad_k=2.5, eval_models: bool = False):
        self._outlier_k       = outlier_mad_k
        self.eval_models      = eval_models
        self.model            = None
        self._out_corrector   = None
        self.best_model_name  = ""
        self.is_calibrated    = False
        self._n_features      = None
        self.calib_features   = None
        self.calib_targets    = None

    def _reject_outliers(self, X, y, phases=None):
        n_feat = X.shape[1]
        if n_feat >= 522:
            l2cs_slice = slice(516, 518)
        else:
            l2cs_slice = slice(0, 2)

        X_out, y_out, dropped = [], [], 0
        k = self._outlier_k

        # Multi-pose calibration: the same target has very different l2cs values
        # across phases (head turned left → l2cs_yaw shifts ~20°). Grouping all
        # phases together treats valid phase-data as outliers (~23% false rejection).
        # When phase labels are available, reject within (target, phase) pairs only.
        unique_targets = np.unique(y, axis=0)
        for tgt in unique_targets:
            mask_tgt = np.all(y == tgt, axis=1)
            if phases is not None:
                phase_groups = np.unique(phases[mask_tgt])
            else:
                phase_groups = [None]

            for ph in phase_groups:
                if ph is not None:
                    mask = mask_tgt & (phases == ph)
                else:
                    mask = mask_tgt
                Xi, yi = X[mask], y[mask]
                if len(Xi) <= 4:
                    X_out.append(Xi); y_out.append(yi)
                    continue
                sub  = Xi[:, l2cs_slice].astype(np.float64)
                med  = np.median(sub, axis=0)
                dist = np.linalg.norm(sub - med, axis=1)
                mad  = np.median(np.abs(dist - np.median(dist))) + 1e-9
                good = dist <= (np.median(dist) + k * mad * 1.4826)
                dropped += int(np.sum(~good))
                X_out.append(Xi[good]); y_out.append(yi[good])

        return np.vstack(X_out), np.vstack(y_out), dropped

    def _evaluate_models(self, X_train, y_train, X_test, y_test):
        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler, PolynomialFeatures
        from sklearn.neural_network import MLPRegressor

        candidates = {
            "Ridge (α=1)":     make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "Ridge+Poly2(1)":  make_pipeline(StandardScaler(),
                                             PolynomialFeatures(degree=2, include_bias=False),
                                             Ridge(alpha=1.0)),
            "Ridge+Poly2(10)": make_pipeline(StandardScaler(),
                                             PolynomialFeatures(degree=2, include_bias=False),
                                             Ridge(alpha=10.0)),
            "MLP":             make_pipeline(
                                   StandardScaler(),
                                   MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=2000,
                                                early_stopping=True, random_state=42)),
        }
        results = []
        print(f"\n=== Model Evaluation (train={len(X_train)} test={len(X_test)}) ===")
        for name, pipeline in candidates.items():
            t0 = time.time()
            pipeline.fit(X_train, y_train)
            err = float(np.mean(np.linalg.norm(pipeline.predict(X_test) - y_test, axis=1)))
            print(f"  {name:<18} : {err:5.1f} px  ({time.time()-t0:.2f}s)")
            results.append((name, err, pipeline))
        results.sort(key=lambda x: x[1])
        return results

    def fit(self, features, targets_px, phases=None):
        from sklearn.preprocessing import StandardScaler, PolynomialFeatures
        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import LinearRegression, Ridge

        X = np.array(features,   dtype=np.float64)
        y = np.array(targets_px, dtype=np.float64)
        phases_arr = np.array(phases, dtype=np.int32) if phases is not None else None
        n_feat = X.shape[1]
        self._n_features = n_feat

        X_clean, y_clean, n_dropped = self._reject_outliers(X, y, phases_arr)
        print(f"\n[Data Prep] Outlier rejection: {n_dropped} removed "
              f"({len(X_clean)}/{len(X)} kept)")
        if len(X_clean) < 50:
            print("  WARNING: Few clean samples — using all data.")
            X_clean, y_clean = X, y

        if self.eval_models:
            from sklearn.model_selection import train_test_split
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_clean, y_clean, test_size=0.2, random_state=42)
            results = self._evaluate_models(X_tr, y_tr, X_te, y_te)
            best_name, _, best_pipeline = results[0]
            print(f"\n  Winner: {best_name} — re-training on all clean data…")
            best_pipeline.fit(X_clean, y_clean)
            self.model           = best_pipeline
            self.best_model_name = best_name
        else:
            pipeline = make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False),
                Ridge(alpha=1.0),
            )
            pipeline.fit(X_clean, y_clean)
            self.model           = pipeline
            self.best_model_name = "Ridge+Poly2(α=1)"
            print(f"\n[Calibration] Ridge+Poly2(α=1) fitted  dim={n_feat}  n={len(X_clean)}")

        pred_all = self.model.predict(X_clean)
        rmse = np.sqrt(np.mean((pred_all - y_clean) ** 2, axis=0))
        print(f"  Train RMSE  x={rmse[0]:.1f}px  y={rmse[1]:.1f}px  "
              f"diag={np.hypot(rmse[0], rmse[1]):.1f}px")

        # Corrector anchored on per-target mean predictions.
        # Fitting on all frames lets mid-range samples dominate and corners stay shrunk.
        # Using only the 9 calibration-point means forces the affine map to hit corners.
        unique_targets = np.unique(y_clean, axis=0)
        anchor_preds, anchor_targets = [], []
        for t in unique_targets:
            mask = np.all(y_clean == t, axis=1)
            anchor_preds.append(self.model.predict(X_clean[mask]).mean(axis=0))
            anchor_targets.append(t)
        self._out_corrector = LinearRegression().fit(
            np.array(anchor_preds), np.array(anchor_targets))
        corrected = self._out_corrector.predict(pred_all)
        rmse_c = np.sqrt(np.mean((corrected - y_clean) ** 2, axis=0))
        print(f"  Post-correction RMSE  x={rmse_c[0]:.1f}px  y={rmse_c[1]:.1f}px  "
              f"diag={np.hypot(rmse_c[0], rmse_c[1]):.1f}px")

        self.calib_features  = X_clean
        self.calib_targets   = y_clean
        self.is_calibrated   = True

    def predict(self, feature):
        if not self.is_calibrated:
            return None
        f = np.array(feature, dtype=np.float64)
        raw = self.model.predict(f.reshape(1, -1))
        if self._out_corrector is not None:
            return self._out_corrector.predict(raw)[0]
        return raw[0]

    def per_point_accuracy(self):
        if not self.is_calibrated:
            return []
        results = []
        unique = np.unique(self.calib_targets, axis=0)
        for tgt in unique:
            mask = np.all(self.calib_targets == tgt, axis=1)
            feats = self.calib_features[mask]
            # Batch model.predict() — correct because we average *predictions* (not features).
            # mean(predict(xi)) is what we want; predict(mean(xi)) would be wrong for Poly2.
            # The corrector is affine (LinearRegression): mean(A*xi+b) = A*mean(xi)+b,
            # so applying it to mean(raw) gives the same result as per-sample and is faster.
            raw_batch = self.model.predict(feats)           # (N, 2)
            raw_mean  = raw_batch.mean(axis=0).reshape(1, -1)
            if self._out_corrector is not None:
                pred = self._out_corrector.predict(raw_mean)[0]
            else:
                pred = raw_mean[0]
            err = float(np.linalg.norm(pred - tgt))
            results.append((tgt[0], tgt[1], pred[0], pred[1], err))
        return results

    def save(self, path: str, reliability: 'ReliabilityEstimator | None' = None) -> None:
        """Persist the fitted model (and optional reliability normalization) to disk."""
        import joblib
        joblib.dump({
            "model":           self.model,
            "out_corrector":   self._out_corrector,
            "best_model_name": self.best_model_name,
            "n_features":      self._n_features,
            "reliability":     reliability.norm_params() if reliability is not None else None,
        }, path)
        print(f"[Calibration] Saved → {path}")

    @classmethod
    def load(cls, path: str) -> "GazeCalibrator":
        """Load a previously saved calibrator (and any reliability normalization)."""
        import joblib
        data = joblib.load(path)
        obj = cls()
        obj.model              = data["model"]
        obj._out_corrector                      = data.get("out_corrector", None)
        obj.best_model_name    = data["best_model_name"]
        obj._n_features        = data["n_features"]
        obj._reliability_params = data.get("reliability", None)
        obj.is_calibrated      = True
        print(f"[Calibration] Loaded ← {path}  "
              f"(model: {obj.best_model_name}, dim: {obj._n_features})")
        return obj


class GazeDebugInfo:
    __slots__ = ['head_yaw','head_pitch','head_roll',
                 'l2cs_yaw','l2cs_pitch',
                 'world_yaw','world_pitch',
                 'ear','is_blinking','landmarks','R_head',
                 'sphere_l','sphere_r']
    def __init__(self, **kw):
        for k, v in kw.items(): setattr(self, k, v)


# ──────────────────────────────────────────────────────────────────────
# Calibration Grid
# ──────────────────────────────────────────────────────────────────────
def build_calibration_grid(W, H, rows=3, cols=3,
                           margin_x=0.05, margin_y=0.05,
                           top_offset_px=0, order="serpentine",
                           edge_focus=False):
    mx     = int(W * margin_x)
    my     = int(H * margin_y) + top_offset_px
    my_bot = int(H * margin_y)
    gw     = W - 2 * mx
    gh     = H - my - my_bot

    def _positions(n, origin, span):
        if edge_focus and n > 2:
            # Chebyshev nodes of the 2nd kind: optimal polynomial interpolation nodes.
            # Concentrates samples at edges, minimising Runge oscillation in Ridge+Poly2.
            # t[k] = (1 - cos(k*pi/(n-1))) / 2  →  [0, dense-near-0, ..., dense-near-1, 1]
            t = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
        else:
            t = np.linspace(0, 1, n)
        return [origin + int(v * span) for v in t]

    xs = _positions(cols, mx, gw)
    ys = _positions(rows, my, gh)

    pts = []
    for r_i, y_val in enumerate(ys):
        row = [(x_val, y_val) for x_val in xs]
        if order == "serpentine" and r_i % 2 == 1:
            row = row[::-1]
        pts.extend(row)
    return pts


# ──────────────────────────────────────────────────────────────────────
# wait_for_pose
# ──────────────────────────────────────────────────────────────────────
def wait_for_pose(estimator, cam, W, H, phase, win_name,
                  stable_dur=2.0):
    yaw_lo, yaw_hi = phase_yaw_range(phase)
    pitch_lo, pitch_hi = phase_pitch_range(phase)
    in_since = None
    phase_col = phase["color"]

    print(f"\n[POSE GATE] Waiting for {phase['name']}  "
          f"yaw ∈ [{yaw_lo:.0f}°, {yaw_hi:.0f}°], pitch ∈ [{pitch_lo:.0f}°, {pitch_hi:.0f}°]")

    while True:
        frame = cam.read()
        if frame is None: continue

        feat, blink, dbg = estimator.process(frame)
        now = time.time()

        canvas = np.zeros((H, W, 3), np.uint8)

        if dbg is not None and not blink:
            yaw = dbg.head_yaw
            pitch = dbg.head_pitch
            in_zone = (
                yaw_lo   <= yaw   <= yaw_hi and
                pitch_lo <= pitch <= pitch_hi
            )

            if in_zone:
                if in_since is None: in_since = now
                elapsed = now - in_since
                if elapsed >= stable_dur:
                    return True
                # カウントダウン円
                t = elapsed / stable_dur
                ease = t*t*(3-2*t)
                ang  = int(360 * ease)
                cv2.ellipse(canvas, (W//2, H//2 - 60), (60, 60),
                            0, -90, -90+ang, phase_col, 6)
                cv2.putText(canvas, f"{stable_dur - elapsed:.1f}s",
                            (W//2 - 28, H//2 - 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, phase_col, 2)
            else:
                in_since = None

            # ヨー＆ピッチバー
            draw_pose_bars(canvas, yaw, pitch, phase)

            # 矢印HUD（中央下）
            draw_head_pose_hud(canvas, yaw, pitch,
                               cx=W//2, cy=H//2 + 80, radius=70,
                               phase=phase, in_gate=in_zone)
        else:
            in_since = None
            cv2.putText(canvas, "Face not detected",
                        (W//2 - 180, H//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (50,50,255), 3)

        # 指示テキスト
        phase_label = f"Phase: {phase['label_ja']}  ({phase['name']})"
        put_text_ja(canvas, phase_label,
                    (W//2 - 200, 32),
                    font_size=32, color_bgr=phase_col)
        put_text_ja(canvas, phase["instruction_ja"],
                    (W//2 - 280, 88),
                    font_size=26, color_bgr=(220, 220, 220))
        cv2.putText(canvas, phase["instruction_en"],
                    (W//2 - 240, 148),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (160, 160, 160), 1, cv2.LINE_AA)

        # ゾーン状態
        if dbg is not None:
            in_zone = (yaw_lo <= dbg.head_yaw <= yaw_hi and
                       pitch_lo <= dbg.head_pitch <= pitch_hi)
            status_txt = "[OK] IN ZONE  hold still" if in_zone else "< adjust head pose >"
            status_col = phase_col if in_zone else (180, 180, 180)
            cv2.putText(canvas, status_txt,
                        (W//2 - 160, H//2 - 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, status_col, 2, cv2.LINE_AA)

        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return False


# ──────────────────────────────────────────────────────────────────────
# pulse_and_capture_gated  (ヨー＆ピッチゲート付き)
# ──────────────────────────────────────────────────────────────────────
def pulse_and_capture_gated(estimator, cam, pts, W, H, phase,
                             pulse_secs=0.8, capture_secs=1.5,
                             top_bar_px=56, win_name="Calibration",
                             phase_idx=0, n_phases=5,
                             min_frames_per_point=8,
                             reliability=None):
    yaw_lo, yaw_hi = phase_yaw_range(phase)
    pitch_lo, pitch_hi = phase_pitch_range(phase)
    feats, targs   = [], []
    total          = len(pts)
    TOP_BAR        = top_bar_px
    INSTRUCTION    = f"{phase['label_ja']}: {phase['instruction_ja']}"
    phase_col      = phase["color"]

    for i, (x, y) in enumerate(pts):
        for attempt in range(3):   # 最大3回リトライ
            # ── pulse ────────────────────────────────────────────────────────
            ps = time.time()
            while True:
                dt = time.time() - ps
                if dt > pulse_secs: break
                frame = cam.read()
                if frame is None: continue
                canvas = np.zeros((H, W, 3), np.uint8)
                feat0, _, dbg0 = estimator.process(frame)
                if dbg0:
                    in_g = (yaw_lo <= dbg0.head_yaw <= yaw_hi and
                            pitch_lo <= dbg0.head_pitch <= pitch_hi)
                    draw_head_pose_hud(canvas, dbg0.head_yaw, dbg0.head_pitch,
                                       phase=phase, in_gate=in_g)
                    draw_pose_bars(canvas, dbg0.head_yaw, dbg0.head_pitch, phase)
                r = 12 + int(12 * abs(np.sin(np.pi * dt / 0.5)))
                cv2.circle(canvas, (x, y), r, phase_col, -1)
                _draw_top_bar_multi(canvas, W, TOP_BAR, i, total,
                                    INSTRUCTION, phase, phase_idx, n_phases,
                                    collecting=False)
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == 27:
                    return None

            # ── capture ──────────────────────────────────────────────────────
            cs = time.time()
            point_feats = []
            while True:
                dt = time.time() - cs
                if dt > capture_secs: break
                frame = cam.read()
                if frame is None: continue

                canvas = np.zeros((H, W, 3), np.uint8)
                feat, is_blink, dbg = estimator.process(frame)
                in_gate = False
                if dbg is not None:
                    in_gate = (yaw_lo <= dbg.head_yaw <= yaw_hi and
                               pitch_lo <= dbg.head_pitch <= pitch_hi)
                    draw_head_pose_hud(canvas, dbg.head_yaw, dbg.head_pitch,
                                       phase=phase, in_gate=in_gate)
                    draw_pose_bars(canvas, dbg.head_yaw, dbg.head_pitch, phase)
                cv2.circle(canvas, (x, y), 18, phase_col, -1)
                ease = (dt/capture_secs)**2 * (3 - 2*(dt/capture_secs))
                ang  = int(360 * (1 - ease))
                cv2.ellipse(canvas, (x, y), (36, 36), 0, -90, -90+ang, (255,255,255), 3)

                # ゲート外ならフレームを捨てて警告
                if not in_gate and dbg is not None:
                    cv2.putText(canvas, "HEAD POSE OUT OF RANGE",
                                (W//2 - 220, y - 50 if y > 80 else y + 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (50,50,255), 2)

                if feat is not None and not is_blink and in_gate:
                    point_feats.append(feat)
                    if reliability is not None and dbg is not None:
                        reliability.add_calibration_sample(dbg)

                label_y = y + 50 if y < H - 60 else y - 30
                cv2.putText(canvas, f"{len(point_feats)}f",
                            (x + 44, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)
                _draw_top_bar_multi(canvas, W, TOP_BAR, i, total,
                                    INSTRUCTION, phase, phase_idx, n_phases,
                                    collecting=True)
                cv2.imshow(win_name, canvas)
                if cv2.waitKey(1) & 0xFF == 27:
                    return None

            if len(point_feats) >= min_frames_per_point:
                feats.extend(point_feats)
                targs.extend([[x, y]] * len(point_feats))
                print(f"  [{phase['name']}] Point {i+1:2d}/{total}: "
                      f"({x:4d},{y:4d})  {len(point_feats)} frames  "
                      f"(attempt {attempt+1})")
                break
            else:
                print(f"  [{phase['name']}] Point {i+1}/{total}: only "
                      f"{len(point_feats)} frames (need {min_frames_per_point}), retry...")
                retry_canvas = np.zeros((H, W, 3), np.uint8)
                cv2.putText(retry_canvas, "Too few frames — adjust head pose and retry",
                            (W//2 - 340, H//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (50,50,255), 2)
                cv2.imshow(win_name, retry_canvas)
                cv2.waitKey(1000)

    return feats, targs


def _draw_top_bar_multi(canvas, W, bar_h, current_idx, total,
                         instruction, phase, phase_idx, n_phases,
                         collecting=False):
    cv2.rectangle(canvas, (0, 0), (W, bar_h), (18, 18, 18), -1)

    # ポイント進捗バー
    fill = int((current_idx / total) * (W - 40))
    col  = phase["color"] if collecting else tuple(c//2 for c in phase["color"])
    cv2.rectangle(canvas, (20, bar_h - 18), (20 + fill, bar_h - 6), col, -1)
    cv2.rectangle(canvas, (20, bar_h - 18), (W - 20, bar_h - 6), (70, 70, 70), 1)

    # フェーズドット
    dot_x = W - 160
    for pi in range(n_phases):
        c = CALIB_PHASES[pi]["color"]
        filled = pi <= phase_idx
        cv2.circle(canvas, (dot_x + pi * 22, 18), 7,
                   c if filled else (40,40,40), -1 if filled else 1)

    # テキスト
    put_text_ja(canvas, instruction,
                (20, bar_h - 38),
                font_size=18, color_bgr=(220, 220, 220))
    counter = f"{current_idx + 1} / {total}"
    (tw, _), _ = cv2.getTextSize(counter, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
    cv2.putText(canvas, counter,
                (W - tw - 180, bar_h - 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (160, 220, 255), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────
# run_multi_pose_calibration  ─ 5フェーズオーケストレーター
# ──────────────────────────────────────────────────────────────────────
def run_multi_pose_calibration(estimator, cam, calib, W, H, win_name,
                                rows=3, cols=3, margin=0.05,
                                pulse_secs=0.8, capture_secs=1.5,
                                top_bar_px=56,
                                min_frames_per_point=8,
                                edge_focus=False,
                                reliability=None):
    TOP_BAR = top_bar_px
    pts = build_calibration_grid(W, H,
                                  rows=rows, cols=cols,
                                  margin_x=margin, margin_y=margin,
                                  top_offset_px=TOP_BAR,
                                  edge_focus=edge_focus)
    total_pts = len(pts) * len(CALIB_PHASES)
    grid_mode = "Chebyshev (edge-dense)" if edge_focus else "uniform"
    print(f"\n=== Extended Multi-Pose Calibration ===")
    print(f"  Grid   : {rows}×{cols} = {len(pts)} points per pose  [{grid_mode}]")
    print(f"  Phases : {len(CALIB_PHASES)} ({', '.join(p['name'] for p in CALIB_PHASES)})")
    print(f"  Total  : {total_pts} points")
    print(f"  Feature: {estimator.feat_dim} dims")

    all_feats  = []
    all_targs  = []
    all_phases = []   # phase index per frame — used for per-phase outlier rejection

    for phase_idx, phase in enumerate(CALIB_PHASES):
        print(f"\n--- Phase {phase_idx+1}/{len(CALIB_PHASES)}: {phase['name']} "
              f"({phase['label_ja']}) ---")

        ok = wait_for_pose(estimator, cam, W, H, phase,
                           win_name, stable_dur=2.0)
        if not ok:
            return False

        ready_canvas = np.zeros((H, W, 3), np.uint8)
        put_text_ja(ready_canvas,
                    f"{phase['label_ja']}  キャリブレーション開始！",
                    (W//2 - 300, H//2 - 28),
                    font_size=32, color_bgr=phase["color"])
        cv2.imshow(win_name, ready_canvas)
        cv2.waitKey(600)

        result = pulse_and_capture_gated(
            estimator, cam, pts, W, H, phase,
            pulse_secs=pulse_secs,
            capture_secs=capture_secs,
            top_bar_px=TOP_BAR,
            win_name=win_name,
            phase_idx=phase_idx,
            n_phases=len(CALIB_PHASES),
            min_frames_per_point=min_frames_per_point,
            reliability=reliability,
        )
        if result is None:
            return False

        feats, targs = result
        all_feats.extend(feats)
        all_targs.extend(targs)
        all_phases.extend([phase_idx] * len(feats))
        print(f"  Phase {phase_idx+1} done: {len(feats)} frames collected")

    n_samples = len(all_feats)
    n_feat    = len(all_feats[0]) if all_feats else 0
    print(f"\n=== Training ===")
    print(f"  Total samples : {n_samples}")
    print(f"  Feature dim   : {n_feat}")
    print(f"  Targets       : {len(pts)} unique screen positions")

    if n_samples < 30:
        print("  ERROR: Too few samples. Recalibrate.")
        return False

    if reliability is not None:
        reliability.finalize_normalization()

    train_canvas = np.zeros((H, W, 3), np.uint8)
    cv2.putText(train_canvas, f"Training...  {n_samples} samples",
                (W//2 - 250, H//2), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255,255,255), 2)
    cv2.imshow(win_name, train_canvas)
    cv2.waitKey(1)

    calib.fit(all_feats, all_targs, all_phases)
    return True


# ──────────────────────────────────────────────────────────────────────
# Post-calibration accuracy display
# ──────────────────────────────────────────────────────────────────────
def show_calibration_accuracy(calib, W, H, win_name, duration=3.0):
    accuracy_data = calib.per_point_accuracy()
    if not accuracy_data:
        return

    canvas = np.zeros((H, W, 3), np.uint8)
    total_err = 0.0
    for tx, ty, px_, py_, err in accuracy_data:
        total_err += err
        color = (0, 220, 80) if err < 60 else (50, 50, 255)
        cv2.circle(canvas, (int(tx), int(ty)), 14, (180,180,180), 2)
        cv2.circle(canvas, (int(px_), int(py_)), 8, color, -1)
        cv2.line(canvas, (int(tx), int(ty)), (int(px_), int(py_)), color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{err:.0f}px", (int(px_)+10, int(py_)-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    mean_err = total_err / max(len(accuracy_data), 1)
    label = f"Mean error: {mean_err:.1f}px   (circle=target, dot=prediction)"
    cv2.putText(canvas, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
    cv2.putText(canvas, "Starting tracking...", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 220, 100), 1)

    t0 = time.time()
    while time.time() - t0 < duration:
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(30) & 0xFF == 27:
            break


# ──────────────────────────────────────────────────────────────────────
# Gaze Ray Overlay
# ──────────────────────────────────────────────────────────────────────
def draw_gaze_rays(frame, landmarks, world_yaw_deg, world_pitch_deg, ray_len=90):
    """Draw world-gaze direction arrows from both iris centers.

    `frame` must already be horizontally flipped (cv2.flip(frame, 1)) so that
    landmark x coordinates are mirrored to match the display orientation.
    """
    h, w = frame.shape[:2]
    yaw_r   = math.radians(world_yaw_deg)
    pitch_r = math.radians(world_pitch_deg)
    # world_pitch_deg < 0 when looking up (y-down convention, same as head_pitch).
    # sin(negative) < 0 → dy < 0 → tip above iris → arrow points UP when looking up.
    dx = int(math.sin(yaw_r)   * ray_len)
    dy = int(math.sin(pitch_r) * ray_len)
    for iris_idx in (468, 473):
        lm = landmarks[iris_idx]
        # lm.x is in original-frame space; mirror for the flipped display
        cx = int((1.0 - lm.x) * w)
        cy = int(lm.y * h)
        tip = (cx + dx, cy + dy)
        cv2.arrowedLine(frame, (cx, cy), tip, (255, 120, 0), 2, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(frame, (cx, cy), 4, (0, 220, 255), -1)


def draw_sphere_debug(frame, dbg):
    """Draw sphere-model geometry overlay for both eyes.

    Renders: socket landmarks (yellow), eyeball sphere circle (orange),
    C_eye crosshair (magenta), iris circle (cyan), C_eye→iris line (green),
    gaze ray from iris (blue arrow), and text label (model/yaw/pitch).

    The frame must already be horizontally flipped so landmark x is mirrored.
    """
    h, w = frame.shape[:2]

    for side_info in (getattr(dbg, 'sphere_l', None), getattr(dbg, 'sphere_r', None)):
        if side_info is None:
            continue

        iris_cx  = side_info['iris_cx']
        iris_cy  = side_info['iris_cy']
        R_iris   = side_info['R_iris']
        model    = side_info.get('model', 'A')
        yaw_deg  = side_info.get('yaw', 0.0)
        pitch_deg = side_info.get('pitch', 0.0)

        # Mirror x (frame is already flipped): display_x = (1 - x_norm) * w
        px = int((1.0 - iris_cx) * w)
        py = int(iris_cy * h)
        r_iris_px = max(2, int(R_iris * w))

        # Eye-socket landmark dots (yellow)
        socket_3d = side_info.get('socket_3d')
        if socket_3d is not None:
            for pt in socket_3d:
                sx = int((1.0 - float(pt[0])) * w)
                sy = int(float(pt[1]) * h)
                cv2.circle(frame, (sx, sy), 4, (0, 220, 220), -1, cv2.LINE_AA)

        # Iris circle (cyan)
        cv2.circle(frame, (px, py), r_iris_px, (255, 220, 0), 1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 3, (255, 220, 0), -1, cv2.LINE_AA)

        if model == 'S':
            C_eye       = side_info['C_eye']
            R_eye       = side_info['R_eye']
            gaze_local  = side_info['gaze_local']   # head-rotation removed

            cpx = int((1.0 - float(C_eye[0])) * w)
            cpy = int(float(C_eye[1]) * h)
            r_eye_px = max(2, int(R_eye * w))

            # Eyeball sphere projection circle (orange)
            cv2.circle(frame, (cpx, cpy), r_eye_px, (0, 140, 255), 1, cv2.LINE_AA)

            # C_eye crosshair (magenta)
            cv2.drawMarker(frame, (cpx, cpy), (255, 0, 200),
                           cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)

            # C_eye → iris line (green)
            cv2.line(frame, (cpx, cpy), (px, py), (0, 200, 80), 1, cv2.LINE_AA)

            # Gaze ray using gaze_local (head-rotation removed).
            # gaze_local[0] = rightward in head frame → leftward in mirrored display → negate x
            # gaze_local[1] = downward in head frame → same in display
            # This arrow is stable under head rotation — moves only with actual eye rotation.
            ray_len = 70
            ex = px + int(-gaze_local[0] * ray_len)
            ey = py + int( gaze_local[1] * ray_len)
            cv2.arrowedLine(frame, (px, py), (ex, ey),
                            (200, 50, 255), 2, cv2.LINE_AA, tipLength=0.3)  # purple

        # Text label above iris
        color = (0, 200, 80) if model == 'S' else (120, 120, 255)
        label = f"{model} y={yaw_deg:+.1f} p={pitch_deg:+.1f}"
        cv2.putText(frame, label, (px - 40, py - r_iris_px - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────
# Debug Overlay (tracking mode)
# ──────────────────────────────────────────────────────────────────────
def _draw_debug_overlay(frame, dbg, fx, fy, feat, r=0.5):
    h, w = frame.shape[:2]
    panel_w = 360
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, 268), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    def put(text, row, color=(220,220,220)):
        cv2.putText(frame, text, (10, 24 + row*26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)

    yaw_ok   = abs(dbg.head_yaw)   < 45
    pitch_ok = abs(dbg.head_pitch) < 45
    put(f"HEAD  yaw ={dbg.head_yaw:+6.1f}  pitch={dbg.head_pitch:+6.1f}  roll={dbg.head_roll:+5.1f}",
        0, (100,255,100) if yaw_ok and pitch_ok else (80,80,255))
    put(f"L2CS  yaw ={dbg.l2cs_yaw:+6.1f}  pitch={dbg.l2cs_pitch:+6.1f}  [cam-space]",  1, (255,200,80))
    put(f"WORLD yaw ={dbg.world_yaw:+6.1f}  pitch={dbg.world_pitch:+6.1f}  [head-comp]", 2, (80,200,255))
    put(f"GAZE  x   ={fx:+6.3f}  y    ={fy:+6.3f}", 3, (0,255,120))
    blink_str = "BLINK" if dbg.is_blinking else "open"
    put(f"EAR   {dbg.ear:.3f}  {blink_str}", 4,
        (80, 80, 255) if dbg.is_blinking else (180,180,180))
    feat_norm = float(np.linalg.norm(feat[:513])) if len(feat) >= 513 else 0.0
    put(f"FEAT  dim={len(feat)}  |face_norm|={feat_norm:.2f}", 5, (160,160,160))
    r_col = (0, int(255 * r), int(255 * (1.0 - r)))   # green=high, red=low
    put(f"RELY  r   ={r:5.3f}  [vel+cross-model]", 6, r_col)

    cx, cy = w - 100, 100
    _draw_gaze_arrow(frame, cx, cy, dbg.head_yaw, dbg.head_pitch,
                     color=(100,255,100), label="HEAD", radius=70)
    cx2, cy2 = w - 100, 260
    _draw_gaze_arrow(frame, cx2, cy2, dbg.world_yaw, dbg.world_pitch,
                     color=(80,200,255), label="WORLD", radius=70)


def _draw_gaze_arrow(frame, cx, cy, yaw_deg, pitch_deg, color, label, radius=60):
    cv2.circle(frame, (cx, cy), radius, (40,40,40), -1)
    cv2.circle(frame, (cx, cy), radius, color, 1)
    yaw_r   = np.radians(yaw_deg)
    pitch_r = np.radians(pitch_deg)
    dx =  int( np.sin(yaw_r)   * radius * 0.8)
    dy =  int( np.sin(pitch_r) * radius * 0.8)
    ex, ey = cx + dx, cy + dy
    cv2.arrowedLine(frame, (cx, cy), (ex, ey), color, 2, tipLength=0.3)
    cv2.circle(frame, (cx, cy), 4, (255,255,255), -1)
    cv2.putText(frame, label,
                (cx - radius, cy + radius + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"y{yaw_deg:+.0f} p{pitch_deg:+.0f}",
                (cx - radius, cy + radius + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────
# Wait for Face Detection + Countdown
# ──────────────────────────────────────────────────────────────────────
def wait_for_face_countdown(estimator, cam, W, H, win_name, dur=2.0):
    fd_start = None
    while True:
        frame = cam.read()
        if frame is None: continue
        feat, blink, _ = estimator.process(frame)
        face_ok = feat is not None and not blink
        canvas = np.zeros((H, W, 3), np.uint8)
        now = time.time()
        if face_ok:
            if fd_start is None: fd_start = now
            elapsed = now - fd_start
            if elapsed >= dur:
                return True
            t = elapsed / dur
            ease = t*t*(3-2*t)
            ang  = int(360 * (1-ease))
            cv2.ellipse(canvas, (W//2, H//2), (55,55), 0, -90, -90+ang, (0,220,80), -1)
            cv2.putText(canvas, "Hold still...",
                        (W//2-100, H//2+80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200,200,200), 2)
        else:
            fd_start = None
            cv2.putText(canvas, "Face not detected",
                        (W//2-200, H//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50,50,255), 3)
        cv2.imshow(win_name, canvas)
        if cv2.waitKey(1) & 0xFF == 27:
            return False


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def get_screen_size():
    import tkinter as tk
    root = tk.Tk()
    w, h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.destroy()
    return w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calibrate',    action='store_true',
                    help='Run multi-pose calibration (frontal + left + right + up + down, 45 points)')
    ap.add_argument('--preview',      action='store_true')
    ap.add_argument('--debug',        action='store_true')
    ap.add_argument('--mesh',         action='store_true')
    ap.add_argument('--kalman_ema',   type=float, default=0.35)
    ap.add_argument('--osc_ip',       type=str,   default='127.0.0.1')
    ap.add_argument('--osc_port',     type=int,   default=8000)
    ap.add_argument('--model',        type=str,   default='models/L2CSNet_gaze360.pkl')
    ap.add_argument('--outlier_k',    type=float, default=2.5)
    ap.add_argument('--grid_rows',    type=int,   default=3,
                    help='Grid rows per pose (default 3; 3×3×5poses = 45 points)')
    ap.add_argument('--grid_cols',    type=int,   default=3,
                    help='Grid cols per pose (default 3)')
    ap.add_argument('--margin',       type=float, default=0.02,
                    help='Screen edge margin as fraction (default 0.02 = 2%%)')
    ap.add_argument('--edge-focus',   action='store_true',
                    help='Chebyshev node grid: dense at edges, sparse at centre')
    ap.add_argument('--pulse_secs',   type=float, default=0.8)
    ap.add_argument('--capture_secs', type=float, default=1.5)
    ap.add_argument('--min_frames',   type=int,   default=8,
                    help='Min gated frames per calibration point (default 8)')
    ap.add_argument('--show_accuracy', action='store_true', default=True)
    ap.add_argument('--yaw_sign_flip', action='store_true',
                    help='Flip yaw sign convention if LEFT/RIGHT phases are swapped on your camera')
    # New CLI arguments (Fix 8 / module-level additions)
    ap.add_argument('--save-calib',   type=str,   default=None, metavar='FILE',
                    help='Path to save calibration after fitting (e.g. calib_v2.pkl)')
    ap.add_argument('--load-calib',   type=str,   default=None, metavar='FILE',
                    help='Skip calibration and load from file')
    ap.add_argument('--blink-ratio',  type=float, default=0.75,
                    help='Blink detection ratio threshold (default 0.75)')
    ap.add_argument('--l2cs-every',  type=int,   default=1,
                    help='Run L2CS every N frames (default 1; 2-3 reduces CPU ~50%%)')
    ap.add_argument('--full-features', action='store_true',
                    help='Use full 522-dim features; default is 12-dim slim')
    ap.add_argument('--eval-models',  action='store_true',
                    help='Evaluate 4 models at calibration time and deploy winner')
    ap.add_argument('--osc_hz',      type=float, default=60.0,
                    help='Max OSC send rate in Hz (default 60); 0 = unlimited')
    ap.add_argument('--mp_scale',    type=float, default=1.0,
                    help='Scale factor applied to camera frame before MediaPipe (default 1.0 = full res; 0.5 saves ~40%% CPU but degrades landmark stability)')
    ap.add_argument('--ema_slow',    type=float, default=0.2,
                    help='AdaptiveEMA alpha for fixations (default 0.2)')
    ap.add_argument('--ema_fast',    type=float, default=0.9,
                    help='AdaptiveEMA alpha for saccades (default 0.9)')
    ap.add_argument('--ema_vel',     type=float, default=40.0,
                    help='AdaptiveEMA velocity threshold in px (default 40)')
    ap.add_argument('--gaze-ray',    action='store_true',
                    help='Overlay gaze direction arrows from iris centers in the preview window')
    ap.add_argument('--sphere-debug', action='store_true',
                    help='Overlay sphere-model geometry (socket dots, eyeball circle, gaze ray) for debugging')
    ap.add_argument('--rel-w-vel',   type=float, default=0.5,
                    help='Reliability: weight of velocity-variance component (default 0.5)')
    ap.add_argument('--rel-w-con',   type=float, default=0.5,
                    help='Reliability: weight of cross-model consistency component (default 0.5)')
    args = ap.parse_args()

    from pythonosc.udp_client import SimpleUDPClient
    osc      = SimpleUDPClient(args.osc_ip, args.osc_port)
    W, H     = get_screen_size()
    cam      = AsyncCamera(src=0, width=1280, height=720)

    slim = not args.full_features
    est  = GazeEstimator(1280, 720, model_path=args.model,
                         slim_features=slim,
                         blink_ratio=args.blink_ratio,
                         l2cs_every=args.l2cs_every,
                         mp_scale=args.mp_scale)
    calib    = GazeCalibrator(outlier_mad_k=args.outlier_k,
                               eval_models=args.eval_models)
    smoother    = AdaptiveEMAFilter(alpha_slow=args.ema_slow,
                                    alpha_fast=args.ema_fast,
                                    vel_threshold_px=args.ema_vel)
    reliability = ReliabilityEstimator(w_velocity=args.rel_w_vel,
                                       w_consistency=args.rel_w_con)

    if args.yaw_sign_flip:
        for ph in CALIB_PHASES:
            ph["yaw_center"] *= -1
        print("NOTE: yaw_center signs flipped by --yaw_sign_flip")

    last_x, last_y = W/2, H/2
    mode = "CALIBRATION" if args.calibrate else "TRACKING"
    WIN  = "Calibration" if args.calibrate else "Preview"

    # Fix 8: load calibration from file if --load-calib given
    if args.load_calib:
        calib = GazeCalibrator.load(args.load_calib)
        rel_params = getattr(calib, '_reliability_params', None)
        if rel_params:
            reliability.load_norm_params(rel_params)
            print(f"[Reliability] Normalization loaded from {args.load_calib}")
        else:
            print("[Reliability] No normalization in calibration file — using defaults.")
        mode = "TRACKING"

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    if args.calibrate and mode == "CALIBRATION":
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    try:
        if mode == "CALIBRATION":
            # 顔検出待機
            ok = wait_for_face_countdown(est, cam, W, H, WIN, dur=2.0)
            if not ok:
                return

            # 5フェーズキャリブレーション
            calib_ok = run_multi_pose_calibration(
                est, cam, calib, W, H, WIN,
                rows=args.grid_rows,
                cols=args.grid_cols,
                margin=args.margin,
                pulse_secs=args.pulse_secs,
                capture_secs=args.capture_secs,
                min_frames_per_point=args.min_frames,
                edge_focus=args.edge_focus,
                reliability=reliability,
            )

            if not calib_ok or not calib.is_calibrated:
                fail_canvas = np.zeros((H, W, 3), np.uint8)
                cv2.putText(fail_canvas, "Calibration failed. Re-run with --calibrate.",
                            (W//2 - 380, H//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50,50,255), 2)
                cv2.imshow(WIN, fail_canvas)
                cv2.waitKey(3000)
                return

            # Fix 8: save calibration to file if --save-calib given
            if args.save_calib:
                calib.save(args.save_calib, reliability=reliability)

            # 精度表示
            if args.show_accuracy:
                show_calibration_accuracy(calib, W, H, WIN, duration=3.5)

            cv2.destroyWindow(WIN)
            cv2.waitKey(1)
            mode = "TRACKING"
            if args.preview:
                cv2.namedWindow("Preview", cv2.WINDOW_NORMAL)

        # ── TRACKING ──────────────────────────────────────────────────────────
        tracking_face    = False
        face_lost_frames = 0
        FACE_LOST_GRACE  = 8   # ~250 ms at 30 fps before declaring /gaze/lost
        r                = 0.5  # reliability score; updated each frame
        # MAX_JUMP_PX: clamp per-frame position movement to this many screen pixels.
        # Prevents the displayed cursor from teleporting on prediction spikes while
        # still allowing the smoother's internal state to converge quickly.
        # WHY NO hard SPIKE_REJECT threshold: a threshold of 750 px would freeze
        # tracking whenever the user moves their gaze from one side of the screen
        # to the other (left→right on 1920px = ~1500 px > 750). The clamping below
        # is sufficient: large jumps are smoothed over 2–4 frames rather than blocked.
        MAX_JUMP_PX      = 300

        _osc_interval   = (1.0 / args.osc_hz) if args.osc_hz > 0 else 0.0
        _last_osc_t     = 0.0

        while mode == "TRACKING":
            # Surface camera thread errors immediately instead of silently stalling
            if cam._error:
                raise RuntimeError(f"Camera thread failed: {cam._error}")

            frame = cam.read()
            if frame is None: continue

            feat, is_blink, dbg = est.process(frame)
            display = cv2.flip(frame, 1)

            if feat is not None and not is_blink:
                # Normal tracking frame
                face_lost_frames = 0
                tracking_face    = True
                pred = calib.predict(feat)
                if pred is not None:
                    rx, ry = pred[0], pred[1]
                    # Always update smoother with the raw prediction.
                    # On the first valid frame (smoother.pos is None) this bootstraps
                    # the smoother directly to the prediction position regardless of
                    # how far it is from last_x/last_y (which starts at screen centre).
                    sx, sy = smoother.update(rx, ry)
                    # Clamp the per-frame position step to MAX_JUMP_PX.
                    # This prevents visible teleportation on single-frame prediction
                    # spikes while allowing the smoother to converge over 2–4 frames
                    # for large but legitimate gaze movements (e.g. left→right sweep).
                    jump = math.hypot(sx - last_x, sy - last_y)
                    if jump > MAX_JUMP_PX:
                        scale = MAX_JUMP_PX / jump
                        sx = last_x + (sx - last_x) * scale
                        sy = last_y + (sy - last_y) * scale
                    last_x = float(np.clip(sx, 0, W))
                    last_y = float(np.clip(sy, 0, H))
                if dbg is not None:
                    r = reliability.update(dbg)
            elif feat is None:
                # Face not detected — grace period before declaring lost
                face_lost_frames += 1
                if face_lost_frames == FACE_LOST_GRACE and tracking_face:
                    osc.send_message("/gaze/lost", 1.0)
                    tracking_face = False
                    est.reset_head_pose()   # prevent stale R_head EMA on reacquisition
                # Smoother NOT reset: freeze last position, recover smoothly
            # else: is_blink — freeze position, no state change, no /gaze/lost

            fx, fy = last_x / W, last_y / H
            _now = time.monotonic()
            if _now - _last_osc_t >= _osc_interval:
                osc.send_message("/gaze", [fx, fy, float(r)])
                _last_osc_t = _now

            if args.preview:
                px_ = int(last_x * display.shape[1] / W)
                py_ = int(last_y * display.shape[0] / H)

                if args.mesh and dbg is not None and hasattr(dbg, 'landmarks'):
                    draw_face_mesh(
                        display, dbg.landmarks,
                        img_w=display.shape[1], img_h=display.shape[0],
                        flipped=True,
                        draw_contours=True, draw_irises=True,
                        draw_all_points=True,
                    )

                if args.gaze_ray and dbg is not None and hasattr(dbg, 'landmarks'):
                    draw_gaze_rays(display, dbg.landmarks,
                                   dbg.world_yaw, dbg.world_pitch)

                if args.sphere_debug and dbg is not None:
                    draw_sphere_debug(display, dbg)

                # 視線ドット
                col = (0, 80, 255) if is_blink else (0, 255, 60)
                cv2.circle(display, (px_, py_), 18, col, -1)
                cv2.circle(display, (px_, py_), 18, (255,255,255), 2)

                # ヘッドポーズ HUD（右上コーナー）
                if dbg is not None:
                    draw_head_pose_hud(display, dbg.head_yaw, dbg.head_pitch,
                                       phase=None, in_gate=False)

                if args.debug and dbg is not None:
                    _draw_debug_overlay(display, dbg, fx, fy,
                                        feat if feat is not None
                                        else np.zeros(est.feat_dim),
                                        r=r)

                cv2.imshow("Preview", display)
                if cv2.waitKey(1) & 0xFF == 27: break
            else:
                if cv2.waitKey(1) & 0xFF == 27: break

    finally:
        cam.stop()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
