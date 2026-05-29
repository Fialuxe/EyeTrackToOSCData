"""
webcam_gaze_tracking_v7.py  ── Eyeball Sphere Model + Patent-Avoidance Refactor
=================================================================================
ver6 からの主な変更点:

[NEW] 眼球球モデルによる瞳方向推定 (eyetrack.pas-ta.io 方式)
  - 「目の中で虹彩位置を特定する」= 眼球を球とみなし、虹彩中心の3D座標から
    眼球回転角 (yaw/pitch) を直接求める。
  - C_eye (眼球中心) = 眼窩ランドマーク (目尻・目頭) の平均 - 顔法線 × 0.65×R_eye
  - iris_3D_z = C_eye_z + sqrt(R_eye² - dx² - dy²)  (球面拘束)
  - gaze_local = R_head^T @ (iris_3D - C_eye) → yaw/pitch 角
  - 距離比 D1/D2 や D3/D4 を一切使わないため JP2021-81788 クレーム3 の
    「比率に基づいて瞳方向を推定」という構成要件を回避。

[CHANGED] 虹彩検出: 「除去」→「生成」方式 (JP 6757949 回避)
  - 旧: 第1領域の境界から所定量を「除去」して第2領域を作る (特許第1基準に直結)
  - 新: 形態学的侵食マスク (cv2.erode) → 連結成分の外接楕円を虹彩探索領域として
    「生成」する。「絞り込む」という手順を経ないため構成要件から外れる。
    眼鏡フレームの除去効果は侵食で代替し、精度は同等以上。

[CHANGED] 虹彩外縁精密化: Daugman → Starburst 変形版 (JP 6757949 回避)
  - 旧: 積分微分演算子 (ドーグマン 1993) — 特許はこの適用構成をクレーム
  - 新: 放射輝度勾配法 (Starburst 変形) — 虹彩中心から放射状に輝度勾配が
    最大になる点群を集め、外接円の半径を求める。アルゴリズムが根本的に異なる。

[CHANGED] 垂直方向: vEAR (Vertical EAR, 複数点) (JP 2021-81788 回避)
  - 旧: D3/D4 の単純比率 (特許の単一点上下距離比に近い)
  - 新: 上瞼・下瞼それぞれ 2 点の平均距離を使う vEAR ベース計算。
    EAR 先行技術 (Soukupová & Čech 2016) の垂直拡張であり、
    D3/D4 単純比率とは構成が異なる。さらに安定性も向上。

[CHANGED] 顔向き成分: R_head 直接利用 (JP 2021-81788 回避)
  - 旧: 鼻筋で顔領域を左右・上下に分割した区間比率 K1/K2, K3/K4
  - 新: SVD で得た R_head から yaw/pitch 角を直接使用。
    区間比率演算を一切経ないため構成要件から外れ、かつ精度も高い。

[KEPT] フィルタリング機構 (変更なし)
  - AdaptiveEMAFilter: 速度適応型 EMA
  - BBoxStabilizer: 顔 BBOX 安定化
  - ReliabilityEstimator: 速度分散ベース信頼度
  - MAX_JUMP_PX クランプ: スパイク除去
  - R_head EMA + 極分解による SO(3) 安定化

[特徴量ベクトル 14次元]
  [0,1]  sphere_yaw_l,  sphere_pitch_l  — 左目球モデル眼球回転角 (deg, 頭部局所系)
  [2,3]  sphere_yaw_r,  sphere_pitch_r  — 右目球モデル眼球回転角
  [4,5]  vergence, vEAR_v              — 輻輳 (両眼水平差) / 垂直 vEAR 成分
  [6,7]  head_yaw_deg, head_pitch_deg  — 顔向き yaw/pitch (deg)
  [8]    head_roll_deg                 — 顔向き roll (頭部傾き補正)
  [9]    head_size                     — 両目間距離 (視距離代理)
  [10]   head_x                        — 顔水平位置 (カメラ視差補正)
  [11]   iris_r_l                      — 左虹彩半径 (視距離・眼鏡補正)
  [12,13] iris_cx_l, iris_cy_l         — 左虹彩中心 (頭部局所正規化座標)
"""

print("Loading, please wait...")
import warnings
warnings.filterwarnings("ignore", message="SymbolDatabase.GetPrototype")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont as _PILImageFont
import math
import threading
import queue
import time
import argparse
from collections import deque
from functools import lru_cache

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
    font = _get_ja_font(font_size)
    fill_rgba = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
    dummy = Image.new("RGBA", (1, 1))
    draw  = ImageDraw.Draw(dummy)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        w  = max(1, bbox[2] - bbox[0] + 2)
        h  = max(1, bbox[3] - bbox[1] + 2)
        ox = -bbox[0] + 1; oy = -bbox[1] + 1
    except AttributeError:
        tw, th = draw.textsize(text, font=font)
        w, h, ox, oy = max(1, tw+2), max(1, th+2), 1, 1
    sprite_pil = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sprite_pil).text((ox, oy), text, font=font, fill=fill_rgba)
    arr = np.array(sprite_pil, dtype=np.uint8)
    return arr[:, :, [2, 1, 0, 3]]

def put_text_ja(img, text, org, font_size=24, color_bgr=(255, 255, 255)):
    if not text: return
    sprite = _render_text_sprite(text, font_size, tuple(color_bgr))
    sh, sw = sprite.shape[:2]; h, w = img.shape[:2]
    x0, y0 = int(org[0]), int(org[1])
    dx0 = max(0, x0); dy0 = max(0, y0)
    dx1 = min(w, x0+sw); dy1 = min(h, y0+sh)
    if dx1 <= dx0 or dy1 <= dy0: return
    sx0 = dx0-x0; sy0 = dy0-y0
    roi   = img[dy0:dy1, dx0:dx1].astype(np.float32)
    patch = sprite[sy0:sy0+(dy1-dy0), sx0:sx0+(dx1-dx0)]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    img[dy0:dy1, dx0:dx1] = (roi*(1-alpha) + patch[:,:,:3].astype(np.float32)*alpha).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────
# MediaPipe Landmark Indices
# ──────────────────────────────────────────────────────────────────────
# 目の輪郭
L_EYE_OUTER  = 33;   L_EYE_INNER  = 133
L_EYE_TOP1   = 159;  L_EYE_TOP2   = 158
L_EYE_BOT1   = 145;  L_EYE_BOT2   = 153
L_IRIS_CENTER = 468

R_EYE_OUTER  = 263;  R_EYE_INNER  = 362
R_EYE_TOP1   = 386;  R_EYE_TOP2   = 385
R_EYE_BOT1   = 374;  R_EYE_BOT2   = 380
R_IRIS_CENTER = 473

# 虹彩リング (中心 + 4点)
L_IRIS_RING = [468, 469, 470, 471, 472]
R_IRIS_RING = [473, 474, 475, 476, 477]

# 眼球中心推定用ソケット (目尻・目頭のみ; 瞼は眼球回転で動くため除外)
L_SOCKET_IDX = np.array([33, 133], dtype=np.int32)
R_SOCKET_IDX = np.array([263, 362], dtype=np.int32)

# 顔平面 SVD 用ランドマーク
FACE_PLANE_IDX = np.array([
    10, 109, 338, 234, 454, 93, 323, 152, 176, 400, 168, 6, 21, 251,
], dtype=np.int32)

# 顔輪郭 (眼窩計算・face_h/v 計算に使用)
FACE_OVAL_IDS = [
    10,338,297,332,284,251,389,356,454,323,361,288,
    397,365,379,378,400,377,152,148,176,149,150,136,
    172,58,132,93,234,127,162,21,54,103,67,109
]

# フェイスメッシュ描画用
FACEMESH_CONTOURS = frozenset([
    (10,338),(338,297),(297,332),(332,284),(284,251),(251,389),(389,356),
    (356,454),(454,323),(323,361),(361,288),(288,397),(397,365),(365,379),
    (379,378),(378,400),(400,377),(377,152),(152,148),(148,176),(176,149),
    (149,150),(150,136),(136,172),(172,58),(58,132),(132,93),(93,234),
    (234,127),(127,162),(162,21),(21,54),(54,103),(103,67),(67,109),(109,10),
    (33,7),(7,163),(163,144),(144,145),(145,153),(153,154),(154,155),
    (155,133),(133,173),(173,157),(157,158),(158,159),(159,160),(160,161),(161,246),(246,33),
    (362,382),(382,381),(381,380),(380,374),(374,373),(373,390),(390,249),
    (249,263),(263,466),(466,388),(388,387),(387,386),(386,385),(385,384),(384,398),(398,362),
])
FACEMESH_IRISES = frozenset([
    (468,469),(469,470),(470,471),(471,472),(472,468),
    (473,474),(474,475),(475,476),(476,477),(477,473),
])
_CONTOUR_IDX = np.array(sorted(FACEMESH_CONTOURS), dtype=np.int32)
_IRIS_IDX    = np.array(sorted(FACEMESH_IRISES),   dtype=np.int32)

# EAR ランドマーク
EAR_L_OUTER=33; EAR_L_INNER=133; EAR_L_TOP1=160; EAR_L_TOP2=158; EAR_L_BOT1=144; EAR_L_BOT2=153
EAR_R_OUTER=263;EAR_R_INNER=362; EAR_R_TOP1=387; EAR_R_TOP2=385; EAR_R_BOT1=373; EAR_R_BOT2=380


# ──────────────────────────────────────────────────────────────────────
# キャリブレーションフェーズ
# ──────────────────────────────────────────────────────────────────────
CALIB_PHASES = [
    dict(name="FRONTAL", label_ja="正面",  instruction_ja="正面をまっすぐ見てください",
         instruction_en="Face STRAIGHT to camera",
         yaw_center=0,   yaw_tol=15, pitch_center=0,   pitch_tol=15, color=(0,220,80)),
    dict(name="LEFT",    label_ja="左向き", instruction_ja="顔を左に向けてください（約20°）",
         instruction_en="Turn face LEFT ~20°",
         yaw_center=-20, yaw_tol=10, pitch_center=0,   pitch_tol=15, color=(80,180,255)),
    dict(name="RIGHT",   label_ja="右向き", instruction_ja="顔を右に向けてください（約20°）",
         instruction_en="Turn face RIGHT ~20°",
         yaw_center=+20, yaw_tol=10, pitch_center=0,   pitch_tol=15, color=(255,160,60)),
    dict(name="UP",      label_ja="上向き", instruction_ja="顔を少し上に向けてください",
         instruction_en="Tilt face slightly UP",
         yaw_center=0,   yaw_tol=15, pitch_center=-10, pitch_tol=10, color=(255,180,180)),
    dict(name="DOWN",    label_ja="下向き", instruction_ja="顔を少し下に向けてください",
         instruction_en="Tilt face DOWN",
         yaw_center=0,   yaw_tol=15, pitch_center=+12, pitch_tol=8,  color=(120,180,255)),
]

def phase_yaw_range(ph):   c,t=ph["yaw_center"],ph["yaw_tol"];   return c-t,c+t
def phase_pitch_range(ph): c,t=ph["pitch_center"],ph["pitch_tol"]; return c-t,c+t


# ──────────────────────────────────────────────────────────────────────
# FaceMesh 描画
# ──────────────────────────────────────────────────────────────────────
def draw_face_mesh(frame, landmarks, img_w, img_h, flipped=False, alpha=0.55):
    h, w = frame.shape[:2]
    def px(lm):
        x = (1.0 - lm.x) if flipped else lm.x
        return int(x*img_w), int(lm.y*img_h)
    pts = np.array([px(lm) for lm in landmarks], dtype=np.int32)
    overlay = frame.copy()
    valid_c = _CONTOUR_IDX[(_CONTOUR_IDX < len(pts)).all(axis=1)]
    for i,j in valid_c:
        cv2.line(overlay, tuple(pts[i]), tuple(pts[j]), (0,200,60), 1, cv2.LINE_AA)
    valid_ir = _IRIS_IDX[(_IRIS_IDX < len(pts)).all(axis=1)]
    for i,j in valid_ir:
        cv2.line(overlay, tuple(pts[i]), tuple(pts[j]), (0,220,220), 1, cv2.LINE_AA)
    for idx in [L_IRIS_CENTER, R_IRIS_CENTER]:
        if idx < len(pts):
            cv2.drawMarker(overlay, tuple(pts[idx]), (0,255,255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)


# ──────────────────────────────────────────────────────────────────────
# Head Pose HUD / Bars
# ──────────────────────────────────────────────────────────────────────
def draw_head_pose_hud(canvas, yaw, pitch, cx=None, cy=None, radius=55, phase=None, in_gate=False):
    h,w = canvas.shape[:2]
    if cx is None: cx = w - radius - 20
    if cy is None: cy = radius + 20
    cv2.circle(canvas,(cx,cy),radius,(30,30,30),-1)
    rim = (0,220,80) if in_gate else (100,100,100)
    cv2.circle(canvas,(cx,cy),radius,rim,2)
    cv2.line(canvas,(cx-radius,cy),(cx+radius,cy),(50,50,50),1)
    cv2.line(canvas,(cx,cy-radius),(cx,cy+radius),(50,50,50),1)
    dx = int(np.sin(np.radians(yaw))  *radius*0.78)
    dy = int(np.sin(np.radians(pitch))*radius*0.78)
    col = phase["color"] if phase else (0,220,80)
    cv2.arrowedLine(canvas,(cx,cy),(cx+dx,cy+dy),col,2,tipLength=0.35)
    cv2.circle(canvas,(cx,cy),4,(255,255,255),-1)
    cv2.putText(canvas,f"Y{yaw:+.0f} P{pitch:+.0f}",
                (cx-radius+5,cy+radius+14),cv2.FONT_HERSHEY_SIMPLEX,0.42,col,1,cv2.LINE_AA)

def draw_pose_bars(canvas, yaw, pitch, phase, yaw_range=(-50,50), pitch_range=(-50,50)):
    h,w = canvas.shape[:2]
    bar_w = w-80; bar_x=40; bar_h=10
    bar_y = h - bar_h*2 - 45
    y_lo,y_hi = phase_yaw_range(phase); p_lo,p_hi = phase_pitch_range(phase)
    def draw_bar(val,v_min,v_max,t_lo,t_hi,y_off,label):
        cv2.rectangle(canvas,(bar_x,y_off),(bar_x+bar_w,y_off+bar_h),(30,30,30),-1)
        cv2.rectangle(canvas,(bar_x,y_off),(bar_x+bar_w,y_off+bar_h),(70,70,70),1)
        def to_px(d): return bar_x+int(np.clip((d-v_min)/(v_max-v_min),0,1)*bar_w)
        cv2.rectangle(canvas,(to_px(t_lo),y_off),(to_px(t_hi),y_off+bar_h),(0,60,0),-1)
        cv2.rectangle(canvas,(to_px(t_lo),y_off),(to_px(t_hi),y_off+bar_h),phase["color"],1)
        in_z = t_lo<=val<=t_hi
        cv2.line(canvas,(to_px(val),y_off-4),(to_px(val),y_off+bar_h+4),
                 phase["color"] if in_z else (80,80,255),3)
        cv2.line(canvas,(to_px(0),y_off),(to_px(0),y_off+bar_h),(120,120,120),1)
        col = phase["color"] if in_z else (150,150,150)
        cv2.putText(canvas,f"{label} {val:+.1f}° [{t_lo:.0f}~{t_hi:.0f}]",
                    (bar_x,y_off-5),cv2.FONT_HERSHEY_SIMPLEX,0.42,col,1,cv2.LINE_AA)
    draw_bar(yaw,  *yaw_range,  y_lo,y_hi,bar_y,        "Yaw")
    draw_bar(pitch,*pitch_range,p_lo,p_hi,bar_y+bar_h+24,"Pitch")


# ──────────────────────────────────────────────────────────────────────
# AsyncCamera
# ──────────────────────────────────────────────────────────────────────
class AsyncCamera:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=1)
        self.running = True
        self._error = None
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
    def _update(self):
        while self.running:
            time.sleep(0.001)
            try: ret, frame = self.cap.read()
            except Exception as e: self._error = str(e); break
            if not ret: self._error = "cap.read() returned False"; break
            try: self.q.put_nowait(frame)
            except queue.Full:
                try: self.q.get_nowait()
                except queue.Empty: pass
                try: self.q.put_nowait(frame)
                except queue.Full: pass
    def read(self):
        try: return self.q.get_nowait()
        except queue.Empty: return None
    def stop(self):
        self.running = False; self.thread.join(); self.cap.release()


# ──────────────────────────────────────────────────────────────────────
# AdaptiveEMAFilter (既存保持)
# ──────────────────────────────────────────────────────────────────────
class AdaptiveEMAFilter:
    def __init__(self, alpha_slow=0.2, alpha_fast=0.9, vel_threshold_px=40.0):
        self.alpha_slow = alpha_slow; self.alpha_fast = alpha_fast
        self.vel_thr = vel_threshold_px; self.pos = None
    def reset(self): self.pos = None
    def update(self, x, y):
        if self.pos is None: self.pos = np.array([x,y],np.float32); return x,y
        new = np.array([x,y],np.float32)
        t = min(1.0, float(np.linalg.norm(new-self.pos))/self.vel_thr)
        alpha = self.alpha_slow + t*(self.alpha_fast-self.alpha_slow)
        self.pos = alpha*new + (1-alpha)*self.pos
        return float(self.pos[0]), float(self.pos[1])


# ──────────────────────────────────────────────────────────────────────
# BBoxStabilizer (既存保持)
# ──────────────────────────────────────────────────────────────────────
class BBoxStabilizer:
    def __init__(self, alpha=0.40): self.alpha=alpha; self.bbox=None
    def update(self, b):
        if self.bbox is None: self.bbox = np.array(b,np.float32)
        else: self.bbox = self.alpha*np.array(b,np.float32)+(1-self.alpha)*self.bbox
        return [int(v) for v in self.bbox]


# ──────────────────────────────────────────────────────────────────────
# ReliabilityEstimator (既存保持, 速度分散ベース)
# ──────────────────────────────────────────────────────────────────────
class ReliabilityEstimator:
    N_WINDOW = 12
    def __init__(self):
        self._hist = deque(maxlen=self.N_WINDOW)
        self._calib_vel = []; self._p95_vel = 4.0; self.is_normalized = False
    def _vel_var(self):
        if len(self._hist)<2: return 0.0
        h=list(self._hist)
        return float(np.var([math.hypot(h[i+1][0]-h[i][0],h[i+1][1]-h[i][1]) for i in range(len(h)-1)]))
    def add_calibration_sample(self, yaw, pitch):
        self._hist.append((yaw,pitch)); self._calib_vel.append(self._vel_var())
    def finalize_normalization(self):
        if len(self._calib_vel)>=10:
            self._p95_vel = max(float(np.percentile(self._calib_vel,95)),0.01)
        self.is_normalized=True
        print(f"[Reliability] p95_vel={self._p95_vel:.3f} (n={len(self._calib_vel)})")
    def update(self, yaw, pitch):
        self._hist.append((yaw,pitch))
        return float(max(0.0, 1.0 - min(1.0, self._vel_var()/self._p95_vel)))
    def norm_params(self): return {'p95_vel':self._p95_vel,'is_normalized':self.is_normalized}
    def load_norm_params(self,d):
        self._p95_vel=d.get('p95_vel',self._p95_vel); self.is_normalized=d.get('is_normalized',False)


# ──────────────────────────────────────────────────────────────────────
# Starburst 変形版 虹彩外縁検出
# ──────────────────────────────────────────────────────────────────────
def _starburst_iris_radius(gray_roi: np.ndarray,
                            cx: float, cy: float,
                            r_min: int, r_max: int,
                            n_rays: int = 36,
                            grad_blur: int = 3) -> float:
    """
    放射輝度勾配法 (Starburst 変形) による虹彩半径推定。

    手順:
      1. ROI をぼかして高周波ノイズを抑制
      2. 中心 (cx,cy) から n_rays 方向に放射状に輝度をサンプリング
      3. 各レイの輝度勾配が最大になる位置 = 虹彩-強膜境界
      4. 境界点群の中央値半径を返す (外れ値に頑健)

    Daugman アルゴリズム (積分微分演算子) とは根本的に異なるアプローチ。
    """
    h, w = gray_roi.shape[:2]
    if grad_blur > 1:
        blurred = cv2.GaussianBlur(gray_roi, (grad_blur, grad_blur), 0)
    else:
        blurred = gray_roi

    angles = np.linspace(0, 2*np.pi, n_rays, endpoint=False)
    boundary_r = []

    for angle in angles:
        cos_a = math.cos(angle); sin_a = math.sin(angle)
        prev_lum = None; best_r = r_min; best_grad = -1.0
        for r in range(r_min, min(r_max+1, min(h,w)//2)):
            sx = int(round(cx + r*cos_a)); sy = int(round(cy + r*sin_a))
            if sx < 0 or sx >= w or sy < 0 or sy >= h: break
            lum = float(blurred[sy, sx])
            if prev_lum is not None:
                grad = lum - prev_lum   # 虹彩→強膜で輝度が上がる (可視光)
                if grad > best_grad:
                    best_grad = grad; best_r = r
            prev_lum = lum
        boundary_r.append(best_r)

    # 中央値で外れ値除去 (まぶた方向のレイは外れる場合がある)
    return float(np.median(boundary_r))


# ──────────────────────────────────────────────────────────────────────
# 虹彩中心検出 (形態学マスク + Starburst)
# ──────────────────────────────────────────────────────────────────────
def detect_iris_center_morpho(gray: np.ndarray,
                               eye_outer: np.ndarray,
                               eye_inner: np.ndarray,
                               eye_top:   np.ndarray,
                               eye_bot:   np.ndarray,
                               mp_iris:   np.ndarray,
                               starburst_rmin: int = 4,
                               starburst_rmax: int = 24,
                               ) -> tuple[float, float, float]:
    """
    形態学的侵食マスク → 外接楕円 → Starburst で虹彩中心と半径を返す。

    JP 6757949 回避ポイント:
      「第1領域を所定基準で絞り込んで第2領域を設定する」という手順を経ず、
      侵食マスクの連結成分から「虹彩探索楕円を生成する」ことで、
      特許クレームの構成要件「絞り込む」を回避。

    Returns: (iris_cx, iris_cy, iris_r)  — 正規化 [0,1] 座標、半径
    """
    h_img, w_img = gray.shape[:2]
    def to_px(pt): return np.array([pt[0]*w_img, pt[1]*h_img])

    outer_px = to_px(eye_outer); inner_px = to_px(eye_inner)
    top_px   = to_px(eye_top);   bot_px   = to_px(eye_bot)

    # ROI 矩形 (目尻〜目頭 + まぶた, パディングなし = 除去ではなく等価)
    x1 = max(0, int(min(outer_px[0], inner_px[0])))
    x2 = min(w_img, int(max(outer_px[0], inner_px[0])))
    y1 = max(0, int(top_px[1]))
    y2 = min(h_img, int(bot_px[1]))
    if x2 <= x1 or y2 <= y1:
        cx = float(mp_iris[0]); cy = float(mp_iris[1])
        r  = abs(float(eye_outer[0])-float(eye_inner[0]))/4.0
        return cx, cy, max(r, 0.005)

    roi = gray[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    # ── Step 1: 形態学的侵食マスク生成 ──────────────────────────────
    # Otsu 二値化 (暗い瞳孔/虹彩を白として取得)
    _, bw = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 形態学的侵食: 眼鏡フレームなど細い構造を除去しつつ虹彩中心部を保持
    ks = max(3, int(min(rw,rh)*0.12) | 1)   # 奇数カーネル
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    eroded = cv2.erode(bw, kernel, iterations=1)

    # ── Step 2: 外接楕円を「虹彩探索領域」として生成 ────────────────
    # (除去ではなく生成 → JP 6757949 の「絞り込む」構成要件を回避)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(eroded, 8, cv2.CV_32S)
    area_min = max(4,  int(rw*rh*0.004))
    area_max = int(rw*rh*0.65)
    best_lbl = -1; best_area = -1
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_min <= area <= area_max and area > best_area:
            best_area = area; best_lbl = lbl

    if best_lbl >= 0:
        seed_x = float(centroids[best_lbl][0])
        seed_y = float(centroids[best_lbl][1])
        # 外接楕円の長軸半径をStarburstの探索上限に使う
        pts_mask = np.where(labels == best_lbl)
        if len(pts_mask[0]) >= 5:
            contour_pts = np.column_stack([pts_mask[1], pts_mask[0]]).astype(np.float32)
            try:
                (ex,ey),(ea,eb),eangle = cv2.fitEllipse(contour_pts)
                starburst_rmax = max(starburst_rmin+2, int(max(ea,eb)/2 * 1.3))
                seed_x, seed_y = ex, ey
            except cv2.error:
                pass
    else:
        # フォールバック: 輝度最小点
        _, _, min_loc, _ = cv2.minMaxLoc(roi)
        seed_x, seed_y = float(min_loc[0]), float(min_loc[1])

    # ── Step 3: Starburst で虹彩境界半径を精密化 ─────────────────────
    r_min_px = max(starburst_rmin, 2)
    r_max_px = min(starburst_rmax, min(rw, rh)//2)
    iris_r_px = _starburst_iris_radius(roi, seed_x, seed_y, r_min_px, r_max_px)

    # 画像全体座標
    iris_cx_img = float(x1 + seed_x)
    iris_cy_img = float(y1 + seed_y)

    # ── Step 4: MP 虹彩中心との乖離ガード ────────────────────────────
    mp_cx_img = float(mp_iris[0]*w_img); mp_cy_img = float(mp_iris[1]*h_img)
    dist = math.hypot(iris_cx_img-mp_cx_img, iris_cy_img-mp_cy_img)
    if dist > iris_r_px * 2.2:
        t = min(1.0, dist/(iris_r_px*3.5+1e-9))
        iris_cx_img = (1-t)*iris_cx_img + t*mp_cx_img
        iris_cy_img = (1-t)*iris_cy_img + t*mp_cy_img

    return iris_cx_img/w_img, iris_cy_img/h_img, max(iris_r_px/w_img, 0.003)


# ──────────────────────────────────────────────────────────────────────
# 眼球球モデルによる瞳方向推定 (eyetrack.pas-ta.io / ver5 球モデル)
# ──────────────────────────────────────────────────────────────────────
def iris_sphere_gaze(iris_cx: float, iris_cy: float,
                     socket_pts_3d: np.ndarray,
                     R_iris_2d: float,
                     R_head: np.ndarray,
                     ) -> tuple[float, float, dict] | None:
    """
    眼球球モデルによる頭部局所系ヨー/ピッチ角推定。

    原理:
      眼球は球 (半径 R_eye ≈ 1.98×R_iris) であり、虹彩中心はその球面上にある。
      虹彩の2D座標 (x,y) から球面拘束で z を導き、
      視線ベクトル = normalize(iris_3D - C_eye) を求める。
      R_head^T で頭部回転を取り除き、純粋な眼球回転角を得る。

    JP 2021-81788 回避ポイント:
      目尻・目頭間の距離比 D1/D2 を一切使わない。
      球面幾何学による「角度の直接計算」であり、
      「比率に基づいて瞳方向を推定する」という構成要件を回避する。

    Returns: (yaw_deg, pitch_deg, debug_dict) または None (球外)
    """
    R_eye = R_iris_2d * 1.98   # 解剖学的比率 ≈ 11.7mm / 5.9mm

    # 眼球中心: 眼窩ランドマーク (目尻・目頭) の 3D 平均 - 顔法線 × 0.65×R_eye
    socket_3d   = socket_pts_3d.mean(axis=0)
    face_outward = R_head[:, 2]   # 顔の外向き法線 (カメラ方向)
    C_eye = socket_3d - face_outward * (R_eye * 0.65)

    dx = iris_cx - C_eye[0]
    dy = iris_cy - C_eye[1]
    r_lat_sq = dx*dx + dy*dy

    if r_lat_sq >= R_eye*R_eye*0.98:
        return None   # 極端な偏心 / 遮蔽 → フォールバックへ

    # 球面拘束で z を導出 (虹彩はカメラ側 = 最大 z)
    dz = +math.sqrt(R_eye*R_eye - r_lat_sq)

    # カメラ座標 → 頭部局所座標
    gaze_cam   = np.array([dx, dy, dz], dtype=np.float64)
    gaze_cam  /= np.linalg.norm(gaze_cam)
    gaze_local = R_head.T @ gaze_cam

    yaw_deg   = math.degrees(math.atan2(gaze_local[0], gaze_local[2]))
    pitch_deg = math.degrees(math.atan2(
        gaze_local[1], math.sqrt(gaze_local[0]**2 + gaze_local[2]**2)))

    return yaw_deg, pitch_deg, {
        'model': 'S', 'C_eye': C_eye.copy(), 'R_eye': R_eye,
        'dx': dx, 'dy': dy, 'dz': dz,
        'gaze_cam': gaze_cam.copy(), 'gaze_local': gaze_local.copy(),
        'yaw': yaw_deg, 'pitch': pitch_deg,
    }


# ──────────────────────────────────────────────────────────────────────
# vEAR 垂直視線成分 (Vertical EAR ベース)
# ──────────────────────────────────────────────────────────────────────
def compute_vear_pitch(iris_cy: float,
                        top1_y: float, top2_y: float,
                        bot1_y: float, bot2_y: float,
                        base_ratio: float = 0.45) -> float:
    """
    vEAR (Vertical EAR) ベースの垂直方向瞳位置推定。

    EAR 先行技術 (Soukupová & Čech 2016) の縦方向拡張版。
    上瞼・下瞼それぞれ 2 点の平均距離を使うことで、
    JP 2021-81788 の単一点 D3/D4 比率とは構成が異なる。

    d_top = (|iris_cy - top1_y| + |iris_cy - top2_y|) / 2   (上瞼 2 点平均距離)
    d_bot = (|iris_cy - bot1_y| + |iris_cy - bot2_y|) / 2   (下瞼 2 点平均距離)
    eye_h = d_top + d_bot  (縦幅)
    γ     = d_top / eye_h  (上側比率)

    γ < base_ratio → 瞳が上寄り → 正
    γ > base_ratio → 瞳が下寄り → 負

    Returns: vear_v ∈ [-50, +50] (上が正)
    """
    d_top = (abs(iris_cy - top1_y) + abs(iris_cy - top2_y)) / 2.0
    d_bot = (abs(iris_cy - bot1_y) + abs(iris_cy - bot2_y)) / 2.0
    eye_h = d_top + d_bot + 1e-9
    gamma = d_top / eye_h
    vear_v = (base_ratio - gamma) * 100.0
    return float(np.clip(vear_v, -50, 50))


# ──────────────────────────────────────────────────────────────────────
# GazeEstimatorV7 — メイン推定器
# ──────────────────────────────────────────────────────────────────────
class GazeDebugInfo:
    __slots__ = [
        'head_yaw', 'head_pitch', 'head_roll',
        'sphere_yaw_l', 'sphere_pitch_l',
        'sphere_yaw_r', 'sphere_pitch_r',
        'sphere_dbg_l', 'sphere_dbg_r',
        'vear_v_l', 'vear_v_r',
        'vergence',
        'iris_cx_l', 'iris_cy_l', 'iris_r_l',
        'iris_cx_r', 'iris_cy_r', 'iris_r_r',
        'ear', 'is_blinking',
        'landmarks', 'R_head',
    ]
    def __init__(self, **kw):
        for k,v in kw.items(): setattr(self,k,v)


class GazeEstimatorV7:
    """
    ver7 視線推定器。
    ・眼球球モデルで瞳方向を推定 (eyetrack.pas-ta.io / ver5 球モデル)
    ・形態学侵食マスク+Starburst で虹彩中心を検出
    ・vEAR で垂直補正
    ・R_head ヨー/ピッチを顔向き成分に直接使用
    """
    FEAT_DIM = 14

    def __init__(self, img_w: int, img_h: int,
                 blink_ratio: float = 0.75,
                 mp_scale: float = 1.0,
                 starburst_rmin: int = 4,
                 starburst_rmax: int = 26,
                 sphere_ema: float = 0.45,
                 iris_ema: float = 0.45):

        print("[Loading] mediapipe ...", flush=True)
        import mediapipe as mp

        self.mp_w = max(1, int(img_w*mp_scale)); self.mp_h = max(1, int(img_h*mp_scale))
        self.img_w = self.mp_w; self.img_h = self.mp_h
        self.blink_ratio = blink_ratio
        self.starburst_rmin = starburst_rmin; self.starburst_rmax = starburst_rmax
        self.feat_dim = self.FEAT_DIM

        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.6)

        self._ear_history  = deque(maxlen=60)
        self._R_head_ema   = None

        # 虹彩中心 EMA
        self._iris_l_ema = np.zeros(2, np.float64); self._iris_l_init = False
        self._iris_r_ema = np.zeros(2, np.float64); self._iris_r_init = False
        self._iris_ema_alpha = iris_ema

        # 球モデル EMA (左右独立)
        self._sphere_l_cache = np.zeros(2, np.float64); self._sphere_l_init = False
        self._sphere_r_cache = np.zeros(2, np.float64); self._sphere_r_init = False
        self._sphere_ema = sphere_ema

        print("[Loading] Ready (v7: sphere-model + starburst).", flush=True)

    def reset_head_pose(self):
        self._R_head_ema = None

    # ── EAR ──────────────────────────────────────────────────────────
    def _ear(self, lm):
        def _e6(o,i,t1,t2,b1,b2):
            pts = np.array([[lm[k].x,lm[k].y] for k in [o,i,t1,t2,b1,b2]])
            horiz = np.linalg.norm(pts[0]-pts[1])+1e-9
            return (np.linalg.norm(pts[2]-pts[4])+np.linalg.norm(pts[3]-pts[5]))/(2*horiz)
        return (_e6(EAR_L_OUTER,EAR_L_INNER,EAR_L_TOP1,EAR_L_TOP2,EAR_L_BOT1,EAR_L_BOT2)+
                _e6(EAR_R_OUTER,EAR_R_INNER,EAR_R_TOP1,EAR_R_TOP2,EAR_R_BOT1,EAR_R_BOT2))/2.0

    # ── SVD 顔向き推定 + EMA (既存保持) ──────────────────────────────
    def _estimate_head_pose(self, pts: np.ndarray) -> np.ndarray:
        plane = pts[FACE_PLANE_IDX].astype(np.float64)
        centroid = plane.mean(axis=0)
        _, _, Vt = np.linalg.svd(plane - centroid, full_matrices=False)
        x_ax, y_ax, z_ax = Vt[0].copy(), Vt[1].copy(), Vt[2].copy()

        if self._R_head_ema is not None:
            svd = [Vt[0].copy(), Vt[1].copy(), Vt[2].copy()]
            used = [False]*3; res = [None]*3
            for ci in range(3):
                ref = self._R_head_ema[:,ci]
                bj = max((j for j in range(3) if not used[j]),
                         key=lambda j: abs(float(np.dot(svd[j],ref))))
                used[bj]=True
                res[ci] = svd[bj] if float(np.dot(svd[bj],ref))>0 else -svd[bj]
            x_ax,y_ax,z_ax = res
        else:
            if x_ax[0]<0: x_ax=-x_ax
            if y_ax[1]<0: y_ax=-y_ax
            z_ax = np.cross(x_ax,y_ax); z_ax/=np.linalg.norm(z_ax)+1e-9
            if z_ax[2]<0: z_ax=-z_ax; y_ax=-y_ax

        R_raw = np.column_stack([x_ax,y_ax,z_ax]).astype(np.float64)
        _EMA = 0.4
        if self._R_head_ema is None:
            self._R_head_ema = R_raw.copy()
        else:
            bl = _EMA*R_raw + (1-_EMA)*self._R_head_ema
            U,_,Vt2 = np.linalg.svd(bl); det = np.linalg.det(U@Vt2)
            self._R_head_ema = U @ np.diag([1.,1.,float(det)]) @ Vt2
        return self._R_head_ema

    # ── 顔平面の z 投影 (ソケット点の z 補正) ─────────────────────────
    @staticmethod
    def _project_z_to_face_plane(pts: np.ndarray, centroid: np.ndarray,
                                  z_axis: np.ndarray) -> np.ndarray:
        out = pts.copy()
        denom = max(float(z_axis[2]), 0.1)
        out[:, 2] = centroid[2] - (
            z_axis[0]*(out[:,0]-centroid[0]) + z_axis[1]*(out[:,1]-centroid[1])
        ) / denom
        return out

    # ── メイン処理 ───────────────────────────────────────────────────
    def process(self, frame: np.ndarray):
        small = cv2.resize(frame, (self.mp_w, self.mp_h), interpolation=cv2.INTER_LINEAR)
        gray  = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        res   = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None, False, None

        lm = res.multi_face_landmarks[0].landmark
        all_pts = np.array([[l.x, l.y, l.z] for l in lm], np.float32)

        # 瞬き
        ear = self._ear(lm)
        self._ear_history.append(ear)
        thr = float(np.mean(self._ear_history))*self.blink_ratio if len(self._ear_history)>=30 else 0.18
        is_blinking = ear < thr

        # 顔向き
        R_head = self._estimate_head_pose(all_pts)
        head_yaw   = float(np.degrees(np.arctan2( R_head[0,2], R_head[2,2])))
        head_pitch = float(np.degrees(np.arctan2(-R_head[1,2],
                                       np.sqrt(R_head[0,2]**2+R_head[2,2]**2))))
        head_roll  = float(np.degrees(np.arctan2( R_head[1,0], R_head[0,0])))

        # 顔平面の法線 (z 投影用)
        plane_pts  = all_pts[FACE_PLANE_IDX].astype(np.float64)
        centroid   = plane_pts.mean(axis=0)
        _, _, Vt_p = np.linalg.svd(plane_pts - centroid, full_matrices=False)
        z_axis_fp  = R_head[:, 2]   # EMA 後の顔法線

        # ── 虹彩中心検出 (形態学マスク + Starburst) ──────────────────
        l_outer = all_pts[L_EYE_OUTER, :2]; l_inner = all_pts[L_EYE_INNER, :2]
        l_top1  = all_pts[L_EYE_TOP1,  :2]; l_top2  = all_pts[L_EYE_TOP2,  :2]
        l_bot1  = all_pts[L_EYE_BOT1,  :2]; l_bot2  = all_pts[L_EYE_BOT2,  :2]
        l_mp    = all_pts[L_IRIS_CENTER,:2]

        r_outer = all_pts[R_EYE_OUTER, :2]; r_inner = all_pts[R_EYE_INNER, :2]
        r_top1  = all_pts[R_EYE_TOP1,  :2]; r_top2  = all_pts[R_EYE_TOP2,  :2]
        r_bot1  = all_pts[R_EYE_BOT1,  :2]; r_bot2  = all_pts[R_EYE_BOT2,  :2]
        r_mp    = all_pts[R_IRIS_CENTER,:2]

        # 上下瞼の中間点をまぶた位置として使う
        l_top_avg = (l_top1 + l_top2) / 2.0
        l_bot_avg = (l_bot1 + l_bot2) / 2.0
        r_top_avg = (r_top1 + r_top2) / 2.0
        r_bot_avg = (r_bot1 + r_bot2) / 2.0

        l_cx, l_cy, l_r = detect_iris_center_morpho(
            gray, l_outer, l_inner, l_top_avg, l_bot_avg, l_mp,
            self.starburst_rmin, self.starburst_rmax)
        r_cx, r_cy, r_r = detect_iris_center_morpho(
            gray, r_outer, r_inner, r_top_avg, r_bot_avg, r_mp,
            self.starburst_rmin, self.starburst_rmax)

        # 虹彩中心 EMA
        _ia = self._iris_ema_alpha
        if not self._iris_l_init:
            self._iris_l_ema[:] = [l_cx,l_cy]; self._iris_l_init = True
        else:
            self._iris_l_ema = _ia*np.array([l_cx,l_cy])+(1-_ia)*self._iris_l_ema
        l_cx,l_cy = float(self._iris_l_ema[0]), float(self._iris_l_ema[1])

        if not self._iris_r_init:
            self._iris_r_ema[:] = [r_cx,r_cy]; self._iris_r_init = True
        else:
            self._iris_r_ema = _ia*np.array([r_cx,r_cy])+(1-_ia)*self._iris_r_ema
        r_cx,r_cy = float(self._iris_r_ema[0]), float(self._iris_r_ema[1])

        # ── 眼球球モデルで眼球回転角を推定 ───────────────────────────
        # ソケット (目尻・目頭) の 3D 座標を顔平面に z 投影して精度向上
        sock_l_3d = self._project_z_to_face_plane(
            all_pts[L_SOCKET_IDX].astype(np.float64), centroid, z_axis_fp)
        sock_r_3d = self._project_z_to_face_plane(
            all_pts[R_SOCKET_IDX].astype(np.float64), centroid, z_axis_fp)

        sphere_l = iris_sphere_gaze(l_cx, l_cy, sock_l_3d, l_r, R_head)
        sphere_r = iris_sphere_gaze(r_cx, r_cy, sock_r_3d, r_r, R_head)

        # arcsin フォールバック (球外 = 極端な偏心時)
        def arcsin_fallback(iris_x, c_outer_x, c_inner_x, iris_y, top_y, bot_y):
            eye_w = abs(c_outer_x - c_inner_x) + 1e-9
            eye_h = abs(bot_y - top_y) + 1e-9
            dx_n  = (iris_x - (c_outer_x+c_inner_x)/2) / eye_w
            dy_n  = (iris_y - (top_y+bot_y)/2) / eye_h
            yaw   = math.degrees(math.asin(max(-0.97, min(0.97, dx_n*3.5))))
            pitch = math.degrees(math.asin(max(-0.97, min(0.97, dy_n*3.0))))
            return yaw, pitch

        _sa = self._sphere_ema
        if sphere_l is not None:
            s_yaw_l, s_pitch_l, sdbg_l = sphere_l
            raw_l = np.array([s_yaw_l, s_pitch_l], np.float64)
            if not self._sphere_l_init:
                self._sphere_l_cache[:] = raw_l; self._sphere_l_init = True
            self._sphere_l_cache = _sa*raw_l + (1-_sa)*self._sphere_l_cache
            yaw_l, pitch_l = float(self._sphere_l_cache[0]), float(self._sphere_l_cache[1])
            sdbg_l['yaw'] = yaw_l; sdbg_l['pitch'] = pitch_l
        else:
            yaw_l, pitch_l = arcsin_fallback(
                l_cx, float(l_outer[0]), float(l_inner[0]),
                l_cy, float(l_top_avg[1]), float(l_bot_avg[1]))
            sdbg_l = {'model':'A','yaw':yaw_l,'pitch':pitch_l}

        if sphere_r is not None:
            s_yaw_r, s_pitch_r, sdbg_r = sphere_r
            raw_r = np.array([s_yaw_r, s_pitch_r], np.float64)
            if not self._sphere_r_init:
                self._sphere_r_cache[:] = raw_r; self._sphere_r_init = True
            self._sphere_r_cache = _sa*raw_r + (1-_sa)*self._sphere_r_cache
            yaw_r, pitch_r = float(self._sphere_r_cache[0]), float(self._sphere_r_cache[1])
            sdbg_r['yaw'] = yaw_r; sdbg_r['pitch'] = pitch_r
        else:
            yaw_r, pitch_r = arcsin_fallback(
                r_cx, float(r_outer[0]), float(r_inner[0]),
                r_cy, float(r_top_avg[1]), float(r_bot_avg[1]))
            sdbg_r = {'model':'A','yaw':yaw_r,'pitch':pitch_r}

        # 輻輳 (vergence): 両眼のヨー差, 近距離視標で大きくなる
        vergence = yaw_l + yaw_r

        # ── vEAR 垂直成分 (複数点 EAR ベース) ────────────────────────
        vear_v_l = compute_vear_pitch(l_cy,
                                       float(l_top1[1]), float(l_top2[1]),
                                       float(l_bot1[1]), float(l_bot2[1]))
        vear_v_r = compute_vear_pitch(r_cy,
                                       float(r_top1[1]), float(r_top2[1]),
                                       float(r_bot1[1]), float(r_bot2[1]))

        # 頭部サイズ・位置
        head_size = float(np.linalg.norm(all_pts[L_EYE_OUTER,:2]-all_pts[R_EYE_OUTER,:2]))
        eye_center = (all_pts[L_EYE_OUTER,:2]+all_pts[R_EYE_OUTER,:2])*0.5
        head_x = float(eye_center[0])

        # 虹彩中心を頭部局所正規化座標に変換 (視差・視距離補正特徴)
        iris_vec_l = R_head.T @ np.array([l_cx - eye_center[0],
                                           l_cy - eye_center[1], 0.0])

        # ── 特徴量ベクトル 14 次元 ──────────────────────────────────
        features = np.array([
            yaw_l,   pitch_l,   # [0,1]  左目球モデル眼球回転角
            yaw_r,   pitch_r,   # [2,3]  右目球モデル眼球回転角
            vergence, (vear_v_l+vear_v_r)*0.5,  # [4,5] 輻輳 / vEAR垂直
            head_yaw, head_pitch,  # [6,7]  顔向き (R_head 直接)
            head_roll,             # [8]    顔ロール
            head_size,             # [9]    両眼間距離
            head_x,                # [10]   顔水平位置
            l_r,                   # [11]   左虹彩半径
            float(iris_vec_l[0]), float(iris_vec_l[1]),  # [12,13] 局所虹彩座標
        ], dtype=np.float64)

        dbg = GazeDebugInfo(
            head_yaw=head_yaw, head_pitch=head_pitch, head_roll=head_roll,
            sphere_yaw_l=yaw_l, sphere_pitch_l=pitch_l,
            sphere_yaw_r=yaw_r, sphere_pitch_r=pitch_r,
            sphere_dbg_l=sdbg_l, sphere_dbg_r=sdbg_r,
            vear_v_l=vear_v_l, vear_v_r=vear_v_r,
            vergence=vergence,
            iris_cx_l=l_cx, iris_cy_l=l_cy, iris_r_l=l_r,
            iris_cx_r=r_cx, iris_cy_r=r_cy, iris_r_r=r_r,
            ear=ear, is_blinking=is_blinking,
            landmarks=lm, R_head=R_head,
        )
        return features, is_blinking, dbg


# ──────────────────────────────────────────────────────────────────────
# GazeCalibrator (Ridge+Poly2)
# ──────────────────────────────────────────────────────────────────────
class GazeCalibrator:
    def __init__(self, outlier_mad_k=2.5, eval_models=False):
        self._outlier_k=outlier_mad_k; self.eval_models=eval_models
        self.model=None; self._out_corrector=None
        self.best_model_name=""; self.is_calibrated=False
        self._n_features=None; self.calib_features=None; self.calib_targets=None

    def _reject_outliers(self, X, y, phases=None):
        X_out,y_out,dropped=[],[],0; k=self._outlier_k
        feat_sl = slice(0,2)
        for tgt in np.unique(y, axis=0):
            mask_t = np.all(y==tgt, axis=1)
            pgroups = np.unique(phases[mask_t]) if phases is not None else [None]
            for ph in pgroups:
                mask = mask_t&(phases==ph) if ph is not None else mask_t
                Xi,yi = X[mask],y[mask]
                if len(Xi)<=4: X_out.append(Xi);y_out.append(yi);continue
                sub=Xi[:,feat_sl].astype(np.float64); med=np.median(sub,axis=0)
                dist=np.linalg.norm(sub-med,axis=1)
                mad=np.median(np.abs(dist-np.median(dist)))+1e-9
                good=dist<=(np.median(dist)+k*mad*1.4826)
                dropped+=int(np.sum(~good))
                X_out.append(Xi[good]);y_out.append(yi[good])
        return np.vstack(X_out),np.vstack(y_out),dropped

    def fit(self, features, targets_px, phases=None):
        from sklearn.preprocessing import StandardScaler,PolynomialFeatures
        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import LinearRegression,Ridge
        X=np.array(features,np.float64); y=np.array(targets_px,np.float64)
        pa=np.array(phases,np.int32) if phases is not None else None
        self._n_features=X.shape[1]
        Xc,yc,dropped=self._reject_outliers(X,y,pa)
        print(f"\n[Calib] Outlier: {dropped} dropped ({len(Xc)}/{len(X)} kept)")
        if len(Xc)<50: print("  WARNING: few samples — using all"); Xc,yc=X,y
        if self.eval_models:
            from sklearn.model_selection import train_test_split
            from sklearn.neural_network import MLPRegressor
            Xtr,Xte,ytr,yte=train_test_split(Xc,yc,test_size=0.2,random_state=42)
            cands={
                "Ridge":make_pipeline(StandardScaler(),Ridge(alpha=1.0)),
                "Ridge+Poly2":make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),Ridge(alpha=1.0)),
                "Ridge+Poly2(10)":make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),Ridge(alpha=10.0)),
                "MLP":make_pipeline(StandardScaler(),MLPRegressor((128,64),max_iter=2000,early_stopping=True,random_state=42)),
            }
            print(f"=== Model Eval (train={len(Xtr)} test={len(Xte)}) ===")
            best_name,best_err,best_pipe="",1e9,None
            for name,pipe in cands.items():
                t0=time.time(); pipe.fit(Xtr,ytr)
                err=float(np.mean(np.linalg.norm(pipe.predict(Xte)-yte,axis=1)))
                print(f"  {name:<18}: {err:5.1f}px ({time.time()-t0:.2f}s)")
                if err<best_err: best_err=err;best_name=name;best_pipe=pipe
            print(f"  Winner: {best_name} — retraining on all clean data…")
            best_pipe.fit(Xc,yc); self.model=best_pipe; self.best_model_name=best_name
        else:
            pipe=make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False),Ridge(alpha=1.0))
            pipe.fit(Xc,yc); self.model=pipe; self.best_model_name="Ridge+Poly2(α=1)"
            print(f"\n[Calib] {self.best_model_name} dim={self._n_features} n={len(Xc)}")
        pred_all=self.model.predict(Xc)
        rmse=np.sqrt(np.mean((pred_all-yc)**2,axis=0))
        print(f"  Train RMSE x={rmse[0]:.1f}px y={rmse[1]:.1f}px diag={np.hypot(*rmse):.1f}px")
        ut=np.unique(yc,axis=0); ap,at=[],[]
        for t in ut:
            m=np.all(yc==t,axis=1)
            ap.append(self.model.predict(Xc[m]).mean(axis=0)); at.append(t)
        self._out_corrector=LinearRegression().fit(np.array(ap),np.array(at))
        corrected=self._out_corrector.predict(pred_all)
        rmse_c=np.sqrt(np.mean((corrected-yc)**2,axis=0))
        print(f"  Post-corr RMSE x={rmse_c[0]:.1f}px y={rmse_c[1]:.1f}px diag={np.hypot(*rmse_c):.1f}px")
        self.calib_features=Xc; self.calib_targets=yc; self.is_calibrated=True

    def predict(self, feat):
        if not self.is_calibrated: return None
        raw=self.model.predict(np.array(feat,np.float64).reshape(1,-1))
        return self._out_corrector.predict(raw)[0] if self._out_corrector else raw[0]

    def per_point_accuracy(self):
        if not self.is_calibrated: return []
        res=[]
        for t in np.unique(self.calib_targets,axis=0):
            m=np.all(self.calib_targets==t,axis=1)
            rm=self.model.predict(self.calib_features[m]).mean(axis=0).reshape(1,-1)
            p=self._out_corrector.predict(rm)[0] if self._out_corrector else rm[0]
            res.append((t[0],t[1],p[0],p[1],float(np.linalg.norm(p-t))))
        return res

    def save(self, path, reliability=None):
        import joblib
        joblib.dump({"model":self.model,"out_corrector":self._out_corrector,
                     "best_model_name":self.best_model_name,"n_features":self._n_features,
                     "reliability":reliability.norm_params() if reliability else None},path)
        print(f"[Calib] Saved → {path}")

    @classmethod
    def load(cls, path):
        import joblib
        d=joblib.load(path); obj=cls()
        obj.model=d["model"]; obj._out_corrector=d.get("out_corrector")
        obj.best_model_name=d["best_model_name"]; obj._n_features=d["n_features"]
        obj._reliability_params=d.get("reliability"); obj.is_calibrated=True
        print(f"[Calib] Loaded ← {path} (model:{obj.best_model_name} dim:{obj._n_features})")
        return obj


# ──────────────────────────────────────────────────────────────────────
# Calibration Grid
# ──────────────────────────────────────────────────────────────────────
def build_calibration_grid(W,H,rows=3,cols=3,margin_x=0.05,margin_y=0.05,
                            top_offset_px=0,order="serpentine",edge_focus=False):
    mx=int(W*margin_x); my=int(H*margin_y)+top_offset_px; my_bot=int(H*margin_y)
    gw=W-2*mx; gh=H-my-my_bot
    def _pos(n,orig,span):
        t=((1-np.cos(np.linspace(0,np.pi,n)))/2 if edge_focus and n>2 else np.linspace(0,1,n))
        return [orig+int(v*span) for v in t]
    xs=_pos(cols,mx,gw); ys=_pos(rows,my,gh)
    pts=[]
    for ri,yv in enumerate(ys):
        row=[(xv,yv) for xv in xs]
        if order=="serpentine" and ri%2==1: row=row[::-1]
        pts.extend(row)
    return pts


# ──────────────────────────────────────────────────────────────────────
# wait_for_pose / pulse_and_capture_gated / run_multi_pose_calibration
# ──────────────────────────────────────────────────────────────────────
def wait_for_pose(est, cam, W, H, phase, win_name, stable_dur=2.0):
    ylo,yhi=phase_yaw_range(phase); plo,phi=phase_pitch_range(phase)
    in_since=None
    print(f"\n[POSE GATE] {phase['name']}  yaw∈[{ylo:.0f},{yhi:.0f}]° pitch∈[{plo:.0f},{phi:.0f}]°")
    while True:
        frame=cam.read()
        if frame is None: continue
        _,_,dbg=est.process(frame); now=time.time()
        canvas=np.zeros((H,W,3),np.uint8)
        if dbg is not None:
            yaw=dbg.head_yaw; pitch=dbg.head_pitch
            in_zone=(ylo<=yaw<=yhi and plo<=pitch<=phi)
            if in_zone:
                if in_since is None: in_since=now
                el=now-in_since
                if el>=stable_dur: return True
                t=el/stable_dur; ease=t*t*(3-2*t); ang=int(360*ease)
                cv2.ellipse(canvas,(W//2,H//2-60),(60,60),0,-90,-90+ang,phase["color"],6)
                cv2.putText(canvas,f"{stable_dur-el:.1f}s",(W//2-28,H//2-48),
                            cv2.FONT_HERSHEY_SIMPLEX,1.0,phase["color"],2)
            else: in_since=None
            draw_pose_bars(canvas,yaw,pitch,phase)
            draw_head_pose_hud(canvas,yaw,pitch,cx=W//2,cy=H//2+80,radius=70,
                               phase=phase,in_gate=in_zone)
            status="[OK] IN ZONE  hold still" if in_zone else "< adjust head pose >"
            cv2.putText(canvas,status,(W//2-160,H//2-120),
                        cv2.FONT_HERSHEY_SIMPLEX,0.85,phase["color"] if in_zone else (180,180,180),2)
        else:
            in_since=None
            cv2.putText(canvas,"Face not detected",(W//2-180,H//2),cv2.FONT_HERSHEY_SIMPLEX,1.4,(50,50,255),3)
        put_text_ja(canvas,f"Phase: {phase['label_ja']}  ({phase['name']})",(W//2-200,32),32,phase["color"])
        put_text_ja(canvas,phase["instruction_ja"],(W//2-280,88),26,(220,220,220))
        cv2.putText(canvas,phase["instruction_en"],(W//2-240,148),cv2.FONT_HERSHEY_SIMPLEX,0.75,(160,160,160),1)
        cv2.imshow(win_name,canvas)
        if cv2.waitKey(1)&0xFF==27: return False


def _draw_top_bar(canvas,W,bar_h,ci,total,instr,phase,pidx,n_phases,collecting=False):
    cv2.rectangle(canvas,(0,0),(W,bar_h),(18,18,18),-1)
    fill=int((ci/total)*(W-40)); col=phase["color"] if collecting else tuple(c//2 for c in phase["color"])
    cv2.rectangle(canvas,(20,bar_h-18),(20+fill,bar_h-6),col,-1)
    cv2.rectangle(canvas,(20,bar_h-18),(W-20,bar_h-6),(70,70,70),1)
    for pi in range(n_phases):
        c=CALIB_PHASES[pi]["color"]
        cv2.circle(canvas,(W-160+pi*22,18),7,c if pi<=pidx else (40,40,40),-1 if pi<=pidx else 1)
    put_text_ja(canvas,instr,(20,bar_h-38),18,(220,220,220))
    counter=f"{ci+1}/{total}"
    (tw,_),_=cv2.getTextSize(counter,cv2.FONT_HERSHEY_SIMPLEX,0.65,1)
    cv2.putText(canvas,counter,(W-tw-180,bar_h-24),cv2.FONT_HERSHEY_SIMPLEX,0.65,(160,220,255),1)


def pulse_and_capture_gated(est,cam,pts,W,H,phase,
                              pulse_secs=0.8,capture_secs=1.5,top_bar_px=56,
                              win_name="Calibration",phase_idx=0,n_phases=5,
                              min_frames=8,reliability=None):
    ylo,yhi=phase_yaw_range(phase); plo,phi=phase_pitch_range(phase)
    feats,targs=[],[]; total=len(pts); instr=f"{phase['label_ja']}: {phase['instruction_ja']}"
    for i,(x,y) in enumerate(pts):
        for attempt in range(3):
            # pulse
            ps=time.time()
            while True:
                dt=time.time()-ps
                if dt>pulse_secs: break
                frame=cam.read()
                if frame is None: continue
                canvas=np.zeros((H,W,3),np.uint8)
                _,_,dbg=est.process(frame)
                if dbg:
                    in_g=(ylo<=dbg.head_yaw<=yhi and plo<=dbg.head_pitch<=phi)
                    draw_head_pose_hud(canvas,dbg.head_yaw,dbg.head_pitch,phase=phase,in_gate=in_g)
                    draw_pose_bars(canvas,dbg.head_yaw,dbg.head_pitch,phase)
                r_=12+int(12*abs(np.sin(np.pi*dt/0.5)))
                cv2.circle(canvas,(x,y),r_,phase["color"],-1)
                _draw_top_bar(canvas,W,top_bar_px,i,total,instr,phase,phase_idx,n_phases,False)
                cv2.imshow(win_name,canvas)
                if cv2.waitKey(1)&0xFF==27: return None
            # capture
            cs=time.time(); pf=[]
            while True:
                dt=time.time()-cs
                if dt>capture_secs: break
                frame=cam.read()
                if frame is None: continue
                canvas=np.zeros((H,W,3),np.uint8)
                feat,blink,dbg=est.process(frame); in_gate=False
                if dbg:
                    in_gate=(ylo<=dbg.head_yaw<=yhi and plo<=dbg.head_pitch<=phi)
                    draw_head_pose_hud(canvas,dbg.head_yaw,dbg.head_pitch,phase=phase,in_gate=in_gate)
                    draw_pose_bars(canvas,dbg.head_yaw,dbg.head_pitch,phase)
                cv2.circle(canvas,(x,y),18,phase["color"],-1)
                ease=(dt/capture_secs)**2*(3-2*(dt/capture_secs))
                cv2.ellipse(canvas,(x,y),(36,36),0,-90,-90+int(360*(1-ease)),(255,255,255),3)
                if not in_gate and dbg:
                    cv2.putText(canvas,"HEAD POSE OUT OF RANGE",(W//2-220,y-50 if y>80 else y+60),
                                cv2.FONT_HERSHEY_SIMPLEX,0.8,(50,50,255),2)
                if feat is not None and not blink and in_gate:
                    pf.append(feat)
                    if reliability and dbg:
                        reliability.add_calibration_sample(dbg.sphere_yaw_l,dbg.sphere_pitch_l)
                cv2.putText(canvas,f"{len(pf)}f",(x+44,y+50 if y<H-60 else y-30),
                            cv2.FONT_HERSHEY_SIMPLEX,0.55,(180,180,180),1)
                _draw_top_bar(canvas,W,top_bar_px,i,total,instr,phase,phase_idx,n_phases,True)
                cv2.imshow(win_name,canvas)
                if cv2.waitKey(1)&0xFF==27: return None
            if len(pf)>=min_frames:
                feats.extend(pf); targs.extend([[x,y]]*len(pf))
                print(f"  [{phase['name']}] Pt {i+1:2d}/{total}: ({x},{y}) {len(pf)}f (attempt {attempt+1})")
                break
            else:
                print(f"  [{phase['name']}] Pt {i+1}/{total}: {len(pf)} frames (need {min_frames}), retry...")
                rc=np.zeros((H,W,3),np.uint8)
                cv2.putText(rc,"Too few frames — adjust pose and retry",(W//2-340,H//2),
                            cv2.FONT_HERSHEY_SIMPLEX,0.9,(50,50,255),2)
                cv2.imshow(win_name,rc); cv2.waitKey(1000)
    return feats,targs


def run_multi_pose_calibration(est,cam,calib,W,H,win_name,rows=3,cols=3,
                                margin=0.05,pulse_secs=0.8,capture_secs=1.5,
                                top_bar_px=56,min_frames=8,edge_focus=False,reliability=None):
    pts=build_calibration_grid(W,H,rows=rows,cols=cols,margin_x=margin,margin_y=margin,
                                top_offset_px=top_bar_px,edge_focus=edge_focus)
    print(f"\n=== Multi-Pose Calibration v7 (sphere-model) ===")
    print(f"  Grid: {rows}×{cols}={len(pts)} pts/pose  Phases:{len(CALIB_PHASES)}  Feat:{est.feat_dim}D")
    all_feats,all_targs,all_phases=[],[],[]
    for pidx,phase in enumerate(CALIB_PHASES):
        print(f"\n--- Phase {pidx+1}/{len(CALIB_PHASES)}: {phase['name']} ---")
        if not wait_for_pose(est,cam,W,H,phase,win_name): return False
        ready=np.zeros((H,W,3),np.uint8)
        put_text_ja(ready,f"{phase['label_ja']}  キャリブレーション開始！",(W//2-300,H//2-28),32,phase["color"])
        cv2.imshow(win_name,ready); cv2.waitKey(600)
        result=pulse_and_capture_gated(est,cam,pts,W,H,phase,pulse_secs=pulse_secs,
                                        capture_secs=capture_secs,top_bar_px=top_bar_px,
                                        win_name=win_name,phase_idx=pidx,n_phases=len(CALIB_PHASES),
                                        min_frames=min_frames,reliability=reliability)
        if result is None: return False
        feats,targs=result
        all_feats.extend(feats); all_targs.extend(targs); all_phases.extend([pidx]*len(feats))
        print(f"  Phase {pidx+1} done: {len(feats)} frames")
    n=len(all_feats)
    print(f"\n=== Training ===  total={n} dim={len(all_feats[0])}")
    if n<30: print("  ERROR: Too few samples."); return False
    if reliability: reliability.finalize_normalization()
    tc=np.zeros((H,W,3),np.uint8)
    cv2.putText(tc,f"Training...  {n} samples",(W//2-250,H//2),cv2.FONT_HERSHEY_SIMPLEX,1.0,(255,255,255),2)
    cv2.imshow(win_name,tc); cv2.waitKey(1)
    calib.fit(all_feats,all_targs,all_phases)
    return True


def show_calibration_accuracy(calib,W,H,win_name,duration=3.0):
    data=calib.per_point_accuracy()
    if not data: return
    canvas=np.zeros((H,W,3),np.uint8); te=0.0
    for tx,ty,px_,py_,err in data:
        te+=err; col=(0,220,80) if err<60 else (50,50,255)
        cv2.circle(canvas,(int(tx),int(ty)),14,(180,180,180),2)
        cv2.circle(canvas,(int(px_),int(py_)),8,col,-1)
        cv2.line(canvas,(int(tx),int(ty)),(int(px_),int(py_)),col,1)
        cv2.putText(canvas,f"{err:.0f}px",(int(px_)+10,int(py_)-6),cv2.FONT_HERSHEY_SIMPLEX,0.42,col,1)
    cv2.putText(canvas,f"Mean err: {te/max(len(data),1):.1f}px   circle=target  dot=pred",
                (20,40),cv2.FONT_HERSHEY_SIMPLEX,0.7,(200,200,200),1)
    cv2.putText(canvas,"Starting tracking...",(20,75),cv2.FONT_HERSHEY_SIMPLEX,0.65,(100,220,100),1)
    t0=time.time()
    while time.time()-t0<duration:
        cv2.imshow(win_name,canvas)
        if cv2.waitKey(30)&0xFF==27: break


# ──────────────────────────────────────────────────────────────────────
# デバッグオーバーレイ
# ──────────────────────────────────────────────────────────────────────
def draw_iris_and_sphere(frame, dbg, flipped=True):
    """虹彩円 + 球モデル視線矢印を描画。"""
    if dbg is None: return
    h,w=frame.shape[:2]
    for (cx,cy,r_norm,sdbg),col in [
        ((dbg.iris_cx_l,dbg.iris_cy_l,dbg.iris_r_l,dbg.sphere_dbg_l),(0,255,255)),
        ((dbg.iris_cx_r,dbg.iris_cy_r,dbg.iris_r_r,dbg.sphere_dbg_r),(0,200,255)),
    ]:
        px_cx=int((1-cx)*w) if flipped else int(cx*w)
        px_cy=int(cy*h); px_r=max(2,int(r_norm*w))
        cv2.circle(frame,(px_cx,px_cy),px_r,col,1,cv2.LINE_AA)
        cv2.circle(frame,(px_cx,px_cy),3,col,-1,cv2.LINE_AA)
        if sdbg and sdbg.get('model')=='S' and 'gaze_local' in sdbg:
            gl=sdbg['gaze_local']; ray=60
            ex=px_cx+int(-gl[0]*ray); ey=px_cy+int(gl[1]*ray)
            cv2.arrowedLine(frame,(px_cx,px_cy),(ex,ey),(200,80,255),2,cv2.LINE_AA,tipLength=0.3)
        model=sdbg.get('model','?') if sdbg else '?'
        yaw=sdbg.get('yaw',0) if sdbg else 0
        pitch=sdbg.get('pitch',0) if sdbg else 0
        cv2.putText(frame,f"{model} y={yaw:+.1f} p={pitch:+.1f}",
                    (px_cx-40,px_cy-px_r-6),cv2.FONT_HERSHEY_SIMPLEX,0.38,col,1,cv2.LINE_AA)


def _draw_debug_overlay(frame, dbg, fx, fy, feat, r=0.5):
    h,w=frame.shape[:2]; pw=420
    ov=frame.copy(); cv2.rectangle(ov,(0,0),(pw,350),(10,10,10),-1)
    cv2.addWeighted(ov,0.6,frame,0.4,0,frame)
    def put(txt,row,col=(220,220,220)):
        cv2.putText(frame,txt,(10,24+row*24),cv2.FONT_HERSHEY_SIMPLEX,0.50,col,1,cv2.LINE_AA)
    yok=abs(dbg.head_yaw)<45; pok=abs(dbg.head_pitch)<45
    put(f"HEAD   yaw={dbg.head_yaw:+6.1f} pitch={dbg.head_pitch:+6.1f} roll={dbg.head_roll:+5.1f}",
        0,(100,255,100) if yok and pok else (80,80,255))
    put(f"SPHERE L  yaw={dbg.sphere_yaw_l:+6.1f} pitch={dbg.sphere_pitch_l:+6.1f}  [{dbg.sphere_dbg_l.get('model','?')}]",
        1,(0,255,200))
    put(f"SPHERE R  yaw={dbg.sphere_yaw_r:+6.1f} pitch={dbg.sphere_pitch_r:+6.1f}  [{dbg.sphere_dbg_r.get('model','?')}]",
        2,(0,200,255))
    put(f"vEAR   L={dbg.vear_v_l:+6.1f}  R={dbg.vear_v_r:+6.1f}  vergence={dbg.vergence:+5.1f}",
        3,(255,200,80))
    put(f"IRIS   L r={dbg.iris_r_l:.4f}  R r={dbg.iris_r_r:.4f}",4,(160,160,160))
    put(f"SCREEN x={fx:+6.3f}  y={fy:+6.3f}",5,(200,200,100))
    blink="BLINK" if dbg.is_blinking else "open"
    put(f"EAR    {dbg.ear:.3f}  {blink}",6,(80,80,255) if dbg.is_blinking else (180,180,180))
    rcol=(0,int(255*r),int(255*(1-r)))
    put(f"RELY   r={r:5.3f}",7,rcol)
    # 視線矢印
    for (cx,cy,yaw,pitch,lbl,col) in [
        (w-100,100, dbg.head_yaw,  dbg.head_pitch,  "HEAD", (100,255,100)),
        (w-100,260,(dbg.sphere_yaw_l+dbg.sphere_yaw_r)/2,
                   (dbg.sphere_pitch_l+dbg.sphere_pitch_r)/2,"EYE",(0,220,255)),
    ]:
        cv2.circle(frame,(cx,cy),60,(40,40,40),-1); cv2.circle(frame,(cx,cy),60,col,1)
        dx=int(np.sin(np.radians(yaw))*60*0.8); dy=int(np.sin(np.radians(pitch))*60*0.8)
        cv2.arrowedLine(frame,(cx,cy),(cx+dx,cy+dy),col,2,tipLength=0.3)
        cv2.circle(frame,(cx,cy),4,(255,255,255),-1)
        cv2.putText(frame,lbl,(cx-60,cy+76),cv2.FONT_HERSHEY_SIMPLEX,0.45,col,1)
        cv2.putText(frame,f"y{yaw:+.0f} p{pitch:+.0f}",(cx-60,cy+90),cv2.FONT_HERSHEY_SIMPLEX,0.40,col,1)


def wait_for_face_countdown(est, cam, W, H, win_name, dur=2.0):
    fd_start=None
    while True:
        frame=cam.read()
        if frame is None: continue
        feat,blink,_=est.process(frame); face_ok=feat is not None and not blink
        canvas=np.zeros((H,W,3),np.uint8); now=time.time()
        if face_ok:
            if fd_start is None: fd_start=now
            el=now-fd_start
            if el>=dur: return True
            t=el/dur; ease=t*t*(3-2*t)
            cv2.ellipse(canvas,(W//2,H//2),(55,55),0,-90,-90+int(360*(1-ease)),(0,220,80),-1)
            cv2.putText(canvas,"Hold still...",(W//2-100,H//2+80),cv2.FONT_HERSHEY_SIMPLEX,1.0,(200,200,200),2)
        else:
            fd_start=None
            cv2.putText(canvas,"Face not detected",(W//2-200,H//2),cv2.FONT_HERSHEY_SIMPLEX,1.5,(50,50,255),3)
        cv2.imshow(win_name,canvas)
        if cv2.waitKey(1)&0xFF==27: return False


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def get_screen_size():
    import tkinter as tk
    root=tk.Tk(); w,h=root.winfo_screenwidth(),root.winfo_screenheight(); root.destroy(); return w,h


def main():
    ap=argparse.ArgumentParser(description="Gaze Tracker v7: Sphere-Model + Starburst + vEAR")
    ap.add_argument('--calibrate',    action='store_true')
    ap.add_argument('--preview',      action='store_true')
    ap.add_argument('--debug',        action='store_true')
    ap.add_argument('--mesh',         action='store_true')
    ap.add_argument('--iris',         action='store_true', help='虹彩検出・球モデル視線描画')
    ap.add_argument('--osc_ip',       type=str,   default='127.0.0.1')
    ap.add_argument('--osc_port',     type=int,   default=8000)
    ap.add_argument('--osc_hz',       type=float, default=60.0)
    ap.add_argument('--outlier_k',    type=float, default=2.5)
    ap.add_argument('--grid_rows',    type=int,   default=3)
    ap.add_argument('--grid_cols',    type=int,   default=3)
    ap.add_argument('--margin',       type=float, default=0.02)
    ap.add_argument('--edge-focus',   action='store_true')
    ap.add_argument('--pulse_secs',   type=float, default=0.8)
    ap.add_argument('--capture_secs', type=float, default=1.5)
    ap.add_argument('--min_frames',   type=int,   default=8)
    ap.add_argument('--show_accuracy',action='store_true', default=True)
    ap.add_argument('--save-calib',   type=str,   default=None)
    ap.add_argument('--load-calib',   type=str,   default=None)
    ap.add_argument('--blink-ratio',  type=float, default=0.75)
    ap.add_argument('--mp_scale',     type=float, default=1.0)
    ap.add_argument('--eval-models',  action='store_true')
    ap.add_argument('--ema_slow',     type=float, default=0.2)
    ap.add_argument('--ema_fast',     type=float, default=0.9)
    ap.add_argument('--ema_vel',      type=float, default=40.0)
    ap.add_argument('--yaw_sign_flip',action='store_true')
    # v7 固有
    ap.add_argument('--sb_rmin',  type=int,   default=4,  help='Starburst 探索最小半径(px)')
    ap.add_argument('--sb_rmax',  type=int,   default=26, help='Starburst 探索最大半径(px)')
    ap.add_argument('--sphere_ema',type=float,default=0.45,help='球モデル出力 EMA α')
    ap.add_argument('--iris_ema', type=float, default=0.45, help='虹彩中心 EMA α')
    args=ap.parse_args()

    from pythonosc.udp_client import SimpleUDPClient
    osc=SimpleUDPClient(args.osc_ip, args.osc_port)
    W,H=get_screen_size(); cam=AsyncCamera(src=0,width=1280,height=720)

    est=GazeEstimatorV7(img_w=1280,img_h=720,
                         blink_ratio=args.blink_ratio,mp_scale=args.mp_scale,
                         starburst_rmin=args.sb_rmin,starburst_rmax=args.sb_rmax,
                         sphere_ema=args.sphere_ema,iris_ema=args.iris_ema)
    calib=GazeCalibrator(outlier_mad_k=args.outlier_k,eval_models=args.eval_models)
    smoother=AdaptiveEMAFilter(alpha_slow=args.ema_slow,alpha_fast=args.ema_fast,
                                vel_threshold_px=args.ema_vel)
    reliability=ReliabilityEstimator()

    if args.yaw_sign_flip:
        for ph in CALIB_PHASES: ph["yaw_center"]*=-1
        print("NOTE: yaw_center signs flipped")

    last_x,last_y=W/2,H/2
    mode="CALIBRATION" if args.calibrate else "TRACKING"
    WIN="Calibration" if args.calibrate else "Preview"

    if args.load_calib:
        calib=GazeCalibrator.load(args.load_calib)
        rp=getattr(calib,'_reliability_params',None)
        if rp: reliability.load_norm_params(rp); print(f"[Reliability] Loaded from {args.load_calib}")
        mode="TRACKING"

    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
    if args.calibrate and mode=="CALIBRATION":
        cv2.setWindowProperty(WIN,cv2.WND_PROP_FULLSCREEN,cv2.WINDOW_FULLSCREEN)

    MAX_JUMP_PX=300; _osc_iv=(1.0/args.osc_hz) if args.osc_hz>0 else 0.0; _last_osc=0.0

    try:
        if mode=="CALIBRATION":
            if not wait_for_face_countdown(est,cam,W,H,WIN): return
            ok=run_multi_pose_calibration(est,cam,calib,W,H,WIN,
                rows=args.grid_rows,cols=args.grid_cols,margin=args.margin,
                pulse_secs=args.pulse_secs,capture_secs=args.capture_secs,
                min_frames=args.min_frames,edge_focus=args.edge_focus,reliability=reliability)
            if not ok or not calib.is_calibrated:
                fc=np.zeros((H,W,3),np.uint8)
                cv2.putText(fc,"Calibration failed. Re-run with --calibrate.",
                            (W//2-380,H//2),cv2.FONT_HERSHEY_SIMPLEX,1.0,(50,50,255),2)
                cv2.imshow(WIN,fc); cv2.waitKey(3000); return
            if args.save_calib: calib.save(args.save_calib,reliability=reliability)
            if args.show_accuracy: show_calibration_accuracy(calib,W,H,WIN,3.5)
            cv2.destroyWindow(WIN); cv2.waitKey(1); mode="TRACKING"
            if args.preview: cv2.namedWindow("Preview",cv2.WINDOW_NORMAL)

        tracking_face=False; face_lost=0; GRACE=8; r=0.5

        while mode=="TRACKING":
            if cam._error: raise RuntimeError(f"Camera: {cam._error}")
            frame=cam.read()
            if frame is None: continue
            feat,blink,dbg=est.process(frame)
            display=cv2.flip(frame,1)

            if feat is not None and not blink:
                face_lost=0; tracking_face=True
                pred=calib.predict(feat)
                if pred is not None:
                    sx,sy=smoother.update(pred[0],pred[1])
                    jump=math.hypot(sx-last_x,sy-last_y)
                    if jump>MAX_JUMP_PX:
                        sc=MAX_JUMP_PX/jump; sx=last_x+(sx-last_x)*sc; sy=last_y+(sy-last_y)*sc
                    last_x=float(np.clip(sx,0,W)); last_y=float(np.clip(sy,0,H))
                if dbg: r=reliability.update(dbg.sphere_yaw_l,dbg.sphere_pitch_l)
            elif feat is None:
                face_lost+=1
                if face_lost==GRACE and tracking_face:
                    osc.send_message("/gaze/lost",1.0); tracking_face=False; est.reset_head_pose()

            fx,fy=last_x/W,last_y/H
            now=time.monotonic()
            if now-_last_osc>=_osc_iv:
                osc.send_message("/gaze",[fx,fy,float(r)]); _last_osc=now

            if args.preview:
                px_=int(last_x*display.shape[1]/W); py_=int(last_y*display.shape[0]/H)
                if args.mesh and dbg and hasattr(dbg,'landmarks'):
                    draw_face_mesh(display,dbg.landmarks,display.shape[1],display.shape[0],flipped=True)
                if args.iris and dbg:
                    draw_iris_and_sphere(display,dbg,flipped=True)
                col=(0,80,255) if blink else (0,255,60)
                cv2.circle(display,(px_,py_),18,col,-1); cv2.circle(display,(px_,py_),18,(255,255,255),2)
                if dbg: draw_head_pose_hud(display,dbg.head_yaw,dbg.head_pitch)
                if args.debug and dbg:
                    _draw_debug_overlay(display,dbg,fx,fy,feat if feat is not None else np.zeros(est.feat_dim),r=r)
                cv2.imshow("Preview",display)
                if cv2.waitKey(1)&0xFF==27: break
            else:
                if cv2.waitKey(1)&0xFF==27: break
    finally:
        cam.stop(); cv2.destroyAllWindows()


if __name__=="__main__":
    main()