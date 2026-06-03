"""
Screen drawing utilities (render)
==================================
Drawing helpers shared by the calibration UI and tracking preview.

All functions accept an OpenCV BGR image (``frame`` / ``canvas``) and
draw on it in-place.  They are called from:

- ``calibrate.session`` — calibration session screens
- ``main._tracking_loop`` — live preview overlay
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont as _PILImageFont
from functools import lru_cache

try:
    from .estimate import (
        L_IRIS_CENTER, R_IRIS_CENTER,
        FACEMESH_CONTOURS, FACEMESH_IRISES, _CONTOUR_IDX, _IRIS_IDX,
    )
except ImportError:
    from estimate import (
        L_IRIS_CENTER, R_IRIS_CENTER,
        FACEMESH_CONTOURS, FACEMESH_IRISES, _CONTOUR_IDX, _IRIS_IDX,
    )


# ──────────────────────────────────────────────────────────────────────
# Japanese / Unicode text rendering via Pillow
# ──────────────────────────────────────────────────────────────────────

_ja_font_cache: dict = {}

def _get_ja_font(size: int):
    """Return a cached Pillow TrueType font for Japanese text."""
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
    """Render *text* into a BGRA numpy sprite (cached)."""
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
    """Alpha-blend a Japanese/Unicode text sprite onto *img* at *org*.

    Used by calibration screens to display instructions in Japanese.
    OpenCV's ``putText`` cannot render CJK glyphs, so this routes
    through Pillow instead.
    """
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
# Face mesh overlay
# ──────────────────────────────────────────────────────────────────────

def draw_face_mesh(frame, landmarks, img_w, img_h, flipped=False, alpha=0.55):
    """Draw MediaPipe face-mesh contour lines and iris crosses on *frame*.

    Called from ``main._tracking_loop()`` when ``--mesh`` is enabled.
    """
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
# Head-pose HUD
# ──────────────────────────────────────────────────────────────────────

def draw_head_pose_hud(canvas, yaw, pitch, cx=None, cy=None, radius=55, phase=None, in_gate=False):
    """Draw a circular head-pose indicator with an arrow showing yaw/pitch.

    Used in both calibration (to show whether the user is in the target
    zone) and tracking preview (top-right corner compass).
    """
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


# ──────────────────────────────────────────────────────────────────────
# Debug overlays
# ──────────────────────────────────────────────────────────────────────

def draw_iris_and_sphere(frame, dbg, flipped=True):
    """Draw iris circles and sphere-model gaze arrows for both eyes.

    Called from ``main._tracking_loop()`` when ``--iris`` is enabled.
    Each eye gets a circle (iris boundary) and an arrow (gaze direction
    from the eyeball sphere model).
    """
    if dbg is None: return
    h,w=frame.shape[:2]
    for (cx,cy,r_norm,sdbg),col in [
        ((dbg.iris_cx_l,dbg.iris_cy_l,dbg.iris_r_l,dbg.sphere_dbg_l),(0,255,255)),
        ((dbg.iris_cx_r,dbg.iris_cy_r,dbg.iris_r_r,dbg.sphere_dbg_r),(0,200,255)),
    ]:
        px_cx=int(w - cx) if flipped else int(cx)
        px_cy=int(cy); px_r=max(2,int(r_norm))
        cv2.circle(frame,(px_cx,px_cy),px_r,col,1,cv2.LINE_AA)
        cv2.circle(frame,(px_cx,px_cy),3,col,-1,cv2.LINE_AA)
        if sdbg and 'gaze_cam' in sdbg:
            gc = sdbg['gaze_cam']
            ray = 80
            # gaze_cam is [dx, dy, dz]. X is positive right, Y is positive down.
            ex = px_cx + int(-gc[0]*ray) if flipped else px_cx + int(gc[0]*ray)
            ey = px_cy + int(gc[1]*ray)
            cv2.arrowedLine(frame,(px_cx,px_cy),(ex,ey),(200,80,255),3,cv2.LINE_AA,tipLength=0.3)
            
            # also draw local gaze as a thinner, shorter line for reference
            gl = sdbg.get('gaze_local')
            if gl is not None:
                lex = px_cx + int(-gl[0]*ray*0.5) if flipped else px_cx + int(gl[0]*ray*0.5)
                ley = px_cy + int(gl[1]*ray*0.5)
                cv2.line(frame,(px_cx,px_cy),(lex,ley),col,1,cv2.LINE_AA)
        model=sdbg.get('model','?') if sdbg else '?'
        yaw=sdbg.get('yaw',0) if sdbg else 0
        pitch=sdbg.get('pitch',0) if sdbg else 0
        cv2.putText(frame,f"{model} y={yaw:+.1f} p={pitch:+.1f}",
                    (px_cx-40,px_cy-px_r-6),cv2.FONT_HERSHEY_SIMPLEX,0.38,col,1,cv2.LINE_AA)
                    
    # Draw Absolute Head Pose Vector on the nose bridge
    if hasattr(dbg, 'landmarks') and hasattr(dbg, 'R_head') and dbg.landmarks is not None and dbg.R_head is not None:
        nose_3d = dbg.landmarks[168]
        nx = int((1.0 - nose_3d.x) * w) if flipped else int(nose_3d.x * w)
        ny = int(nose_3d.y * h)
        
        # R_head[:, 2] is Z IN, so -R_head[:, 2] is OUT (towards camera)
        h_out = -dbg.R_head[:, 2]
        ray_h = 100
        hex_ = nx + int(-h_out[0]*ray_h) if flipped else nx + int(h_out[0]*ray_h)
        hey_ = ny + int(h_out[1]*ray_h)
        
        cv2.arrowedLine(frame, (nx, ny), (hex_, hey_), (100, 255, 100), 3, cv2.LINE_AA, tipLength=0.25)
        cv2.circle(frame, (nx, ny), 5, (100, 255, 100), -1, cv2.LINE_AA)
        cv2.putText(frame, "HEAD", (hex_+5, hey_+5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1, cv2.LINE_AA)


def _draw_debug_overlay(frame, dbg, fx, fy, feat, r=0.5):
    """Draw a semi-transparent debug info panel on the top-left of *frame*.

    Shows head pose, sphere-model angles, vEAR, iris radii, screen
    coordinates, EAR blink status, and reliability.  Also draws two
    small compass widgets (head and eye) on the right side.

    Called from ``main._tracking_loop()`` when ``--debug`` is enabled.
    """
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

    _draw_eye_zoom_hud(frame, dbg)


def _draw_eye_zoom_hud(frame, dbg):
    """Draw 3x zoomed-in eye ROIs (both raw and eroded masks) with Starburst ray details.

    Helps developers debug if eyelashes, glares, or shadows are interfering
    with the boundary detection.
    """
    if dbg is None: return
    h, w = frame.shape[:2]

    # Render position on the main window (bottom-left area)
    start_y = 360
    zoom = 3

    for i, (eye_dbg, name, start_x) in enumerate([
        (getattr(dbg, 'iris_dbg_l', None), "L Eye", 10),
        (getattr(dbg, 'iris_dbg_r', None), "R Eye", 260)
    ]):
        if eye_dbg is None or eye_dbg.get("roi") is None or eye_dbg.get("eroded") is None:
            continue

        roi = eye_dbg["roi"]
        eroded = eye_dbg["eroded"]
        seed = eye_dbg["seed"]
        boundary_pts = eye_dbg["boundary_pts"]
        r_px = eye_dbg["iris_r_px"]

        # 1. Prepare raw ROI view
        roi_color = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        for pt in boundary_pts:
            cv2.circle(roi_color, pt, 1, (0, 0, 255), -1)  # Red dots for boundaries
        cv2.circle(roi_color, (int(round(seed[0])), int(round(seed[1]))), 1, (0, 255, 0), -1) # Green dot for seed
        
        ref_c = eye_dbg.get("refined_center", seed)
        cv2.circle(roi_color, (int(round(ref_c[0])), int(round(ref_c[1]))), int(round(r_px)), (0, 255, 255), 1) # Yellow circle

        # 2. Prepare eroded mask view
        eroded_color = cv2.cvtColor(eroded, cv2.COLOR_GRAY2BGR)
        cv2.circle(eroded_color, (int(round(seed[0])), int(round(seed[1]))), 2, (0, 255, 0), -1) # Green dot for seed

        # Resize/Zoom both
        rh, rw = roi.shape[:2]
        zoomed_roi = cv2.resize(roi_color, (rw * zoom, rh * zoom), interpolation=cv2.INTER_NEAREST)
        zoomed_eroded = cv2.resize(eroded_color, (rw * zoom, rh * zoom), interpolation=cv2.INTER_NEAREST)

        # Combine side-by-side
        combined = np.hstack([zoomed_roi, zoomed_eroded])

        # Draw border and label
        cv2.rectangle(combined, (0, 0), (combined.shape[1]-1, combined.shape[0]-1), (150, 150, 150), 1)
        cv2.putText(combined, f"{name} (Raw | Mask)", (5, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)

        # Overlay onto frame
        zh, zw = combined.shape[:2]
        if start_y + zh < h and start_x + zw < w:
            frame[start_y:start_y+zh, start_x:start_x+zw] = combined
