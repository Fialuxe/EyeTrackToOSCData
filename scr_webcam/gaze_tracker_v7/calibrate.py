"""
Screen-coordinate calibration (calibrate)
==========================================
Maps the 14-D feature vector to screen coordinates (x, y).

Contains:
  - ``GazeCalibrator`` — Ridge+Poly2 regression model (fit / predict / save / load)
  - ``CALIB_PHASES`` — head-pose phase definitions (frontal, left, right, up, down)
  - Session runner functions — full calibration UI flow (pose gate → grid capture → train)

Called from ``main.main()`` during the calibration phase.
"""

import cv2
import numpy as np
import time
import math
import pickle
import threading

try:
    from . import config
except ImportError:
    import config

try:
    from .render import put_text_ja, draw_head_pose_hud
except ImportError:
    from render import put_text_ja, draw_head_pose_hud



# ──────────────────────────────────────────────────────────────────────
# Calibration head-pose phases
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
# GazeCalibrator — Ridge + Poly2 regression model
# ──────────────────────────────────────────────────────────────────────
class GazeCalibrator:
    def __init__(self, outlier_mad_k=None, eval_models=False):
        self._outlier_k = outlier_mad_k if outlier_mad_k is not None else config.OUTLIER_MAD_K
        self.eval_models=eval_models
        self.model_x=None; self.model_y=None  # separate X and Y models
        self._out_corrector_x=None; self._out_corrector_y=None
        self.best_model_name_x=""; self.best_model_name_y=""
        self.is_calibrated=False
        self._n_features=None; self.calib_features=None; self.calib_targets=None

    # Feature slices for X (horizontal) and Y (vertical) models
    # X: fused_yaw[0], head_yaw[2], eye_yaw_rel[4], trust_h[7], vergence[8], head_size[9], ox_norm[10]
    # Y: fused_pitch[1], head_pitch[3], eye_pitch_rel[5], trust_v[6], vergence[8], head_size[9], oy_norm[11]
    _X_FEAT = [0, 2, 4, 7, 8, 9, 10]
    _Y_FEAT = [1, 3, 5, 6, 8, 9, 11]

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
        from sklearn.preprocessing import StandardScaler, PolynomialFeatures
        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import LinearRegression, RidgeCV
        X=np.array(features, np.float64); y=np.array(targets_px, np.float64)
        pa=np.array(phases, np.int32) if phases is not None else None
        self._n_features = X.shape[1]
        Xc, yc, dropped = self._reject_outliers(X, y, pa)
        print(f"\n[Calib] Outlier: {dropped} dropped ({len(Xc)}/{len(X)} kept)")
        if len(Xc) < 50:
            print("  WARNING: few samples — using all"); Xc, yc = X, y

        def _fit_axis(Xi, yi_col, feat_idx, axis_name):
            """Train a PolynomialFeatures(2) + RidgeCV pipeline for one screen axis."""
            Xs = Xi[:, feat_idx]
            ys = yi_col
            if self.eval_models:
                from sklearn.model_selection import train_test_split
                from sklearn.neural_network import MLPRegressor
                from sklearn.linear_model import Ridge
                Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=0.2, random_state=42)
                cands = {
                    "Ridge":          make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                    "Ridge+Poly2":    make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)),
                    "Ridge+Poly2(10)":make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=10.0)),
                    "MLP":            make_pipeline(StandardScaler(), MLPRegressor((128,64), max_iter=2000, early_stopping=True, random_state=42)),
                }
                print(f"  [{axis_name}] Model eval (train={len(Xtr)} test={len(Xte)}):")
                best_name, best_err, best_pipe = "", 1e9, None
                for name, pipe in cands.items():
                    t0 = time.time(); pipe.fit(Xtr, ytr)
                    err = float(np.mean(np.abs(pipe.predict(Xte) - yte)))
                    print(f"    {name:<20}: {err:5.1f}px ({time.time()-t0:.2f}s)")
                    if err < best_err: best_err=err; best_name=name; best_pipe=pipe
                print(f"  [{axis_name}] Winner: {best_name} — retraining on all clean data…")
                best_pipe.fit(Xs, ys)
                return best_pipe, best_name
            else:
                pipe = make_pipeline(
                    StandardScaler(),
                    PolynomialFeatures(2, include_bias=False),
                    RidgeCV(alphas=config.CALIB_RIDGE_ALPHAS)
                )
                pipe.fit(Xs, ys)
                alpha = pipe.named_steps['ridgecv'].alpha_
                name = f"RidgeCV+Poly2(α={alpha})"
                print(f"  [{axis_name}] {name}  n_feat={len(feat_idx)}→{Xs.shape[1]} poly  n={len(Xs)}")
                return pipe, name

        self.model_x, self.best_model_name_x = _fit_axis(Xc, yc[:,0], self._X_FEAT, "X")
        self.model_y, self.best_model_name_y = _fit_axis(Xc, yc[:,1], self._Y_FEAT, "Y")

        # Evaluate train RMSE
        pred_x = self.model_x.predict(Xc[:, self._X_FEAT])
        pred_y = self.model_y.predict(Xc[:, self._Y_FEAT])
        pred_all = np.column_stack([pred_x, pred_y])
        rmse = np.sqrt(np.mean((pred_all - yc)**2, axis=0))
        print(f"  Train RMSE x={rmse[0]:.1f}px y={rmse[1]:.1f}px diag={np.hypot(*rmse):.1f}px")

        # Per-target output corrector (linear bias correction, per axis)
        ut = np.unique(yc, axis=0)
        ap, at = [], []
        for t in ut:
            m = np.all(yc == t, axis=1)
            px = float(self.model_x.predict(Xc[m][:, self._X_FEAT]).mean())
            py = float(self.model_y.predict(Xc[m][:, self._Y_FEAT]).mean())
            ap.append([px, py]); at.append(t)
        corrector = LinearRegression().fit(np.array(ap), np.array(at))
        self._out_corrector_x = corrector  # stores full 2D corrector
        corrected = corrector.predict(pred_all)
        rmse_c = np.sqrt(np.mean((corrected - yc)**2, axis=0))
        print(f"  Post-corr RMSE x={rmse_c[0]:.1f}px y={rmse_c[1]:.1f}px diag={np.hypot(*rmse_c):.1f}px")
        self.calib_features=Xc; self.calib_targets=yc; self.is_calibrated=True

    def predict(self, feat):
        if not self.is_calibrated: return None
        f = np.array(feat, np.float64).reshape(1, -1)
        px = float(self.model_x.predict(f[:, self._X_FEAT])[0])
        py = float(self.model_y.predict(f[:, self._Y_FEAT])[0])
        raw = np.array([[px, py]])
        return self._out_corrector_x.predict(raw)[0] if self._out_corrector_x else raw[0]

    def per_point_accuracy(self):
        if not self.is_calibrated: return []
        res = []
        for t in np.unique(self.calib_targets, axis=0):
            m = np.all(self.calib_targets == t, axis=1)
            px = float(self.model_x.predict(self.calib_features[m][:, self._X_FEAT]).mean())
            py = float(self.model_y.predict(self.calib_features[m][:, self._Y_FEAT]).mean())
            raw = np.array([[px, py]])
            p = self._out_corrector_x.predict(raw)[0] if self._out_corrector_x else raw[0]
            res.append((t[0], t[1], p[0], p[1], float(np.linalg.norm(p - t))))
        return res

    def save(self, path, reliability=None):
        import joblib
        joblib.dump({
            "model_x": self.model_x, "model_y": self.model_y,
            "out_corrector": self._out_corrector_x,
            "best_model_name_x": self.best_model_name_x,
            "best_model_name_y": self.best_model_name_y,
            "n_features": self._n_features,
            "reliability": reliability.norm_params() if reliability else None,
            "x_feat": self._X_FEAT, "y_feat": self._Y_FEAT,
        }, path)
        print(f"[Calib] Saved → {path}")

    @classmethod
    def load(cls, path):
        import joblib
        d = joblib.load(path); obj = cls()
        obj.model_x = d.get("model_x"); obj.model_y = d.get("model_y")
        obj._out_corrector_x = d.get("out_corrector")
        obj.best_model_name_x = d.get("best_model_name_x", d.get("best_model_name", ""))
        obj.best_model_name_y = d.get("best_model_name_y", "")
        obj._n_features = d["n_features"]
        obj._reliability_params = d.get("reliability"); obj.is_calibrated = True
        print(f"[Calib] Loaded ← {path} (X:{obj.best_model_name_x} Y:{obj.best_model_name_y} dim:{obj._n_features})")
        return obj



# ──────────────────────────────────────────────────────────────────────
# Calibration target grid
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
# Calibration session flow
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

