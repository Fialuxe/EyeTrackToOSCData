"""
Calibration data logger (calib_logger) — v8
=============================================
Records every piece of data used during geometric calibration so
sessions can be replayed and analysed offline.

Log files are written to <project_root>/logs/ which is .gitignore'd.
Each calibration session produces a timestamped JSONL file (one JSON
object per line) with a "type" discriminator:

  "session_start"   — screen size, all config knobs, CLI args
  "frame"           — one raw frame during corner fixation:
                       eye rays, 3-D intersection, head pose, iris
                       detection internals, trust scores, EAR, Z_mm
  "corner_summary"  — per-corner statistics after the capture window
  "fit_result"      — fitted ScreenPlane geometry (normal, origin, basis,
                      mm/px scale, estimated physical screen size)
  "reprojection"    — per-corner reprojection error after fitting

Usage
-----
    from .calib_logger import CalibLogger
    logger = CalibLogger()
    ...
    logger.close()

Pass logger=None everywhere to disable logging with zero overhead.
"""

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

_LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"


# ── JSON serialisation helper ─────────────────────────────────────────

def _ser(v):
    """Recursively convert numpy arrays / scalars to plain Python."""
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _ser(vv) for k, vv in v.items()}
    if isinstance(v, (list, tuple)):
        return [_ser(x) for x in v]
    return v


# ── Logger class ──────────────────────────────────────────────────────

class CalibLogger:
    """Append-only JSONL logger for one calibration session."""

    def __init__(self, log_dir: "Path | str | None" = None):
        d = Path(log_dir) if log_dir else _LOG_DIR
        d.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._path = d / f"calib_{ts}.jsonl"
        self._fh = open(self._path, "w", encoding="utf-8")
        print(f"[CalibLogger] {self._path}")

    # ── internal ──────────────────────────────────────────────────────

    def _write(self, record: dict):
        record["_ts"] = time.time()
        self._fh.write(json.dumps(_ser(record)) + "\n")
        self._fh.flush()

    # ── public API ────────────────────────────────────────────────────

    def log_session_start(self, W: int, H: int, args, cfg_module):
        """Log screen dimensions, all config constants, and CLI args."""
        cfg = {k: v for k, v in vars(cfg_module).items()
               if not k.startswith("_") and isinstance(v, (int, float, bool, str))}
        self._write({
            "type":     "session_start",
            "screen_w": W,
            "screen_h": H,
            "config":   cfg,
            "args":     _ser(vars(args)) if hasattr(args, "__dict__") else {},
        })

    def log_frame(self, corner_idx: int, corner_name: str,
                  tx: float, ty: float,
                  dbg, pt3d, vergence_dist_mm: "float | None", accepted: bool):
        """Log one raw frame captured during a corner fixation window.

        dbg           — GazeDebugInfo from estimate.py (may be None)
        pt3d          — binocular intersection in camera-space mm (may be None)
        vergence_dist_mm — binocular ray separation at intersection (mm)
        accepted      — True if the sample passed the vergence gate
        """
        rec = {
            "type":             "frame",
            "corner_idx":       corner_idx,
            "corner_name":      corner_name,
            "target_px":        [tx, ty],
            "accepted":         accepted,
            "vergence_dist_mm": float(vergence_dist_mm) if vergence_dist_mm is not None else None,
            "pt3d":             _ser(pt3d) if pt3d is not None else None,
        }

        if dbg is not None:
            rec.update({
                # Head pose
                "head_yaw":        dbg.head_yaw,
                "head_pitch":      dbg.head_pitch,
                "head_roll":       dbg.head_roll,
                "R_head":          _ser(dbg.R_head),
                # Depth
                "Z_mm":            dbg.Z_mm,
                "C_eye_l_mm":      _ser(dbg.C_eye_l_mm),
                "C_eye_r_mm":      _ser(dbg.C_eye_r_mm),
                # Sphere model angles (head-local)
                "sphere_yaw_l":    dbg.sphere_yaw_l,
                "sphere_pitch_l":  dbg.sphere_pitch_l,
                "sphere_yaw_r":    dbg.sphere_yaw_r,
                "sphere_pitch_r":  dbg.sphere_pitch_r,
                # Fused absolute gaze
                "fused_yaw":       dbg.fused_yaw,
                "fused_pitch":     dbg.fused_pitch,
                # Trust & blink
                "eye_trust_v":     dbg.eye_trust_v,
                "eye_trust_h":     dbg.eye_trust_h,
                "ear":             dbg.ear,
                "is_blinking":     dbg.is_blinking,
                "vergence_deg":    dbg.vergence,
                # Iris geometry
                "iris_cx_l":       dbg.iris_cx_l,
                "iris_cy_l":       dbg.iris_cy_l,
                "iris_r_l":        dbg.iris_r_l,
                "iris_cx_r":       dbg.iris_cx_r,
                "iris_cy_r":       dbg.iris_cy_r,
                "iris_r_r":        dbg.iris_r_r,
            })

            # Gaze rays (metric)
            if dbg.gaze_rays is not None:
                rays = dbg.gaze_rays
                rec["ray_l_origin"] = _ser(rays.left.origin)
                rec["ray_l_dir"]    = _ser(rays.left.direction)
                rec["ray_r_origin"] = _ser(rays.right.origin)
                rec["ray_r_dir"]    = _ser(rays.right.direction)

            # Iris detection internals (eyelid droop)
            for side, iris_dbg in [("l", dbg.iris_dbg_l), ("r", dbg.iris_dbg_r)]:
                if isinstance(iris_dbg, dict):
                    rec[f"asymmetry_ratio_{side}"] = iris_dbg.get("asymmetry_ratio")
                    rec[f"block_top_frac_{side}"]  = iris_dbg.get("block_top_frac")

        self._write(rec)

    def log_corner_summary(self, corner_idx: int, corner_name: str,
                           tx: float, ty: float,
                           n_accepted: int, n_rejected: int,
                           mean_3d, std_3d_mm: float):
        """Log per-corner statistics after the capture window closes."""
        self._write({
            "type":        "corner_summary",
            "corner_idx":  corner_idx,
            "corner_name": corner_name,
            "target_px":   [tx, ty],
            "n_accepted":  n_accepted,
            "n_rejected":  n_rejected,
            "mean_3d":     _ser(mean_3d),
            "std_3d_mm":   float(std_3d_mm),
        })

    def log_fit_result(self, screen):
        """Log the fitted ScreenPlane geometry."""
        corners = {f"{k[0]:.1f},{k[1]:.1f}": _ser(v)
                   for k, v in screen.corners_3d.items()}
        self._write({
            "type":               "fit_result",
            "screen_w_px":        screen.W,
            "screen_h_px":        screen.H,
            "normal":             _ser(screen._normal),
            "origin":             _ser(screen._origin),
            "u_axis":             _ser(screen._u),
            "v_axis":             _ser(screen._v),
            "u_len_mm_per_px":    screen._u_len,
            "v_len_mm_per_px":    screen._v_len,
            "est_screen_w_mm":    screen._u_len * screen.W,
            "est_screen_h_mm":    screen._v_len * screen.H,
            "corners_3d":         corners,
        })

    def log_reprojection(self, errors: list):
        """Log per-corner reprojection errors."""
        for d in errors:
            self._write({
                "type":         "reprojection",
                "target_px":    _ser(d["target"]),
                "predicted_px": _ser(d["predicted"]),
                "error_px":     float(d["error_px"]),
            })

    def log_validation_frame(self, target_idx: int, target_name: str,
                             tx: float, ty: float,
                             dbg, estimated_px: "tuple | None"):
        """Log one raw frame during a validation fixation window.

        estimated_px — (ex, ey) screen-pixel estimate from screen.ray_to_screen,
                       or None if the ray missed / face not detected.
        """
        rec = {
            "type":         "validation_frame",
            "target_idx":   target_idx,
            "target_name":  target_name,
            "target_px":    [tx, ty],
            "estimated_px": list(estimated_px) if estimated_px is not None else None,
        }
        if estimated_px is not None:
            rec["error_px"] = float(
                (( estimated_px[0] - tx)**2 + (estimated_px[1] - ty)**2) ** 0.5)
        if dbg is not None:
            rec.update({
                "head_yaw":      dbg.head_yaw,
                "head_pitch":    dbg.head_pitch,
                "Z_mm":          dbg.Z_mm,
                "fused_yaw":     dbg.fused_yaw,
                "fused_pitch":   dbg.fused_pitch,
                "eye_trust_v":   dbg.eye_trust_v,
                "eye_trust_h":   dbg.eye_trust_h,
                "ear":           dbg.ear,
                "is_blinking":   dbg.is_blinking,
                "vergence_deg":  dbg.vergence,
            })
            if dbg.gaze_rays is not None:
                rays = dbg.gaze_rays
                rec["ray_l_origin"] = _ser(rays.left.origin)
                rec["ray_l_dir"]    = _ser(rays.left.direction)
                rec["ray_r_origin"] = _ser(rays.right.origin)
                rec["ray_r_dir"]    = _ser(rays.right.direction)
        self._write(rec)

    def log_validation_target(self, target_idx: int, target_name: str,
                              tx: float, ty: float,
                              n_frames: int, n_valid: int,
                              mean_est_x: float, mean_est_y: float,
                              error_px: float, std_px: float):
        """Log per-target summary after a validation fixation window."""
        self._write({
            "type":         "validation_target",
            "target_idx":   target_idx,
            "target_name":  target_name,
            "target_px":    [tx, ty],
            "n_frames":     n_frames,
            "n_valid":      n_valid,
            "mean_est_px":  [mean_est_x, mean_est_y],
            "error_px":     error_px,
            "std_px":       std_px,
        })

    def close(self):
        self._fh.close()
        print(f"[CalibLogger] Saved → {self._path}")
