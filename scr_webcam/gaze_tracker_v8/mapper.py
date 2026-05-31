"""
Interactive gaze mapper (mapper) — v8
=====================================
Screen-space correction: raw gaze estimate → corrected position.

Model upgrades automatically as correction points accumulate:
  < 6 pts  → affine  (6 DOF, least-squares)
  ≥ 6 pts  → thin-plate spline via scipy RBFInterpolator

Case-C usage (during tracking, Space key):
    mapper = GazeMapper.from_corrector(corrector)   # seed from kappa phase

    # On Space key press:
    mapper.add_point((raw_x, raw_y), mouse_pos)
    mapper.fit()

    # Per-frame:
    cx, cy = mapper.apply(raw_x, raw_y)
"""

import numpy as np
from typing import Optional


class GazeMapper:
    """Flexible screen-space correction with automatic model upgrade."""

    TPS_MIN = 6   # switch to thin-plate spline at this many points

    def __init__(self):
        self._raw: list[tuple] = []   # (rx, ry) — raw ScreenPlane estimates
        self._tgt: list[tuple] = []   # (tx, ty) — true targets
        self._model = None
        self._model_type: Optional[str] = None   # 'affine' | 'tps'
        self.is_fitted = False

    # ── Data management ───────────────────────────────────────────────

    def add_point(self, raw_px: tuple, target_px: tuple):
        self._raw.append((float(raw_px[0]), float(raw_px[1])))
        self._tgt.append((float(target_px[0]), float(target_px[1])))

    def undo_last(self) -> bool:
        if not self._raw:
            return False
        self._raw.pop()
        self._tgt.pop()
        return True

    def n_points(self) -> int:
        return len(self._raw)

    def clear_user_points(self, keep_first_n: int = 0):
        """Keep only the first keep_first_n points (e.g. kappa seed)."""
        self._raw = self._raw[:keep_first_n]
        self._tgt = self._tgt[:keep_first_n]
        self.is_fitted = False
        self._model = None

    # ── Fitting ───────────────────────────────────────────────────────

    def fit(self) -> bool:
        n = len(self._raw)
        if n < 1:
            return False

        raw = np.array(self._raw, dtype=np.float64)
        tgt = np.array(self._tgt, dtype=np.float64)

        if n >= self.TPS_MIN:
            try:
                from scipy.interpolate import RBFInterpolator
                # smoothing > 0 prevents exact interpolation through noisy
                # training points and improves generalization between them.
                rbf = RBFInterpolator(
                    raw, tgt,
                    kernel='thin_plate_spline',
                    degree=1,
                    smoothing=0.5,
                )
                self._model = rbf
                self._model_type = 'tps'
                self.is_fitted = True
                corr = rbf(raw)
                errs = np.linalg.norm(corr - tgt, axis=1)
                print(f"[GazeMapper] TPS  n={n}  "
                      f"residual mean={errs.mean():.1f}px  max={errs.max():.1f}px")
                return True
            except Exception as e:
                print(f"[GazeMapper] TPS failed ({e}), falling back to affine")

        # Affine fallback (always works for n ≥ 1)
        X = np.hstack([raw, np.ones((n, 1))])
        if n >= 3:
            coef, _, _, _ = np.linalg.lstsq(X, tgt, rcond=None)
        else:
            # Translation-only for very few points
            offset = (tgt - raw).mean(axis=0)
            coef = np.array([[1., 0., offset[0]],
                              [0., 1., offset[1]]]).T
        self._model = coef.T   # (2, 3)
        self._model_type = 'affine'
        self.is_fitted = True
        corr = (self._model @ X.T).T
        errs = np.linalg.norm(corr - tgt, axis=1)
        print(f"[GazeMapper] Affine  n={n}  "
              f"residual mean={errs.mean():.1f}px  max={errs.max():.1f}px")
        return True

    # ── Inference ─────────────────────────────────────────────────────

    def apply(self, sx: float, sy: float) -> tuple[float, float]:
        if not self.is_fitted or self._model is None:
            return sx, sy
        if self._model_type == 'tps':
            pt = self._model(np.array([[sx, sy]]))[0]
            return float(pt[0]), float(pt[1])
        # affine
        result = self._model @ np.array([sx, sy, 1.0])
        return float(result[0]), float(result[1])

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path: str):
        import joblib
        joblib.dump({'raw': self._raw, 'tgt': self._tgt}, path)
        print(f"[GazeMapper] Saved → {path}  ({len(self._raw)} points)")

    @classmethod
    def load(cls, path: str) -> 'GazeMapper':
        import joblib
        d = joblib.load(path)
        obj = cls()
        obj._raw = d.get('raw', [])
        obj._tgt = d.get('tgt', [])
        if obj._raw:
            obj.fit()
        print(f"[GazeMapper] Loaded ← {path}  ({len(obj._raw)} points)")
        return obj

    @classmethod
    def from_corrector(cls, corrector) -> 'GazeMapper':
        """Seed from a ScreenCorrector (kappa phase data)."""
        obj = cls()
        for raw, tgt in zip(corrector._raw, corrector._tgt):
            obj.add_point(raw, tgt)
        if obj._raw:
            obj.fit()
        return obj
