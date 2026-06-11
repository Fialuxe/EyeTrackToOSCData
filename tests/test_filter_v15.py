# =============================================================================
# file    : tests/test_filter_v15.py
# role    : Tests for v16 practicality additions — F8 saccade gating,
#           blink-hold derivative reset, and the calibration JSONL log.
# =============================================================================

import json
import pathlib
import sys

import numpy as np
import pytest

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1] / "scr_webcam" / "gaze_tracker_v15"
sys.path.insert(0, str(_PKG_DIR))

import config                                              # noqa: E402
from filter import (OneEuroFilter, OneEuroFilter2D,        # noqa: E402
                    SaccadeGatedFilter2D)


def _make_gate(**kw):
    defaults = dict(freq=60.0, fix_mincutoff=1.5, sac_mincutoff=4.5,
                    beta=0.02, dcutoff=1.0, vel_on=450.0, vel_off=180.0)
    defaults.update(kw)
    return SaccadeGatedFilter2D(**defaults)


class TestSaccadeGate:

    DT = 1.0 / 60.0

    def _feed(self, f, points):
        t = 0.0
        out = None
        for x, y in points:
            out = f(x, y, t=t)
            t += self.DT
        return out

    def test_starts_in_fixation(self):
        f = _make_gate()
        f(100.0, 100.0, t=0.0)
        assert not f.in_saccade

    def test_slow_drift_stays_fixation(self):
        f = _make_gate()
        # 1 px per frame = 60 px/s, well under vel_on=450
        self._feed(f, [(100.0 + i, 100.0) for i in range(30)])
        assert not f.in_saccade

    def test_fast_jump_enters_saccade(self):
        f = _make_gate()
        f(100.0, 100.0, t=0.0)
        f(100.0, 100.0, t=self.DT)
        # 300 px in one frame = 18000 px/s
        f(400.0, 100.0, t=2 * self.DT)
        assert f.in_saccade

    def test_settles_back_to_fixation(self):
        f = _make_gate()
        f(100.0, 100.0, t=0.0)
        f(400.0, 100.0, t=self.DT)            # saccade
        assert f.in_saccade
        t = 2 * self.DT
        for _ in range(10):                    # hold still → velocity ~0
            f(400.0, 100.0, t=t)
            t += self.DT
        assert not f.in_saccade

    def test_hysteresis_band_keeps_state(self):
        """Velocity between vel_off and vel_on must not change either state."""
        # 5 px per frame = 300 px/s: between off (180) and on (450)
        f = _make_gate()
        self._feed(f, [(100.0 + 5 * i, 100.0) for i in range(20)])
        assert not f.in_saccade                # fixation is kept

        f2 = _make_gate()
        f2(100.0, 100.0, t=0.0)
        f2(400.0, 100.0, t=self.DT)            # enter saccade
        t = 2 * self.DT
        for i in range(5):                     # 300 px/s: above off → stay
            f2(400.0 + 5 * (i + 1), 100.0, t=t)
            t += self.DT
        assert f2.in_saccade                   # saccade is kept

    def test_saccade_tracks_step_faster_than_fixation_filter(self):
        """The whole point of F8: less lag right after a large jump."""
        gated = _make_gate()
        plain = OneEuroFilter2D(freq=60.0, mincutoff=1.5, beta=0.02, dcutoff=1.0)

        t = 0.0
        for _ in range(30):                    # settle both at (100, 100)
            gated(100.0, 100.0, t=t); plain(100.0, 100.0, t=t)
            t += self.DT
        gx = px = 100.0
        for _ in range(3):                     # step to (900, 100)
            gx, _y = gated(900.0, 100.0, t=t)
            px, _y = plain(900.0, 100.0, t=t)
            t += self.DT
        assert abs(900.0 - gx) < abs(900.0 - px)

    def test_reset_returns_to_fixation(self):
        f = _make_gate()
        f(100.0, 100.0, t=0.0)
        f(900.0, 100.0, t=self.DT)
        assert f.in_saccade
        f.reset()
        assert not f.in_saccade
        assert f._last_raw is None


class TestDerivativeReset:

    def test_value_kept_velocity_dropped(self):
        f = OneEuroFilter(freq=60.0, mincutoff=1.0, beta=0.5, dcutoff=1.0)
        t = 0.0
        for i in range(20):                    # build up velocity
            last = f(float(i * 10), t=t)
            t += 1.0 / 60.0
        f.reset_derivative()
        assert f._dx == 0.0
        assert f._x == last                    # filtered value survives

    def test_after_reset_jump_is_smoothed(self):
        """With beta>0 a stale derivative would pass a post-blink jump through;
        after reset_derivative the jump must be low-passed instead."""
        def run(reset):
            f = OneEuroFilter(freq=60.0, mincutoff=1.0, beta=0.5, dcutoff=1.0)
            t = 0.0
            for i in range(20):                # moving fast before the blink
                f(float(i * 20), t=t)
                t += 1.0 / 60.0
            if reset:
                f.reset_derivative()
            t += 0.3                           # 300 ms blink gap
            return f(800.0, t=t)
        moved_with_reset    = run(True)
        moved_without_reset = run(False)
        assert moved_with_reset < moved_without_reset


class TestCalibLogJsonl:

    def test_log_roundtrips_through_eval_schema(self, tmp_path, monkeypatch):
        import calibrate
        monkeypatch.chdir(tmp_path)

        frames = [{"type": "frame", "corner_idx": 0, "corner_name": "Top-Left",
                   "target_px": [96, 54],
                   "ray_l_dir": [0.1, 0.0, -0.99],
                   "ray_r_dir": [0.12, 0.01, -0.99]}] * 3
        calibrate._write_calib_log(frames, 1920, 1080)

        logs = list((tmp_path / "logs").glob("calib_*.jsonl"))
        assert len(logs) == 1

        # parse exactly like eval_gaze.load_jsonl does
        session, frame_recs = {}, []
        for line in logs[0].read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("type") == "session_start":
                session = rec
            elif rec.get("type") == "frame" or "target_px" in rec:
                frame_recs.append(rec)
        assert session["screen_w"] == 1920 and session["screen_h"] == 1080
        assert len(frame_recs) == 3
        assert frame_recs[0]["ray_l_dir"][2] < 0

    def test_empty_log_writes_nothing(self, tmp_path, monkeypatch):
        import calibrate
        monkeypatch.chdir(tmp_path)
        calibrate._write_calib_log([], 1920, 1080)
        assert not (tmp_path / "logs").exists()
