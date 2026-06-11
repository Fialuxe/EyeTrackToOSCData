# =============================================================================
# file    : tests/test_geometry_v15.py
# role    : Regression tests for the v15 geometric core.
#
# Guards the three sign bugs fixed during v15 development (do not re-introduce):
#   1. F1: iris_gaze_from_ellipse must return the normal TOWARD the camera
#      (negative z for forward gaze), not its negation.
#   2. F3: apply_corneal_refraction must rotate the apparent gaze TOWARD the
#      optical axis (alpha_out = alpha/n), not away from it.
#   3. Calibration: _estimate_params_joint must use the tracker-stored
#      pre-kappa gaze_local — recomputing sphere-only gaze drives kappa_pitch
#      to its bound (the "kappa stuck at ±12°" bug).
#
# run: python -m pytest tests/ -v
# =============================================================================

import math
import pathlib
import sys

import numpy as np
import pytest

_PKG_DIR = pathlib.Path(__file__).resolve().parents[1] / "scr_webcam" / "gaze_tracker_v15"
sys.path.insert(0, str(_PKG_DIR))

import config                                              # noqa: E402
from geometry import (apply_corneal_refraction,            # noqa: E402
                      apply_kappa, apply_kappa_with_ocr,
                      _ellipse_to_conic, fuse_depth,
                      iris_gaze_from_ellipse, iris_sphere_gaze,
                      ray_to_screen_frac, screen_plane_from_physical)


# ── Helpers ───────────────────────────────────────────────────────────

FOCAL = 1000.0
IMG_W, IMG_H = 1280, 720
IMG_CX, IMG_CY = IMG_W / 2.0, IMG_H / 2.0


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return math.degrees(math.acos(np.clip(float(a @ b), -1.0, 1.0)))


def _project_points(pts_mm: np.ndarray) -> np.ndarray:
    """Pinhole projection of (N,3) camera-space mm points to pixels."""
    px = FOCAL * pts_mm[:, 0] / pts_mm[:, 2] + IMG_CX
    py = FOCAL * pts_mm[:, 1] / pts_mm[:, 2] + IMG_CY
    return np.stack([px, py], axis=1)


def _fit_conic(pts_px: np.ndarray):
    """Least-squares conic fit [A,B,C,D,E,F] through 2D points (SVD nullspace)."""
    x, y = pts_px[:, 0], pts_px[:, 1]
    M = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=1)
    _, _, vt = np.linalg.svd(M)
    return vt[-1]


def _conic_to_ellipse(coef):
    """Convert conic coefficients to (cx, cy, semi_a, semi_b, angle_deg).

    Convention matches geometry._ellipse_to_conic: semi_a = major semi-axis,
    angle_deg = orientation of the major axis.
    """
    A, B, C, D, E, F = coef
    M2 = np.array([[A, B / 2.0], [B / 2.0, C]])
    cx, cy = np.linalg.solve(2.0 * M2, [-D, -E])
    F0 = A * cx * cx + B * cx * cy + C * cy * cy + D * cx + E * cy + F
    evals, evecs = np.linalg.eigh(M2)
    # eigenvalues of M2 are 1/a^2 (smaller, major) and 1/b^2 (larger, minor)
    # after normalizing the conic so the constant term is -1
    semi = np.sqrt(-F0 / evals)
    i_major = int(np.argmax(semi))
    i_minor = 1 - i_major
    angle = math.degrees(math.atan2(evecs[1, i_major], evecs[0, i_major]))
    return cx, cy, float(semi[i_major]), float(semi[i_minor]), angle


def _make_iris_ellipse(C_eye_mm, gaze_dir, r_iris_mm=6.0, r_eye_mm=12.0, n_pts=64):
    """Project a 3D iris circle (center on the eye sphere, normal = gaze)
    and return fitted ellipse params (cx, cy, semi_a, semi_b, angle_deg)."""
    n = gaze_dir / np.linalg.norm(gaze_dir)
    P_iris = C_eye_mm + r_eye_mm * n
    # Orthonormal basis perpendicular to n
    u = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    th = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    circle = P_iris[None, :] + r_iris_mm * (np.cos(th)[:, None] * u[None, :]
                                            + np.sin(th)[:, None] * v[None, :])
    return _conic_to_ellipse(_fit_conic(_project_points(circle)))


# ── F1: iris ellipse 3D unprojection ─────────────────────────────────

class TestIrisGazeFromEllipse:

    def test_roundtrip_recovers_known_normal(self):
        """Project a circle with known normal, recover it from the ellipse."""
        C_eye = np.array([-30.0, 0.0, 612.0])
        yaw = math.radians(35.0)
        gaze_true = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])

        cx, cy, sa, sb, ang = _make_iris_ellipse(C_eye, gaze_true)
        assert sb / sa < config.ELLIPSE_UNPROJECT_ASPECT_MIN, "test geometry too circular"

        got = iris_gaze_from_ellipse(sa, sb, ang, cx, cy, C_eye, np.eye(3),
                                     FOCAL, IMG_CX, IMG_CY, r_eye_mm=12.0)
        assert got is not None
        assert _angle_deg(got, gaze_true) < 2.0

    def test_sign_convention_gaze_points_toward_camera(self):
        """Regression for bug 1 (returned -best_n): forward gaze has z < 0."""
        C_eye = np.array([-30.0, 0.0, 612.0])
        yaw = math.radians(35.0)
        gaze_true = np.array([math.sin(yaw), 0.0, -math.cos(yaw)])
        cx, cy, sa, sb, ang = _make_iris_ellipse(C_eye, gaze_true)

        got = iris_gaze_from_ellipse(sa, sb, ang, cx, cy, C_eye, np.eye(3),
                                     FOCAL, IMG_CX, IMG_CY, r_eye_mm=12.0)
        assert got is not None
        assert got[2] < 0.0, "gaze must point toward the camera (negative z)"
        toward_cam = -C_eye / np.linalg.norm(C_eye)
        assert float(got @ toward_cam) > 0.0

    def test_pitch_tilt_roundtrip(self):
        """Same roundtrip for a vertically tilted gaze."""
        C_eye = np.array([20.0, -10.0, 580.0])
        pitch = math.radians(32.0)
        gaze_true = np.array([0.0, math.sin(pitch), -math.cos(pitch)])
        cx, cy, sa, sb, ang = _make_iris_ellipse(C_eye, gaze_true)
        assert sb / sa < config.ELLIPSE_UNPROJECT_ASPECT_MIN

        got = iris_gaze_from_ellipse(sa, sb, ang, cx, cy, C_eye, np.eye(3),
                                     FOCAL, IMG_CX, IMG_CY, r_eye_mm=12.0)
        assert got is not None
        assert _angle_deg(got, gaze_true) < 2.0

    def test_near_circular_falls_back_to_none(self):
        """aspect > ELLIPSE_UNPROJECT_ASPECT_MIN is ill-conditioned → None."""
        got = iris_gaze_from_ellipse(20.0, 19.0, 0.0, IMG_CX, IMG_CY,
                                     np.array([0.0, 0.0, 600.0]), np.eye(3),
                                     FOCAL, IMG_CX, IMG_CY, r_eye_mm=12.0)
        assert got is None

    def test_degenerate_axes_return_none(self):
        got = iris_gaze_from_ellipse(0.5, 0.4, 0.0, IMG_CX, IMG_CY,
                                     np.array([0.0, 0.0, 600.0]), np.eye(3),
                                     FOCAL, IMG_CX, IMG_CY, r_eye_mm=12.0)
        assert got is None


class TestEllipseToConic:

    def test_points_on_ellipse_satisfy_conic(self):
        cx, cy, a, b, ang = 320.0, 240.0, 40.0, 25.0, 30.0
        conic = _ellipse_to_conic(cx, cy, a, b, ang)
        th = math.radians(ang)
        for t in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            x = cx + a * math.cos(t) * math.cos(th) - b * math.sin(t) * math.sin(th)
            y = cy + a * math.cos(t) * math.sin(th) + b * math.sin(t) * math.cos(th)
            p = np.array([x, y, 1.0])
            assert abs(float(p @ conic @ p)) < 1e-6


# ── F3: corneal refraction ────────────────────────────────────────────

class TestCornealRefraction:

    R_HEAD = np.eye(3)  # optical axis = -z

    def test_on_axis_gaze_unchanged(self):
        d = np.array([0.0, 0.0, -1.0])
        got = apply_corneal_refraction(d, self.R_HEAD)
        assert _angle_deg(got, d) < 1e-6

    def test_rotates_toward_optical_axis(self):
        """Regression for bug 2 (cos(-delta)): correction reduces the angle."""
        alpha = math.radians(20.0)
        d_app = np.array([math.sin(alpha), 0.0, -math.cos(alpha)])
        got = apply_corneal_refraction(d_app, self.R_HEAD)
        axis = np.array([0.0, 0.0, -1.0])
        assert _angle_deg(got, axis) < _angle_deg(d_app, axis)

    def test_snell_linearized_magnitude(self):
        """alpha_out = alpha / n for the linearized single-surface model."""
        n = config.CORNEA_N
        for alpha_deg in (5.0, 15.0, 25.0):
            alpha = math.radians(alpha_deg)
            d_app = np.array([math.sin(alpha), 0.0, -math.cos(alpha)])
            got = apply_corneal_refraction(d_app, self.R_HEAD)
            axis = np.array([0.0, 0.0, -1.0])
            assert _angle_deg(got, axis) == pytest.approx(alpha_deg / n, abs=1e-6)

    def test_respects_head_rotation(self):
        """Optical axis follows R_head; gaze parallel to it stays unchanged."""
        yaw = math.radians(25.0)
        R_head = np.array([[ math.cos(yaw), 0.0, math.sin(yaw)],
                           [0.0,            1.0, 0.0           ],
                           [-math.sin(yaw), 0.0, math.cos(yaw)]])
        d = -R_head[:, 2]
        got = apply_corneal_refraction(d, R_head)
        assert _angle_deg(got, d) < 1e-6


# ── F5: OCR-aware kappa ───────────────────────────────────────────────

class TestKappa:

    D = np.array([0.0, 0.0, -1.0])

    def test_apply_kappa_yaw_only(self):
        got = apply_kappa(self.D, 5.0, 0.0)
        k = math.radians(5.0)
        expect = np.array([-math.sin(k), 0.0, -math.cos(k)])
        np.testing.assert_allclose(got, expect, atol=1e-12)

    def test_apply_kappa_preserves_norm(self):
        got = apply_kappa(np.array([0.2, -0.1, -0.97]), 4.0, -3.0)
        assert np.linalg.norm(got) == pytest.approx(
            np.linalg.norm([0.2, -0.1, -0.97]), abs=1e-12)

    def test_ocr_zero_roll_equals_plain_kappa(self):
        got = apply_kappa_with_ocr(self.D, 3.0, 1.0, head_roll_deg=0.0)
        expect = apply_kappa(self.D, 3.0, 1.0)
        np.testing.assert_allclose(got, expect, atol=1e-12)

    def test_ocr_zero_gain_equals_plain_kappa(self):
        got = apply_kappa_with_ocr(self.D, 3.0, 1.0, head_roll_deg=30.0, ocr_gain=0.0)
        expect = apply_kappa(self.D, 3.0, 1.0)
        np.testing.assert_allclose(got, expect, atol=1e-12)

    def test_ocr_rotates_kappa_vector(self):
        """Effective kappa = (ky, kp) rotated by -gain*roll around the Z axis."""
        ky, kp, roll, gain = 3.0, 1.0, 10.0, config.OCR_GAIN
        ocr = math.radians(-gain * roll)
        ky_eff = ky * math.cos(ocr) - kp * math.sin(ocr)
        kp_eff = ky * math.sin(ocr) + kp * math.cos(ocr)
        got = apply_kappa_with_ocr(self.D, ky, kp, head_roll_deg=roll)
        expect = apply_kappa(self.D, ky_eff, kp_eff)
        np.testing.assert_allclose(got, expect, atol=1e-12)
        # magnitude of the kappa offset is preserved by the OCR rotation
        assert math.hypot(ky_eff, kp_eff) == pytest.approx(math.hypot(ky, kp), abs=1e-12)


# ── Screen geometry ───────────────────────────────────────────────────

class TestRayToScreen:

    def setup_method(self):
        self.P_TL, self.e_x, self.e_y, self.W_mm, self.H_mm = \
            screen_plane_from_physical(24.0, 16, 9, bezel_mm=15.0, depth_mm=8.0)
        n = np.cross(self.e_x / np.linalg.norm(self.e_x),
                     self.e_y / np.linalg.norm(self.e_y))
        self.n_dir = n / np.linalg.norm(n)

    def test_ray_at_screen_centre(self):
        origin = np.array([0.0, 0.0, 600.0])
        target = self.P_TL + 0.5 * self.e_x + 0.5 * self.e_y
        d = target - origin
        d /= np.linalg.norm(d)
        frac = ray_to_screen_frac(origin, d, self.P_TL, self.e_x, self.e_y, self.n_dir)
        assert frac is not None
        assert frac[0] == pytest.approx(0.5, abs=1e-9)
        assert frac[1] == pytest.approx(0.5, abs=1e-9)

    def test_ray_at_corners(self):
        origin = np.array([-25.0, 10.0, 550.0])
        for tx, ty in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.25, 0.75)]:
            target = self.P_TL + tx * self.e_x + ty * self.e_y
            d = target - origin
            d /= np.linalg.norm(d)
            frac = ray_to_screen_frac(origin, d, self.P_TL, self.e_x, self.e_y, self.n_dir)
            assert frac is not None
            assert frac[0] == pytest.approx(tx, abs=1e-9)
            assert frac[1] == pytest.approx(ty, abs=1e-9)

    def test_ray_pointing_away_returns_none(self):
        origin = np.array([0.0, 0.0, 600.0])
        d = np.array([0.0, 0.0, 1.0])   # away from the screen
        assert ray_to_screen_frac(origin, d, self.P_TL, self.e_x, self.e_y,
                                  self.n_dir) is None

    def test_parallel_ray_returns_none(self):
        origin = np.array([0.0, 0.0, 600.0])
        d = np.array([1.0, 0.0, 0.0])   # parallel to the screen plane
        assert ray_to_screen_frac(origin, d, self.P_TL, self.e_x, self.e_y,
                                  self.n_dir) is None


class TestFuseDepth:

    def test_all_sources_equal(self):
        assert fuse_depth(600.0, 600.0, 600.0, 600.0, yaw_deg=0.0,
                          nose_z=600.0) == pytest.approx(600.0)

    def test_missing_iris_sources(self):
        assert fuse_depth(600.0, 600.0, None, None, yaw_deg=0.0) == pytest.approx(600.0)

    def test_result_within_input_range(self):
        z = fuse_depth(620.0, 590.0, 605.0, 610.0, yaw_deg=10.0, nose_z=580.0)
        assert 580.0 < z < 620.0

    def test_iod_downweighted_at_large_yaw(self):
        """At high yaw the IOD source (foreshortened) must lose influence."""
        z_frontal = fuse_depth(700.0, 600.0, 600.0, 600.0, yaw_deg=0.0)
        z_turned  = fuse_depth(700.0, 600.0, 600.0, 600.0, yaw_deg=75.0)
        assert z_turned < z_frontal


# ── Sphere model sanity ───────────────────────────────────────────────

class TestIrisSphereGaze:

    def test_frontal_iris_gives_near_frontal_gaze(self):
        """Iris exactly at the sphere's camera-facing pole → gaze ≈ toward camera."""
        Z = 600.0
        r_eye = 12.0
        sock = np.array([[IMG_CX, IMG_CY, 0.0]] * 4)   # socket on optical axis
        C = np.array([0.0, 0.0, Z + r_eye])
        iris_3d = C + r_eye * np.array([0.0, 0.0, -1.0])
        iris_px = (FOCAL * iris_3d[0] / iris_3d[2] + IMG_CX,
                   FOCAL * iris_3d[1] / iris_3d[2] + IMG_CY)
        res = iris_sphere_gaze(iris_px[0], iris_px[1], sock, 12.0, np.eye(3),
                               Z, IMG_W, IMG_H, focal=FOCAL, r_eye_mm=r_eye)
        assert res is not None
        yaw_deg, pitch_deg, gaze_cam, _, C_got = res
        assert abs(yaw_deg) < 1.0 and abs(pitch_deg) < 1.0
        assert gaze_cam[2] < 0.0
        np.testing.assert_allclose(C_got, C, atol=1e-6)


# ── Calibration: joint kappa fit consistency ─────────────────────────

class TestEstimateParamsJoint:
    """Regression for the 'kappa_pitch stuck at its ±12° bound' bug.

    The residual must use the tracker-stored pre-kappa gaze_local. We
    synthesize samples whose stored gaze_local needs kappa=(5°, -2°) to hit
    the targets; if the residual recomputed sphere-only gaze instead (the
    old bug), the fit would return kappa ≈ 0 or run into a bound.
    """

    KY_TRUE, KP_TRUE = 5.0, -2.0
    R_EYE_TRUE = 12.0
    Z_TRUE = 600.0

    def _make_samples(self, g_yaw=1.0, g_pitch=1.0):
        import calibrate

        P_TL, e_x, e_y, _, _ = screen_plane_from_physical(24.0, 16, 9, 15.0, 8.0)
        n_dir = np.cross(e_x / np.linalg.norm(e_x), e_y / np.linalg.norm(e_y))
        n_dir /= np.linalg.norm(n_dir)

        R_head = np.eye(3)
        sock_px = np.array([IMG_CX + FOCAL * (-30.0) / self.Z_TRUE, IMG_CY])
        sock_3d = np.array([[sock_px[0], sock_px[1], 0.0]] * 4)
        socket_mm = np.array([-30.0, 0.0, self.Z_TRUE])
        C_mm = socket_mm + R_head[:, 2] * self.R_EYE_TRUE

        iod_px = FOCAL * config.IOD_MM / self.Z_TRUE   # consistent with IOD_MM

        ky_r = math.radians(self.KY_TRUE)
        kp_r = math.radians(self.KP_TRUE)
        Ry = np.array([[ math.cos(ky_r), 0, math.sin(ky_r)],
                       [0, 1, 0],
                       [-math.sin(ky_r), 0, math.cos(ky_r)]])
        Rx = np.array([[1, 0, 0],
                       [0, math.cos(kp_r), -math.sin(kp_r)],
                       [0, math.sin(kp_r),  math.cos(kp_r)]])

        samples = []
        targets = [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9),
                   (0.5, 0.1), (0.5, 0.9)]
        for tx, ty in targets:
            T = P_TL + tx * e_x + ty * e_y
            gc_true = T - C_mm
            gc_true /= np.linalg.norm(gc_true)          # post-kappa visual axis
            gl_gain = Ry.T @ Rx.T @ gc_true             # pre-kappa, post-gain
            # invert the angular gains → pre-gain direction the tracker stores
            yaw_g = math.degrees(math.atan2(gl_gain[0], -gl_gain[2]))
            pit_g = math.degrees(math.atan2(gl_gain[1],
                                            math.hypot(gl_gain[0], gl_gain[2])))
            y0 = math.radians(yaw_g / g_yaw)
            p0 = math.radians(pit_g / g_pitch)
            gaze_local = np.array([math.sin(y0) * math.cos(p0),
                                   math.sin(p0),
                                   -math.cos(y0) * math.cos(p0)])

            iris_3d = C_mm + self.R_EYE_TRUE * gc_true
            iris_px = (FOCAL * iris_3d[0] / iris_3d[2] + IMG_CX,
                       FOCAL * iris_3d[1] / iris_3d[2] + IMG_CY)

            for eye in ("L", "R"):
                samples.append({
                    "eye":        eye,
                    "tx":         tx,
                    "ty":         ty,
                    "iris_cx":    iris_px[0],
                    "iris_cy":    iris_px[1],
                    "iris_r":     12.0,
                    "sock_3d":    sock_3d,
                    "R_head":     R_head,
                    "Z_mm":       self.Z_TRUE,
                    "Z_sources":  {"face": self.Z_TRUE, "iris_l": self.Z_TRUE,
                                   "iris_r": self.Z_TRUE, "nose": self.Z_TRUE},
                    "yaw_deg":    0.0,
                    "pitch_deg":  0.0,
                    "iod_px":     iod_px,
                    "img_w":      IMG_W,
                    "img_h":      IMG_H,
                    "focal":      FOCAL,
                    "gaze_local": gaze_local,
                })
        return calibrate, samples, P_TL, e_x, e_y

    def test_recovers_true_kappa_and_stays_off_bounds(self):
        calibrate, samples, P_TL, e_x, e_y = self._make_samples()
        result = calibrate._estimate_params_joint(samples, P_TL, e_x, e_y)
        assert result is not None

        for tag in ("l", "r"):
            ky = result[f"kappa_yaw_{tag}"]
            kp = result[f"kappa_pitch_{tag}"]
            assert ky == pytest.approx(self.KY_TRUE, abs=0.7)
            assert kp == pytest.approx(self.KP_TRUE, abs=0.7)
            # The old bug drove kappa to the ±12° optimisation bound
            assert abs(ky) < 11.5 and abs(kp) < 11.5
            # unity gains in the synthetic data must come back as ~1
            assert result[f"gain_yaw_{tag}"]   == pytest.approx(1.0, abs=0.05)
            assert result[f"gain_pitch_{tag}"] == pytest.approx(1.0, abs=0.05)

    def test_recovers_angular_gain(self):
        """v16: a pipeline gain bias (like the one F3 was masking) must land
        in the gain parameters, not rail kappa to its bounds."""
        calibrate, samples, P_TL, e_x, e_y = self._make_samples(g_yaw=0.75,
                                                                g_pitch=0.85)
        result = calibrate._estimate_params_joint(samples, P_TL, e_x, e_y)
        assert result is not None
        for tag in ("l", "r"):
            assert result[f"gain_yaw_{tag}"]   == pytest.approx(0.75, abs=0.05)
            assert result[f"gain_pitch_{tag}"] == pytest.approx(0.85, abs=0.05)
            assert abs(result[f"kappa_yaw_{tag}"])   < 11.5
            assert abs(result[f"kappa_pitch_{tag}"]) < 11.5

    def test_iod_recovered_near_truth(self):
        calibrate, samples, P_TL, e_x, e_y = self._make_samples()
        result = calibrate._estimate_params_joint(samples, P_TL, e_x, e_y)
        assert result is not None
        assert result["iod_mm"] == pytest.approx(config.IOD_MM, abs=10.0)
