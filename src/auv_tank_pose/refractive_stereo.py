"""
Refractive geometry, flat-port image warping, & 6D pose estimation for two
underwater cameras placed at inner diagonal corners of a water tank.

Supports:
1. Dome-port / in-water effective pinhole model (`port_type="dome_port"`)
2. Flat-port waterproof housing model (`port_type="flat_port"`):
   Exact multi-layer Snell's law ray tracing (Air -> Glass viewport -> Water)
   with optional in-air lens radial/tangential distortion (`dist_coeffs`),
   strict physical domain validation (rejecting behind-port / TIR points),
   and occlusion-aware RGB-D pinhole-to-flatport image warping.
3. Dual-camera relative extrinsics T_{C2 <- C1} and world alignment T_{W <- Ci}.
4. Singularity-safe ray triangulation & observability-checked Multi-View / Monocular Refractive 6D PnP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import warnings

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)


def _undistort_to_normalized(uv: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Pixel -> ideal normalized coordinates with a converged iterative undistortion (OpenCV 4 & 5)."""
    pts = np.ascontiguousarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    if hasattr(cv2, "undistortPointsIter"):  # OpenCV 4.x
        out = cv2.undistortPointsIter(pts, K, dist, None, None, _UNDISTORT_CRITERIA)
    else:  # OpenCV >= 5.x
        out = cv2.undistortPoints(pts, K, dist, criteria=_UNDISTORT_CRITERIA)
    return out.reshape(-1, 2)


def check_distortion_monotonic(
    K: np.ndarray,
    dist: Optional[np.ndarray],
    image_size: Tuple[int, int],
    margin: float = 1.05,
) -> Tuple[bool, Optional[float]]:
    """
    Verify that the radial + tangential OpenCV lens distortion model is strictly monotonic (invertible)
    across the full image sensor plus `margin` (WP5.2).

    Supports both 5-coefficient (k1, k2, p1, p2, k3) and 8-coefficient rational (k1..k6) models.
    Returns `(is_monotonic, first_fold_radius_or_None)` where radius is undistorted normalized radius `r`.
    """
    if dist is None:
        return True, None
    d = np.asarray(dist, dtype=np.float64).ravel()
    if d.size == 0 or not np.any(np.abs(d) > 1e-12):
        return True, None
    coeffs = np.zeros(8, dtype=np.float64)
    coeffs[: min(8, d.size)] = d[: min(8, d.size)]
    k1, k2, p1, p2, k3, k4, k5, k6 = coeffs

    K = np.asarray(K, dtype=np.float64)
    W, H = int(image_size[0]), int(image_size[1])
    corners = np.array([[0.0, 0.0], [W - 1.0, 0.0], [W - 1.0, H - 1.0], [0.0, H - 1.0]], dtype=np.float64)
    xn_c = (corners[:, 0] - K[0, 2]) / K[0, 0]
    yn_c = (corners[:, 1] - K[1, 2]) / K[1, 1]
    r_corner_d = float(np.max(np.hypot(xn_c, yn_c)))

    # 1) Dense 1D radial monotonicity check r -> r_d(r)
    rs = np.linspace(0.0, 4.0, 40001)
    s = rs * rs
    num = 1.0 + s * (k1 + s * (k2 + s * k3))
    den = 1.0 + s * (k4 + s * (k5 + s * k6))
    bad_den = den <= 1e-6
    if np.any(bad_den):
        first_bad = int(np.argmax(bad_den))
        if first_bad == 0:
            return False, 0.0
        rs = rs[:first_bad]
        num = num[:first_bad]
        den = den[:first_bad]

    rds = rs * (num / den)
    dr = np.diff(rds)
    non_inc = dr <= 0.0
    if np.any(non_inc):
        fold_idx = int(np.argmax(non_inc))
        r_fold = float(rs[fold_idx])
        mono_rds = rds[: fold_idx + 1]
    else:
        r_fold = None
        mono_rds = rds

    if float(np.max(mono_rds)) < r_corner_d:
        return False, (r_fold if r_fold is not None else float(rs[-1]))

    r_max = float(rs[int(np.argmax(mono_rds >= r_corner_d))])
    r_limit = float(margin) * r_max
    if r_fold is not None and r_fold <= r_limit:
        return False, r_fold

    # 2) Full 2D Jacobian determinant check (covers tangential p1, p2 as well as radial terms)
    g1d = np.linspace(-r_limit, r_limit, 121)
    gx, gy = np.meshgrid(g1d, g1d)
    rg = np.hypot(gx, gy)
    mask = rg <= r_limit
    x = gx[mask]
    y = gy[mask]
    r2 = x * x + y * y
    num2 = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    den2 = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
    if np.any(den2 <= 1e-6):
        return False, float(np.min(rg[mask][den2 <= 1e-6]))
    c = num2 / den2
    dnum = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2)
    dden = k4 + r2 * (2.0 * k5 + 3.0 * k6 * r2)
    dc = (dnum * den2 - num2 * dden) / (den2 * den2)

    dxd_dx = c + 2.0 * x * x * dc + 2.0 * p1 * y + 6.0 * p2 * x
    dxd_dy = 2.0 * x * y * dc + 2.0 * p1 * x + 2.0 * p2 * y
    dyd_dx = dxd_dy
    dyd_dy = c + 2.0 * y * y * dc + 6.0 * p1 * y + 2.0 * p2 * x
    det_j = dxd_dx * dyd_dy - dxd_dy * dyd_dx
    if np.any(det_j <= 0.0):
        return False, float(np.min(rg[mask][det_j <= 0.0]))

    return True, None


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norm, 1e-12, None)


def snell_refract(
    incident_unit: np.ndarray,
    normal_unit: np.ndarray,
    n1: float,
    n2: float,
    allow_nan: bool = True,
) -> np.ndarray:
    """Vector Snell's law refraction from medium n1 into medium n2 (requiring positive forward incidence)."""
    cos_i = np.sum(incident_unit * normal_unit, axis=-1, keepdims=True)
    eta = n1 / n2
    sin2_t = eta * eta * np.clip(1.0 - cos_i * cos_i, 0.0, None)
    invalid = (cos_i <= 1e-8) | (sin2_t >= 1.0 - 1e-12)
    if np.any(invalid):
        if not allow_nan:
            raise ValueError("Total internal reflection or backward incidence encountered in viewport ray tracing.")
        cos_t = np.sqrt(np.clip(1.0 - sin2_t, 0.0, None))
        refracted = _normalize(eta * incident_unit + (cos_t - eta * cos_i) * normal_unit)
        return np.where(invalid, np.nan, refracted)
    cos_t = np.sqrt(1.0 - sin2_t)
    refracted = eta * incident_unit + (cos_t - eta * cos_i) * normal_unit
    return _normalize(refracted)


def look_at_extrinsics(
    cam_pos_world: np.ndarray,
    target_world: np.ndarray,
    up_world: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> np.ndarray:
    """
    Construct T_{W <- C} (4x4 camera-to-world matrix) using OpenCV camera convention:
    +Z forward (optical axis), +X right, +Y down.
    """
    cam_pos = np.asarray(cam_pos_world, dtype=np.float64)
    target = np.asarray(target_world, dtype=np.float64)
    up = np.asarray(up_world, dtype=np.float64)

    z_axis = _normalize(target - cam_pos)
    x_axis = _normalize(np.cross(z_axis, up))
    y_axis = _normalize(np.cross(z_axis, x_axis))

    T_w_c = np.eye(4, dtype=np.float64)
    T_w_c[:3, 0] = x_axis
    T_w_c[:3, 1] = y_axis
    T_w_c[:3, 2] = z_axis
    T_w_c[:3, 3] = cam_pos
    return T_w_c


def compute_relative_extrinsics(T_w_c1: np.ndarray, T_w_c2: np.ndarray) -> np.ndarray:
    """Compute T_{C2 <- C1} = (T_{W <- C2})^{-1} @ T_{W <- C1}."""
    return np.linalg.inv(T_w_c2) @ T_w_c1


@dataclass
class SubmergedCamera:
    """Camera model for an underwater camera inside a waterproof housing (OpenCV +X right, +Y down, +Z forward)."""

    K: np.ndarray
    T_w_c: np.ndarray
    port_type: str = "flat_port"
    port_distance_m: float = 0.008
    port_glass_thickness_m: float = 0.005
    port_normal_cam: Optional[np.ndarray] = None
    n_air: float = 1.0003
    n_glass: float = 1.5200
    n_water: float = 1.3330
    dist_coeffs: Optional[np.ndarray] = None
    clear_aperture_radius_m: Optional[float] = None
    image_size: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64)
        self.K_inv = np.linalg.inv(self.K)
        self.T_w_c = np.asarray(self.T_w_c, dtype=np.float64)
        self.T_c_w = np.linalg.inv(self.T_w_c)
        if self.port_normal_cam is None:
            self.port_normal_cam = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            self.port_normal_cam = _normalize(np.asarray(self.port_normal_cam, dtype=np.float64))
        if self.dist_coeffs is not None:
            dc = np.asarray(self.dist_coeffs, dtype=np.float64).ravel()
            self.dist_coeffs = dc if np.any(np.abs(dc) > 1e-12) else None
        if self.image_size is not None and self.dist_coeffs is not None:
            ok_mono, r_fold = check_distortion_monotonic(self.K, self.dist_coeffs, self.image_size)
            if not ok_mono:
                warnings.warn(
                    f"Lens distortion coefficients {self.dist_coeffs.tolist()} fold back at normalized radius "
                    f"r={r_fold:.4f} inside image_size={self.image_size}; undistortion is non-invertible!",
                    UserWarning,
                    stacklevel=2,
                )
        self._ray_grid_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _pixels_to_air_dirs(self, uv: np.ndarray) -> np.ndarray:
        orig_shape = uv.shape[:-1]
        uv_2d = uv.reshape(-1, 2)
        if self.dist_coeffs is not None:
            undist = _undistort_to_normalized(uv_2d, self.K, self.dist_coeffs)
            hom = np.concatenate([undist, np.ones((len(uv_2d), 1), dtype=np.float64)], axis=-1)
            d_air = _normalize(hom)
        else:
            hom = np.concatenate([uv_2d, np.ones((len(uv_2d), 1), dtype=np.float64)], axis=-1)
            d_air = _normalize(hom @ self.K_inv.T)
        return d_air.reshape(*orig_shape, 3)

    def _air_dirs_to_pixels(self, d_air: np.ndarray) -> np.ndarray:
        valid_z = d_air[:, 2] > 1e-7
        out = np.full((len(d_air), 2), np.nan, dtype=np.float64)
        if not np.any(valid_z):
            return out
        da = d_air[valid_z]
        xn = da[:, 0] / da[:, 2]
        yn = da[:, 1] / da[:, 2]
        if self.dist_coeffs is not None:
            pts3 = np.column_stack([xn, yn, np.ones_like(xn)])
            proj, _ = cv2.projectPoints(pts3, np.zeros(3), np.zeros(3), self.K, self.dist_coeffs)
            out[valid_z] = proj.reshape(-1, 2)
        else:
            out[valid_z, 0] = self.K[0, 0] * xn + self.K[0, 2]
            out[valid_z, 1] = self.K[1, 1] * yn + self.K[1, 2]
        return out

    def pixel_to_water_ray_cam(self, uv: np.ndarray, force_pinhole: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Back-project 2D pixel(s) uv (..., 2) to 3D ray(s) (origin_cam, dir_cam) in water."""
        uv = np.asarray(uv, dtype=np.float64)
        d_air = self._pixels_to_air_dirs(uv)

        if force_pinhole or self.port_type == "dome_port":
            return np.zeros_like(d_air), d_air

        n_c = self.port_normal_cam
        cos_air = np.sum(d_air * n_c, axis=-1, keepdims=True)
        valid_air = cos_air > 1e-6
        p_inner = np.where(valid_air, (self.port_distance_m / np.where(valid_air, cos_air, 1.0)) * d_air, np.nan)

        d_glass = snell_refract(d_air, n_c, self.n_air, self.n_glass, allow_nan=True)
        cos_glass = np.sum(d_glass * n_c, axis=-1, keepdims=True)
        p_outer = p_inner + (self.port_glass_thickness_m / np.clip(cos_glass, 1e-8, None)) * d_glass

        if self.clear_aperture_radius_m is not None:
            rad_outer = np.linalg.norm(p_outer - np.sum(p_outer * n_c, axis=-1, keepdims=True) * n_c, axis=-1, keepdims=True)
            p_outer = np.where(rad_outer <= self.clear_aperture_radius_m, p_outer, np.nan)

        d_water = snell_refract(d_glass, n_c, self.n_glass, self.n_water, allow_nan=True)
        d_water = np.where(np.isnan(p_outer), np.nan, d_water)
        return p_outer, d_water

    def pixel_to_water_ray_world(self, uv: np.ndarray, force_pinhole: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Back-project 2D pixel(s) uv (..., 2) to 3D water ray(s) (origin_world, dir_world)."""
        o_c, d_c = self.pixel_to_water_ray_cam(uv, force_pinhole=force_pinhole)
        R_wc = self.T_w_c[:3, :3]
        t_wc = self.T_w_c[:3, 3]
        return o_c @ R_wc.T + t_wc, d_c @ R_wc.T

    def project_cam_point(
        self,
        pts_cam: np.ndarray,
        force_pinhole: bool = False,
        return_valid: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """
        Forward-project 3D underwater points in camera frame (N, 3) to 2D pixels (N, 2).
        Points behind the camera or inside the air/glass housing (z_water <= 0) return NaN (and valid=False).
        """
        pts_c = np.atleast_2d(np.asarray(pts_cam, dtype=np.float64))
        N = len(pts_c)
        out_uv = np.full((N, 2), np.nan, dtype=np.float64)

        if force_pinhole or self.port_type == "dome_port":
            valid = np.all(np.isfinite(pts_c), axis=1) & (pts_c[:, 2] > 1e-4)
            if np.any(valid):
                out_uv[valid] = self._air_dirs_to_pixels(_normalize(pts_c[valid]))
                valid &= np.all(np.isfinite(out_uv), axis=1)
            return (out_uv, valid) if return_valid else out_uv

        n_c = self.port_normal_cam
        d0 = self.port_distance_m
        dg = self.port_glass_thickness_m
        z_total = pts_c @ n_c
        dw_full = z_total - (d0 + dg)

        # Strict physical domain: target MUST lie in water outside outer glass face!
        valid = np.all(np.isfinite(pts_c), axis=1) & (dw_full > 1e-5)
        if not np.any(valid):
            return (out_uv, valid) if return_valid else out_uv

        pv = pts_c[valid]
        zv = z_total[valid]
        dw = dw_full[valid]
        radial_vec = pv - zv[:, None] * n_c
        r_total = np.linalg.norm(radial_vec, axis=1)
        r_hat = np.where(r_total[:, None] > 1e-12, radial_vec / np.clip(r_total[:, None], 1e-12, None), 0.0)

        # Maximum u = tan(alpha_air) before TIR at air->water (only relevant if n_air > n_water, else bounded by 89 deg)
        max_sin_a = min(0.9995, self.n_glass / self.n_air - 1e-6, self.n_water / self.n_air - 1e-6)
        u_max = max_sin_a / np.sqrt(max(1.0 - max_sin_a * max_sin_a, 1e-8))
        u = np.clip(r_total / np.clip(zv, 1e-4, None), 0.0, u_max)

        f_val = np.zeros_like(u)
        for _ in range(16):
            sin_a = u / np.sqrt(1.0 + u * u)
            sin_g = (self.n_air / self.n_glass) * sin_a
            sin_w = (self.n_air / self.n_water) * sin_a

            cos_g = np.sqrt(np.clip(1.0 - sin_g * sin_g, 1e-12, None))
            cos_w = np.sqrt(np.clip(1.0 - sin_w * sin_w, 1e-12, None))
            tan_g = sin_g / cos_g
            tan_w = sin_w / cos_w

            f_val = d0 * u + dg * tan_g + dw * tan_w - r_total
            dsina_du = (1.0 + u * u) ** (-1.5)
            df_du = (
                d0
                + dg * (self.n_air / self.n_glass) * (cos_g**-3.0) * dsina_du
                + dw * (self.n_air / self.n_water) * (cos_w**-3.0) * dsina_du
            )
            step = f_val / df_du
            u = np.clip(u - step, 0.0, u_max)
            if np.max(np.abs(step)) < 1e-13:
                break

        # Recompute exact closure error and optional aperture bound
        sin_a = u / np.sqrt(1.0 + u * u)
        tan_g = ((self.n_air / self.n_glass) * sin_a) / np.sqrt(np.clip(1.0 - ((self.n_air / self.n_glass) * sin_a) ** 2, 1e-12, None))
        tan_w = ((self.n_air / self.n_water) * sin_a) / np.sqrt(np.clip(1.0 - ((self.n_air / self.n_water) * sin_a) ** 2, 1e-12, None))
        r_outer = d0 * u + dg * tan_g
        closure_err = np.abs(r_outer + dw * tan_w - r_total)
        conv_ok = closure_err < 1e-6
        if self.clear_aperture_radius_m is not None:
            conv_ok &= r_outer <= self.clear_aperture_radius_m

        d_air = _normalize(n_c[None, :] + u[:, None] * r_hat)
        uv_sub = self._air_dirs_to_pixels(d_air)
        conv_ok &= np.all(np.isfinite(uv_sub), axis=1)
        uv_sub[~conv_ok] = np.nan

        out_uv[valid] = uv_sub
        valid_idx = np.where(valid)[0]
        valid[valid_idx[~conv_ok]] = False
        return (out_uv, valid) if return_valid else out_uv

    def project_world_point(
        self,
        pts_world: np.ndarray,
        force_pinhole: bool = False,
        return_valid: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
        """Forward-project 3D underwater world points (N, 3) to 2D image coordinates (N, 2)."""
        pts_w = np.atleast_2d(np.asarray(pts_world, dtype=np.float64))
        pts_c = (pts_w - self.T_w_c[:3, 3]) @ self.T_w_c[:3, :3]
        return self.project_cam_point(pts_c, force_pinhole=force_pinhole, return_valid=return_valid)

    def warp_pinhole_rgbd_to_flatport(
        self,
        rgb_pinhole: np.ndarray,
        depth_z_pinhole: np.ndarray,
        K_pinhole: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Convert an underwater pinhole render (RGB + Z-depth from Isaac Sim) into a Flat-Port
        housing image via front-most ray-surface search and discontinuity-aware sampling.
        Note: Single-center RGB-D synthesis cannot recover background occluded behind near obstacles.
        """
        if self.port_type == "dome_port":
            return rgb_pinhole.copy()

        H, W = rgb_pinhole.shape[:2]
        K_src = self.K if K_pinhole is None else np.asarray(K_pinhole, dtype=np.float64)
        fx_s, fy_s, cx_s, cy_s = np.float32(K_src[0, 0]), np.float32(K_src[1, 1]), np.float32(K_src[0, 2]), np.float32(K_src[1, 2])

        key_hw = (H, W)
        if key_hw not in self._ray_grid_cache:
            grid_u, grid_v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            uv_flat = np.stack([grid_u, grid_v], axis=-1)
            o_c64, d_c64 = self.pixel_to_water_ray_cam(uv_flat, force_pinhole=False)
            self._ray_grid_cache[key_hw] = (o_c64.astype(np.float32), d_c64.astype(np.float32))
        o_c, d_c = self._ray_grid_cache[key_hw]

        valid_d = np.isfinite(depth_z_pinhole) & (depth_z_pinhole > 0.04)
        fallback_z = float(np.nanmedian(depth_z_pinhole[valid_d])) if np.any(valid_d) else 2.5
        z_clean = np.where(valid_d, depth_z_pinhole, fallback_z).astype(np.float32)

        k3 = np.ones((3, 3), np.uint8)
        z_jump = (cv2.dilate(z_clean, k3) - cv2.erode(z_clean, k3)) > np.float32(0.05)

        z_min_global = float(np.min(z_clean))
        z_max_global = float(np.max(z_clean))
        oz = o_c[:, :, 2]
        inv_dz = np.float32(1.0) / np.maximum(d_c[:, :, 2], np.float32(1e-5))
        ox, oy = o_c[:, :, 0], o_c[:, :, 1]
        dx, dy = d_c[:, :, 0], d_c[:, :, 1]

        if z_max_global - z_min_global > 0.05:
            z_est = np.full((H, W), z_max_global, dtype=np.float32)
            # Fast float32 front-most sweep (6 planes covering foreground-to-background)
            for z_probe in np.linspace(z_max_global, max(z_min_global, float(oz.max()) + 0.02), 6, dtype=np.float32):
                s_p = np.clip((z_probe - oz) * inv_dz, np.float32(0.01), np.float32(25.0))
                z_p = oz + s_p * d_c[:, :, 2]
                inv_zp = np.float32(1.0) / np.maximum(z_p, np.float32(1e-4))
                up = fx_s * (ox + s_p * dx) * inv_zp + cx_s
                vp = fy_s * (oy + s_p * dy) * inv_zp + cy_s
                zb = cv2.remap(z_clean, up, vp, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
                hit_fg = np.abs(zb - z_probe) <= max(np.float32(0.18) * z_probe, np.float32(0.12))
                z_est = np.where(hit_fg, zb, z_est)
        else:
            z_est = np.full((H, W), fallback_z, dtype=np.float32)

        u_src = np.empty((H, W), dtype=np.float32)
        v_src = np.empty((H, W), dtype=np.float32)
        for _ in range(3):
            s = np.clip((z_est - oz) * inv_dz, np.float32(0.005), np.float32(25.0))
            inv_zc = np.float32(1.0) / np.maximum(oz + s * d_c[:, :, 2], np.float32(1e-4))
            u_src = fx_s * (ox + s * dx) * inv_zc + cx_s
            v_src = fy_s * (oy + s * dy) * inv_zc + cy_s
            z_lin = cv2.remap(z_clean, u_src, v_src, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            z_nn = cv2.remap(z_clean, u_src, v_src, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            on_jump = cv2.remap(z_jump.astype(np.uint8), u_src, v_src, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0
            z_est = np.where(on_jump, z_nn, z_lin)

        on_jump_final = cv2.remap(z_jump.astype(np.uint8), u_src, v_src, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) > 0
        warped_lin = cv2.remap(rgb_pinhole, u_src, v_src, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if np.any(on_jump_final):
            warped_nn = cv2.remap(rgb_pinhole, u_src, v_src, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            warped_lin = np.where(on_jump_final[:, :, None], warped_nn, warped_lin)
        return warped_lin


def triangulate_rays_midpoint(
    origins: np.ndarray,
    directions: np.ndarray,
    weights: Optional[np.ndarray] = None,
    min_parallax_deg: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """
    Intersect M >= 2 3D rays by minimizing weighted sum of squared perpendicular distances.
    Singularity-safe: returns (NaN_vec, inf) if rays are nearly collinear (< min_parallax_deg)
    or if intersection falls behind any ray origin!
    """
    origins = np.asarray(origins, dtype=np.float64)
    dirs = _normalize(np.asarray(directions, dtype=np.float64))
    if len(origins) < 2 or not (np.all(np.isfinite(origins)) and np.all(np.isfinite(dirs))):
        return np.full(3, np.nan), float("inf")

    if weights is None:
        w = np.ones(len(origins), dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64), 1e-4, None)
    w = w / np.mean(w)

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for wi, o, d in zip(w, origins, dirs):
        P = wi * (I3 - np.outer(d, d))
        A += P
        b += P @ o

    # Minimum eigenvalue threshold corresponding to min_parallax_deg: 2 * sin^2(theta/2)
    min_eig_thresh = 2.0 * (np.sin(np.radians(min_parallax_deg) * 0.5) ** 2)
    pt, _, rank, svals = np.linalg.lstsq(A, b, rcond=1e-8)
    if rank < 3 or svals[-1] < max(min_eig_thresh, 1e-7 * svals[0]):
        return np.full(3, np.nan), float("inf")

    dists_sq = []
    for o, d in zip(origins, dirs):
        diff = pt - o
        along = float(np.dot(diff, d))
        if along <= 0.02:  # Must lie strictly in water in front of camera viewport
            return np.full(3, np.nan), float("inf")
        perp = diff - along * d
        dists_sq.append(np.dot(perp, perp))
    return pt, float(np.sqrt(np.mean(dists_sq)))


def _kabsch_se3(pts_body: np.ndarray, pts_world: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Weighted rigid alignment T_{W <- B} mapping pts_body (N,3) -> pts_world (N,3)."""
    if weights is None:
        w = np.ones(len(pts_body), dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64), 1e-4, None)
    w = w / np.sum(w)

    cb = np.sum(w[:, None] * pts_body, axis=0)
    cw = np.sum(w[:, None] * pts_world, axis=0)
    H = ((pts_body - cb) * w[:, None]).T @ (pts_world - cw)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cw - R @ cb
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _format_uv_weights(w_raw: np.ndarray, n_kpts: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize per-keypoint scalar (K,) or anisotropic (K,2) weights -> (w_uv_sqrt (K,2), w_scalar (K,))."""
    w = np.asarray(w_raw, dtype=np.float64)
    if w.ndim == 1:
        ws = np.clip(w, 0.0, None)
        w2 = np.stack([ws, ws], axis=-1)
    elif w.ndim == 2 and w.shape == (n_kpts, 2):
        w2 = np.clip(w, 0.0, None)
        ws = 0.5 * (w2[:, 0] + w2[:, 1])
    else:
        raise ValueError(f"Invalid confidence_weights shape {w.shape} for {n_kpts} keypoints.")
    return np.sqrt(np.clip(w2, 1e-8, None)), ws


def estimate_pose_monocular_refractive(
    camera: SubmergedCamera,
    keypoints_body: np.ndarray,
    uv_obs: np.ndarray,
    vis_mask: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    force_pinhole: bool = False,
    max_reproj_rmse_px: float = 25.0,
) -> Dict[str, object]:
    """Single-camera 6-DoF Refractive PnP initialized via virtual-pinhole SQPnP + Snell refinement."""
    pts_b = np.asarray(keypoints_body, dtype=np.float64)
    uv = np.asarray(uv_obs, dtype=np.float64)
    n_kpts = len(pts_b)
    vis = np.ones(n_kpts, dtype=bool) if vis_mask is None else np.asarray(vis_mask, dtype=bool).copy()
    w_uv_sqrt, w_scalar = _format_uv_weights(np.ones(n_kpts) if weights is None else weights, n_kpts)
    vis &= (w_scalar > 1e-4) & np.all(np.isfinite(uv), axis=1)

    idx = np.where(vis)[0]
    if len(idx) < 4:
        raise ValueError(f"Monocular PnP needs >=4 valid points, got {len(idx)}.")

    # Check 3D point set is non-collinear (rank >= 2)
    centered_b = pts_b[idx] - pts_b[idx].mean(axis=0)
    if np.linalg.matrix_rank(centered_b, tol=5e-3) < 2:
        raise ValueError("Visible keypoints are nearly collinear; 6D pose is unobservable.")

    _, d_c = camera.pixel_to_water_ray_cam(uv[idx], force_pinhole=force_pinhole)
    if not np.all(np.isfinite(d_c)):
        raise ValueError("Invalid refracted water rays in monocular PnP.")
    uv_equiv = d_c[:, :2] / np.clip(d_c[:, 2:3], 1e-5, None)
    ok, rvec_c, tvec_c = cv2.solvePnP(
        pts_b[idx].astype(np.float64),
        uv_equiv.astype(np.float64),
        np.eye(3, dtype=np.float64),
        None,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not ok or tvec_c.ravel()[2] <= 0.05:
        raise RuntimeError("Initial cv2.solvePnP failed or placed target behind camera.")

    T_c_b = np.eye(4, dtype=np.float64)
    T_c_b[:3, :3], _ = cv2.Rodrigues(rvec_c)
    T_c_b[:3, 3] = tvec_c.ravel()
    T_init = camera.T_w_c @ T_c_b

    w_sub = w_uv_sqrt[idx]
    x0 = np.concatenate([Rotation.from_matrix(T_init[:3, :3]).as_rotvec(), T_init[:3, 3]])

    def res_fn(x: np.ndarray) -> np.ndarray:
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        pts_w = pts_b[idx] @ R.T + x[3:6]
        uv_pred = camera.project_world_point(pts_w, force_pinhole=force_pinhole)
        diff = np.nan_to_num(uv_pred - uv[idx], nan=500.0, posinf=500.0, neginf=-500.0)
        return (diff * w_sub).ravel()

    sol = least_squares(res_fn, x0, method="trf", loss="soft_l1", f_scale=3.0)
    T_opt = np.eye(4, dtype=np.float64)
    T_opt[:3, :3] = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    T_opt[:3, 3] = sol.x[3:6]

    uv_final, valid_final = camera.project_world_point(
        pts_b[idx] @ T_opt[:3, :3].T + T_opt[:3, 3], force_pinhole=force_pinhole, return_valid=True
    )
    if not np.all(valid_final):
        return {"T_w_b": T_opt, "reproj_rmse_px": float("inf"), "success": False}

    raw_err = uv_final - uv[idx]
    rmse = float(np.sqrt(np.mean(raw_err**2)))
    _, s_jac, _ = np.linalg.svd(sol.jac, full_matrices=False)
    well_posed = len(s_jac) == 6 and s_jac[-1] > 1e-6 * max(s_jac[0], 1.0)
    return {
        "T_w_b": T_opt,
        "reproj_rmse_px": rmse,
        "success": bool(sol.success and well_posed and rmse <= max_reproj_rmse_px),
    }


def _pose_diff(T1: np.ndarray, T2: np.ndarray) -> Tuple[float, float]:
    dt = float(np.linalg.norm(T1[:3, 3] - T2[:3, 3]))
    tr = float(np.clip((np.trace(T1[:3, :3].T @ T2[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
    ang_deg = float(np.degrees(np.arccos(tr)))
    return dt, ang_deg


def _dedup_pose_candidates(candidates: List[np.ndarray], tol_m: float = 1e-3, tol_deg: float = 0.1) -> List[np.ndarray]:
    unique: List[np.ndarray] = []
    for Tc in candidates:
        if Tc is None or not np.all(np.isfinite(Tc)):
            continue
        is_dup = False
        for Tu in unique:
            dt, da = _pose_diff(Tc, Tu)
            if dt < tol_m and da < tol_deg:
                is_dup = True
                break
        if not is_dup:
            unique.append(np.asarray(Tc, dtype=np.float64))
    return unique


def estimate_pose_multiview_refractive(
    cameras: List[SubmergedCamera],
    keypoints_body: np.ndarray,
    observations_uv: List[np.ndarray],
    visibility_masks: Optional[List[np.ndarray]] = None,
    confidence_weights: Optional[List[np.ndarray]] = None,
    T_init_guess: Optional[np.ndarray] = None,
    robust_loss: str = "linear",
    force_pinhole: bool = False,
    max_ray_skew_m: float = 0.15,
    max_reproj_rmse_px: float = 25.0,
    extra_init_candidates: Optional[List[np.ndarray]] = None,
    init_strategy: str = "best_initial_cost",
    ambiguity_ratio: float = 1.5,
    tiebreak_prior: Optional[np.ndarray] = None,
    prior_distance_scale: Tuple[float, float] = (0.10, 10.0),
) -> Dict[str, object]:
    """
    Estimate 6-DoF pose T_{W <- B} from multi-view 2D keypoints with:
      - Singularity-safe ray triangulation & true >max_ray_skew_m outlier rejection
      - Support for scalar (K,) or anisotropic (K,2) inverse-std weights
      - Full 6-DoF Jacobian rank & physical forward-water-domain verification
      - Optional multi-candidate refinement (`init_strategy="refine_all"`) with planar
        ambiguity detection and prior/upright tie-breaking.
    """
    if init_strategy not in ("best_initial_cost", "refine_all"):
        raise ValueError(f"Unsupported init_strategy='{init_strategy}'; expected 'best_initial_cost' or 'refine_all'.")
    pts_b = np.asarray(keypoints_body, dtype=np.float64)
    n_kpts = pts_b.shape[0]
    n_cams = len(cameras)

    vis_list = (
        [np.ones(n_kpts, dtype=bool) for _ in range(n_cams)]
        if visibility_masks is None
        else [np.asarray(v, dtype=bool).copy() for v in visibility_masks]
    )
    raw_weights = (
        [np.ones(n_kpts, dtype=np.float64) for _ in range(n_cams)]
        if confidence_weights is None
        else confidence_weights
    )

    w_uv_sqrt_list, w_scalar_list = [], []
    for c_idx in range(n_cams):
        w_sq, w_sc = _format_uv_weights(raw_weights[c_idx], n_kpts)
        w_uv_sqrt_list.append(w_sq)
        w_scalar_list.append(w_sc)
        vis_list[c_idx] &= (w_sc > 1e-4) & np.all(np.isfinite(observations_uv[c_idx]), axis=1)

    # Singularity-safe triangulation (actually discarding skew > max_ray_skew_m from Kabsch init!)
    tri_b, tri_w, tri_conf, ray_errs = [], [], [], []
    for k in range(n_kpts):
        os_k, ds_k, ws_k = [], [], []
        for c_idx, cam in enumerate(cameras):
            if vis_list[c_idx][k]:
                o_w, d_w = cam.pixel_to_water_ray_world(observations_uv[c_idx][k], force_pinhole=force_pinhole)
                if np.all(np.isfinite(o_w)) and np.all(np.isfinite(d_w)):
                    os_k.append(o_w)
                    ds_k.append(d_w)
                    ws_k.append(w_scalar_list[c_idx][k])
        if len(os_k) >= 2:
            pt_w, r_err = triangulate_rays_midpoint(np.array(os_k), np.array(ds_k), np.array(ws_k))
            if np.all(np.isfinite(pt_w)) and r_err <= max_ray_skew_m:
                tri_b.append(pts_b[k])
                tri_w.append(pt_w)
                tri_conf.append(float(np.mean(ws_k)) / (1.0 + 20.0 * r_err))
                ray_errs.append(r_err)

    def _eval_reproj_cost(T_cand: np.ndarray) -> float:
        if T_cand is None or not np.all(np.isfinite(T_cand)):
            return float("inf")
        pw = pts_b @ T_cand[:3, :3].T + T_cand[:3, 3]
        sq = []
        for c_idx, cam in enumerate(cameras):
            v = vis_list[c_idx]
            if np.any(v):
                uv_p, ok_p = cam.project_world_point(pw[v], force_pinhole=force_pinhole, return_valid=True)
                if not np.all(ok_p):
                    return float("inf")
                sq.append((((uv_p - observations_uv[c_idx][v]) * w_uv_sqrt_list[c_idx][v]) ** 2).ravel())
        return float(np.mean(np.concatenate(sq))) if sq else float("inf")

    T_candidates: List[np.ndarray] = []
    if T_init_guess is not None and np.all(np.isfinite(T_init_guess)):
        T_candidates.append(np.asarray(T_init_guess, dtype=np.float64))

    if len(tri_b) >= 3:
        tb_arr = np.array(tri_b)
        if np.linalg.matrix_rank(tb_arr - tb_arr.mean(axis=0), tol=5e-3) >= 2:
            T_candidates.append(_kabsch_se3(tb_arr, np.array(tri_w), np.array(tri_conf)))

    if extra_init_candidates:
        for Tc in extra_init_candidates:
            if Tc is not None and np.all(np.isfinite(Tc)):
                T_candidates.append(np.asarray(Tc, dtype=np.float64))

    need_mono_cand = (not T_candidates) or (init_strategy == "refine_all")
    if need_mono_cand:
        for c_idx in np.argsort([-int(np.sum(v)) for v in vis_list]):
            if np.sum(vis_list[c_idx]) >= 4:
                try:
                    mono = estimate_pose_monocular_refractive(
                        cameras[c_idx],
                        pts_b,
                        observations_uv[c_idx],
                        vis_list[c_idx],
                        w_scalar_list[c_idx],
                        force_pinhole=force_pinhole,
                    )
                    if np.all(np.isfinite(mono["T_w_b"])):
                        T_candidates.append(mono["T_w_b"])
                        break
                except Exception:
                    continue

    if init_strategy == "refine_all":
        T_candidates = _dedup_pose_candidates(T_candidates, tol_m=1e-3, tol_deg=0.1)

    if not T_candidates:
        raise ValueError("Insufficient valid/non-degenerate keypoints across views for 6D pose initialization.")

    def residuals(x: np.ndarray) -> np.ndarray:
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        t = x[3:6]
        pts_w_est = pts_b @ R.T + t
        res_list = []
        for c_idx, cam in enumerate(cameras):
            vis = vis_list[c_idx]
            if not np.any(vis):
                continue
            uv_pred = cam.project_world_point(pts_w_est[vis], force_pinhole=force_pinhole)
            diff = np.nan_to_num(uv_pred - observations_uv[c_idx][vis], nan=500.0, posinf=500.0, neginf=-500.0)
            res_list.append((diff * w_uv_sqrt_list[c_idx][vis]).ravel())
        return np.concatenate(res_list) if res_list else np.full(6, 500.0)

    method = "lm" if robust_loss == "linear" else "trf"
    ls_kwargs = {"method": method, "xtol": 1e-10, "ftol": 1e-10}
    if robust_loss != "linear":
        ls_kwargs["loss"] = robust_loss
        ls_kwargs["f_scale"] = 3.0

    def _refine_single(T_seed: np.ndarray) -> Dict[str, object]:
        x0_s = np.concatenate([Rotation.from_matrix(T_seed[:3, :3]).as_rotvec(), T_seed[:3, 3]])
        r0 = residuals(x0_s)
        if len(r0) < 6:
            raise ValueError("Fewer than 6 scalar measurements (<3 2D points); 6-DoF pose is underdetermined.")
        sol = least_squares(residuals, x0_s, **ls_kwargs)
        T_opt = np.eye(4, dtype=np.float64)
        T_opt[:3, :3] = Rotation.from_rotvec(sol.x[:3]).as_matrix()
        T_opt[:3, 3] = sol.x[3:6]

        raw_sq = []
        pts_w_final = pts_b @ T_opt[:3, :3].T + T_opt[:3, 3]
        all_in_domain = True
        for c_idx, cam in enumerate(cameras):
            vis = vis_list[c_idx]
            if np.any(vis):
                uv_f, ok_f = cam.project_world_point(pts_w_final[vis], force_pinhole=force_pinhole, return_valid=True)
                if not np.all(ok_f):
                    all_in_domain = False
                    break
                diff = uv_f - observations_uv[c_idx][vis]
                raw_sq.append((diff**2).ravel())

        rmse_px = float(np.sqrt(np.mean(np.concatenate(raw_sq)))) if (raw_sq and all_in_domain) else float("inf")
        _, s_jac, _ = np.linalg.svd(sol.jac, full_matrices=False)
        well_posed = len(s_jac) == 6 and s_jac[-1] > 1e-6 * max(s_jac[0], 1.0)
        eff_cost = float(sol.cost) if (sol.success and all_in_domain and well_posed and np.isfinite(sol.cost)) else float("inf")
        return {
            "T_w_b": T_opt,
            "T_init": T_seed,
            "cost": eff_cost,
            "n_res": int(len(r0)),
            "reproj_rmse_px": rmse_px,
            "jacobian_min_sv": float(s_jac[-1]) if len(s_jac) == 6 else 0.0,
            "jacobian_cond": float(s_jac[0] / max(s_jac[-1], 1e-15)) if len(s_jac) == 6 else float("inf"),
            "success": bool(sol.success and all_in_domain and well_posed and rmse_px <= max_reproj_rmse_px),
        }

    if init_strategy == "best_initial_cost":
        costs = [_eval_reproj_cost(Tc) for Tc in T_candidates]
        T_init = T_candidates[int(np.argmin(costs))]
        best = _refine_single(T_init)
        return {
            "T_w_b": best["T_w_b"],
            "T_init": best["T_init"],
            "reproj_rmse_px": best["reproj_rmse_px"],
            "jacobian_min_sv": best["jacobian_min_sv"],
            "jacobian_cond": best["jacobian_cond"],
            "mean_ray_skew_m": float(np.mean(ray_errs)) if ray_errs else 0.0,
            "triangulated_points_world": np.array(tri_w),
            "success": best["success"],
            "ambiguous": False,
            "selected_by": "legacy",
            "num_init_candidates": len(T_candidates),
            "cost_ratio_second_best": float("nan"),
            "candidate_costs": [float(c) for c in costs],
        }

    # init_strategy == "refine_all"
    ls_kwargs_all = dict(ls_kwargs)
    ls_kwargs_all["max_nfev"] = 60

    def _refine_all_single(T_seed: np.ndarray) -> Dict[str, object]:
        x0_s = np.concatenate([Rotation.from_matrix(T_seed[:3, :3]).as_rotvec(), T_seed[:3, 3]])
        r0 = residuals(x0_s)
        if len(r0) < 6:
            raise ValueError("Fewer than 6 scalar measurements (<3 2D points); 6-DoF pose is underdetermined.")
        sol = least_squares(residuals, x0_s, **ls_kwargs_all)
        T_opt = np.eye(4, dtype=np.float64)
        T_opt[:3, :3] = Rotation.from_rotvec(sol.x[:3]).as_matrix()
        T_opt[:3, 3] = sol.x[3:6]

        raw_sq = []
        pts_w_final = pts_b @ T_opt[:3, :3].T + T_opt[:3, 3]
        all_in_domain = True
        for c_idx, cam in enumerate(cameras):
            vis = vis_list[c_idx]
            if np.any(vis):
                uv_f, ok_f = cam.project_world_point(pts_w_final[vis], force_pinhole=force_pinhole, return_valid=True)
                if not np.all(ok_f):
                    all_in_domain = False
                    break
                diff = uv_f - observations_uv[c_idx][vis]
                raw_sq.append((diff**2).ravel())

        rmse_px = float(np.sqrt(np.mean(np.concatenate(raw_sq)))) if (raw_sq and all_in_domain) else float("inf")
        _, s_jac, _ = np.linalg.svd(sol.jac, full_matrices=False)
        well_posed = len(s_jac) == 6 and s_jac[-1] > 1e-6 * max(s_jac[0], 1.0)
        eff_cost = float(sol.cost) if (sol.success and all_in_domain and well_posed and np.isfinite(sol.cost)) else float("inf")
        return {
            "T_w_b": T_opt,
            "T_init": T_seed,
            "cost": eff_cost,
            "n_res": int(len(r0)),
            "reproj_rmse_px": rmse_px,
            "jacobian_min_sv": float(s_jac[-1]) if len(s_jac) == 6 else 0.0,
            "jacobian_cond": float(s_jac[0] / max(s_jac[-1], 1e-15)) if len(s_jac) == 6 else float("inf"),
            "success": bool(sol.success and all_in_domain and well_posed and rmse_px <= max_reproj_rmse_px),
        }

    refined = [_refine_all_single(Tc) for Tc in T_candidates]
    cand_costs = [float(r["cost"]) for r in refined]
    best_idx = int(np.argmin(cand_costs))
    best = refined[best_idx]
    c1 = cand_costs[best_idx]

    # Find distinct runner-up (> 5 mm or > 1 deg from best)
    c2 = float("inf")
    rmse2 = float("inf")
    for idx_r, r in enumerate(refined):
        if idx_r == best_idx or not np.isfinite(r["cost"]):
            continue
        dt_b, da_b = _pose_diff(r["T_w_b"], best["T_w_b"])
        if dt_b > 0.005 or da_b > 1.0:
            if r["cost"] < c2:
                c2 = r["cost"]
                rmse2 = float(r["reproj_rmse_px"])

    eps_cost = 0.5 * best["n_res"] * (0.05**2)
    ratio = float((c2 + eps_cost) / (c1 + eps_cost)) if (np.isfinite(c1) and np.isfinite(c2)) else float("inf")
    # Also detect noise-floor planar ambiguity when a distinct minimum fits within sub-pixel noise (<= 1.0 px RMSE)
    both_subpixel = np.isfinite(rmse2) and rmse2 <= 1.0 and float(best["reproj_rmse_px"]) <= 1.0

    ambiguous = False
    selected_by = "cost"
    chosen = best
    if np.isfinite(c1) and (ratio < ambiguity_ratio or both_subpixel):
        ambiguous = True
        near_opt = [
            r
            for r in refined
            if np.isfinite(r["cost"])
            and (r["cost"] <= ambiguity_ratio * c1 + eps_cost or (both_subpixel and float(r["reproj_rmse_px"]) <= 1.0))
        ]
        prior = tiebreak_prior if tiebreak_prior is not None else T_init_guess
        if prior is not None and np.all(np.isfinite(prior)):
            s_m, s_deg = float(prior_distance_scale[0]), float(prior_distance_scale[1])
            chosen = min(
                near_opt,
                key=lambda r: _pose_diff(r["T_w_b"], prior)[0] / s_m + _pose_diff(r["T_w_b"], prior)[1] / s_deg,
            )
            selected_by = "prior"
        else:
            chosen = max(near_opt, key=lambda r: float(r["T_w_b"][2, 2]))
            selected_by = "upright"

    return {
        "T_w_b": chosen["T_w_b"],
        "T_init": chosen["T_init"],
        "reproj_rmse_px": chosen["reproj_rmse_px"],
        "jacobian_min_sv": chosen["jacobian_min_sv"],
        "jacobian_cond": chosen["jacobian_cond"],
        "mean_ray_skew_m": float(np.mean(ray_errs)) if ray_errs else 0.0,
        "triangulated_points_world": np.array(tri_w),
        "success": chosen["success"],
        "ambiguous": ambiguous,
        "selected_by": selected_by,
        "num_init_candidates": len(T_candidates),
        "cost_ratio_second_best": ratio,
        "candidate_costs": cand_costs,
    }
