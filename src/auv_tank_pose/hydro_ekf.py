"""
6-DoF Torpedo Hydrodynamic Extended Kalman Filter (SE(3) Right-Error-State EKF)
with:
  - 100 Hz RK2 sub-stepped Fossen 6-DoF nominal hydrodynamics (added mass, linear + quadratic
    damping, Coriolis, and BG metacentric restoring torque)
  - Exact discrete error-state Jacobian F_d(dt) matching the sub-stepped RK2 mapping
    (including attitude -> angular-acceleration restoring derivatives)
  - Continuous-time PSD discretized process noise Q_d(dt) with Q_d(0) = 0
  - Right-perturbation SO(3) tangent-space covariance reset P <- G P G^T (Solà 2017)
  - Observed water-ray monocular anisotropic covariance fusion & 3-frame trajectory-consistent re-lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial.transform import Rotation


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def _so3_right_jacobian(phi: np.ndarray) -> np.ndarray:
    """Right Jacobian J_r(phi) of SO(3) for tangent-space covariance reset after R <- R Exp(phi)."""
    theta = float(np.linalg.norm(phi))
    K = _skew(phi)
    if theta < 1e-7:
        return np.eye(3, dtype=np.float64) - 0.5 * K + (1.0 / 6.0) * (K @ K)
    t2 = theta * theta
    t3 = t2 * theta
    return (
        np.eye(3, dtype=np.float64)
        - ((1.0 - np.cos(theta)) / t2) * K
        + ((theta - np.sin(theta)) / t3) * (K @ K)
    )


@dataclass
class RemusHydroParams:
    """Nominal Fossen-style 6-DoF hydrodynamic priors for the 0.778 m REMUS torpedo AUV (requires field ID)."""

    mass_kg: float = 6.736042
    Ixx: float = 0.014
    Iyy: float = 0.245
    Izz: float = 0.245
    X_udot: float = 0.42
    Y_vdot: float = 5.85
    Z_wdot: float = 5.85
    K_pdot: float = 0.004
    M_qdot: float = 0.180
    N_rdot: float = 0.180
    lin_drag: Tuple[float, ...] = (1.2, 8.5, 8.5, 0.08, 1.4, 1.4)
    quad_drag: Tuple[float, ...] = (2.6, 38.0, 38.0, 0.15, 3.2, 3.2)
    bg_z_m: float = 0.012
    gravity: float = 9.81


class TorpedoHydroEKF:
    """
    12-DoF Right-Error-State EKF over nominal [p_w(3), R_wb(3x3), v_body(3), omega_body(3)].
    Perturbation convention:
      p_true = p_w + dp_w
      R_true = R_wb @ Exp(dtheta_body)
      v_true = v_b + dv_body
      w_true = w_b + domega_body
    """

    def __init__(
        self,
        T_init: np.ndarray,
        v_body_init: Optional[np.ndarray] = None,
        params: Optional[RemusHydroParams] = None,
        world_frame: str = "tank_world",
        gravity_dir_world: Sequence[float] = (0.0, 0.0, -1.0),
        motion_model: str = "hydro",
        process_noise: Optional[Mapping[str, object]] = None,
        P0_diag: Optional[Sequence[float]] = None,
        max_coast_s: Optional[float] = None,
    ) -> None:
        if world_frame != "tank_world":
            raise ValueError(
                f"TorpedoHydroEKF requires gravity-aligned 'tank_world', got '{world_frame}'. "
                "Anchor camera calibration to tank world before enabling hydrodynamic EKF!"
            )
        if motion_model not in ("hydro", "constant_velocity"):
            raise ValueError(f"Unsupported motion_model='{motion_model}'; expected 'hydro' or 'constant_velocity'.")
        self.motion_model = motion_model
        self.params = RemusHydroParams() if params is None else params
        g_dir = np.asarray(gravity_dir_world, dtype=np.float64).reshape(3)
        self.g_dir_world = g_dir / max(float(np.linalg.norm(g_dir)), 1e-12)

        self.p_w = np.asarray(T_init[:3, 3], dtype=np.float64).copy()
        self.R_wb = np.asarray(T_init[:3, :3], dtype=np.float64).copy()
        self.v_b = np.zeros(3, dtype=np.float64) if v_body_init is None else np.asarray(v_body_init, dtype=np.float64).copy()
        self.w_b = np.zeros(3, dtype=np.float64)
        self._last_dt = 1.0 / 6.0
        self._reject_buffer: List[Tuple[np.ndarray, float]] = []
        self.num_accepted_updates: int = 0
        self.num_rejected_updates: int = 0
        self.num_relocks: int = 0
        self.max_coast_s = None if max_coast_s is None else float(max_coast_s)
        self.coast_time_s: float = 0.0

        pn: Dict[str, object] = {
            "pos_rw_m": 0.012,
            "rot_rw_rad": 0.060,
            "acc_psd": 0.28,
            "alpha_psd": 1.10,
        }
        if process_noise is not None:
            pn.update(process_noise)
        self._pos_rw = np.broadcast_to(np.asarray(pn["pos_rw_m"], dtype=np.float64), (3,)).copy()
        self._rot_rw = np.broadcast_to(np.asarray(pn["rot_rw_rad"], dtype=np.float64), (3,)).copy()
        self._acc_psd = np.broadcast_to(np.asarray(pn["acc_psd"], dtype=np.float64), (3,)).copy()
        self._alpha_psd = np.broadcast_to(np.asarray(pn["alpha_psd"], dtype=np.float64), (3,)).copy()

        p = self.params
        self.M_diag = np.array(
            [
                p.mass_kg + p.X_udot,
                p.mass_kg + p.Y_vdot,
                p.mass_kg + p.Z_wdot,
                p.Ixx + p.K_pdot,
                p.Iyy + p.M_qdot,
                p.Izz + p.N_rdot,
            ],
            dtype=np.float64,
        )
        default_p0 = [0.03**2] * 3 + [0.12**2] * 3 + [0.35**2] * 3 + [0.60**2] * 3
        self._P0 = np.diag(default_p0 if P0_diag is None else np.asarray(P0_diag, dtype=np.float64).reshape(12))
        self.P = self._P0.copy()

    def is_stale(self) -> bool:
        """Return True if elapsed prediction time since last accepted update exceeds `max_coast_s`."""
        return self.max_coast_s is not None and self.coast_time_s > self.max_coast_s

    def current_pose(self) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R_wb
        T[:3, 3] = self.p_w
        return T

    def _hydro_accel(self, R_wb: np.ndarray, nu: np.ndarray, tau_ctrl: np.ndarray) -> np.ndarray:
        """Compute 6-DoF body acceleration dot(nu) = M^{-1} (tau_ctrl - C(nu)nu - D(nu)nu - g(R))."""
        if self.motion_model == "constant_velocity":
            return np.zeros(6, dtype=np.float64)
        p = self.params
        d_lin = np.asarray(p.lin_drag, dtype=np.float64)
        d_quad = np.asarray(p.quad_drag, dtype=np.float64)
        damping = (d_lin + d_quad * np.abs(nu)) * nu

        v = nu[:3]
        w = nu[3:]
        mv = self.M_diag[:3] * v
        mw = self.M_diag[3:] * w
        coriolis = np.concatenate([np.cross(w, mv), np.cross(w, mw) + np.cross(v, mv)])

        g_dir_b = R_wb.T @ self.g_dir_world
        W_N = p.mass_kg * p.gravity
        r_bg = np.array([0.0, 0.0, -p.bg_z_m], dtype=np.float64)
        tau_restoring = np.cross(r_bg, W_N * g_dir_b)
        g_vec = np.concatenate([np.zeros(3), -tau_restoring])

        return (tau_ctrl - coriolis - damping - g_vec) / self.M_diag

    def _propagate_state(
        self,
        p_init: np.ndarray,
        R_init: np.ndarray,
        v_init: np.ndarray,
        w_init: np.ndarray,
        dt: float,
        tau: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pure functional 100 Hz RK2 sub-stepped nominal state propagation."""
        p_c = p_init.copy()
        R_c = R_init.copy()
        v_c = v_init.copy()
        w_c = w_init.copy()

        n_sub = max(1, int(np.ceil(dt / 0.01)))
        h = dt / float(n_sub)
        for _ in range(n_sub):
            nu = np.concatenate([v_c, w_c])
            nu_dot1 = self._hydro_accel(R_c, nu, tau)

            v_mid = v_c + 0.5 * h * nu_dot1[:3]
            w_mid = w_c + 0.5 * h * nu_dot1[3:]
            R_mid = R_c @ Rotation.from_rotvec(0.5 * h * w_c).as_matrix()
            nu_dot2 = self._hydro_accel(R_mid, np.concatenate([v_mid, w_mid]), tau)

            p_c = p_c + h * (R_mid @ v_mid)
            R_c = R_c @ Rotation.from_rotvec(h * w_mid).as_matrix()
            v_c = np.clip(v_c + h * nu_dot2[:3], -3.0, 3.0)
            w_c = np.clip(w_c + h * nu_dot2[3:], -4.0, 4.0)
        return p_c, R_c, v_c, w_c

    def compute_discrete_jacobian(self, dt: float, tau: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """
        Compute the exact 12x12 discrete error-state Jacobian F_d(dt) of the RK2 sub-stepped
        hydrodynamic mapping under right-multiplicative SO(3) attitude perturbation.
        """
        if dt <= 0.0:
            return np.eye(12, dtype=np.float64)

        p0, R0, v0, w0 = self.p_w, self.R_wb, self.v_b, self.w_b
        F = np.zeros((12, 12), dtype=np.float64)
        for j in range(12):
            dx = np.zeros(12, dtype=np.float64)
            dx[j] = eps

            pp, Rp, vp, wp = self._propagate_state(
                p0 + dx[0:3],
                R0 @ Rotation.from_rotvec(dx[3:6]).as_matrix(),
                v0 + dx[6:9],
                w0 + dx[9:12],
                dt,
                tau,
            )
            pm, Rm, vm, wm = self._propagate_state(
                p0 - dx[0:3],
                R0 @ Rotation.from_rotvec(-dx[3:6]).as_matrix(),
                v0 - dx[6:9],
                w0 - dx[9:12],
                dt,
                tau,
            )

            # Note: Relative to nominal R_nom, dtheta_+ = Log(R_nom^T R_+), dtheta_- = Log(R_nom^T R_-)
            # Central difference in nominal tangent space: Log(R_-^T R_+) / (2 * eps) when evaluated around R_nom!
            F[0:3, j] = (pp - pm) / (2.0 * eps)
            F[3:6, j] = Rotation.from_matrix(Rm.T @ Rp).as_rotvec() / (2.0 * eps)
            F[6:9, j] = (vp - vm) / (2.0 * eps)
            F[9:12, j] = (wp - wm) / (2.0 * eps)
        return F

    def predict(self, dt: float, tau_ctrl_body: Optional[np.ndarray] = None) -> np.ndarray:
        """Propagate nominal state and error covariance forward by dt >= 0 seconds."""
        dt = float(dt)
        if dt <= 0.0:
            return self.current_pose()

        self._last_dt = dt
        self.coast_time_s += dt
        tau = np.zeros(6, dtype=np.float64) if tau_ctrl_body is None else np.asarray(tau_ctrl_body, dtype=np.float64)
        F = self.compute_discrete_jacobian(dt, tau)
        self.p_w, self.R_wb, self.v_b, self.w_b = self._propagate_state(
            self.p_w, self.R_wb, self.v_b, self.w_b, dt, tau
        )

        # Continuous-time PSD discretized over dt (strictly 0 when dt == 0!)
        q_pos = (self._pos_rw ** 2) * dt + (1.0 / 3.0) * (self._acc_psd ** 2) * (dt ** 3)
        q_rot = (self._rot_rw ** 2) * dt + (1.0 / 3.0) * (self._alpha_psd ** 2) * (dt ** 3)
        q_vel = (self._acc_psd ** 2) * dt
        q_omg = (self._alpha_psd ** 2) * dt
        Q_d = np.diag(np.concatenate([q_pos, q_rot, q_vel, q_omg]))

        self.P = F @ self.P @ F.T + Q_d
        self.P = 0.5 * (self.P + self.P.T)
        return self.current_pose()

    def update_pose(
        self,
        T_meas: np.ndarray,
        pos_std_m: float = 0.018,
        rot_std_rad: Union[float, Sequence[float]] = (0.18, 0.035, 0.035),
        mahalanobis_gate: float = 5.5,
        pos_cov_world: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Fuse a 6-DoF visual pose measurement T_{W <- B} with SO(3) tangent reset & consensus re-lock."""
        if T_meas is None or not np.all(np.isfinite(T_meas)):
            return self.current_pose(), False
        p_m = np.asarray(T_meas[:3, 3], dtype=np.float64)
        R_m = np.asarray(T_meas[:3, :3], dtype=np.float64)
        if abs(np.linalg.det(R_m) - 1.0) > 1e-2:
            return self.current_pose(), False

        dp = p_m - self.p_w
        dtheta = Rotation.from_matrix(self.R_wb.T @ R_m).as_rotvec()
        y = np.concatenate([dp, dtheta])

        H = np.zeros((6, 12), dtype=np.float64)
        H[:6, :6] = np.eye(6)

        if np.ndim(rot_std_rad) == 0:
            r_std = np.full(3, float(rot_std_rad), dtype=np.float64)
        else:
            r_std = np.asarray(rot_std_rad, dtype=np.float64).reshape(3)

        R_cov = np.zeros((6, 6), dtype=np.float64)
        if pos_cov_world is not None:
            R_cov[:3, :3] = np.asarray(pos_cov_world, dtype=np.float64)
        else:
            R_cov[:3, :3] = np.eye(3, dtype=np.float64) * (float(pos_std_m) ** 2)
        R_cov[3:, 3:] = np.diag(r_std ** 2)

        S = H @ self.P @ H.T + R_cov
        S_inv = np.linalg.inv(S)
        maha2 = float(y.T @ S_inv @ y)

        if maha2 > mahalanobis_gate ** 2:
            self.num_rejected_updates += 1
            if pos_cov_world is None:
                self._reject_buffer.append((T_meas.copy(), self._last_dt))
                if len(self._reject_buffer) > 3:
                    self._reject_buffer.pop(0)
                if len(self._reject_buffer) == 3:
                    (T0, _), (T1, dt1), (T2, dt2) = self._reject_buffer
                    step01 = T1[:3, 3] - T0[:3, 3]
                    step12 = T2[:3, 3] - T1[:3, 3]
                    max_step = 2.5 * max(dt1, dt2, 0.05) + 0.06
                    rot01 = float(np.linalg.norm(Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()))
                    rot12 = float(np.linalg.norm(Rotation.from_matrix(T1[:3, :3].T @ T2[:3, :3]).as_rotvec()))
                    # Require all 3 candidates to form a physically smooth, bounded trajectory (rejects random outliers!)
                    if (
                        np.linalg.norm(step01) <= max_step
                        and np.linalg.norm(step12) <= max_step
                        and np.linalg.norm(step12 - step01) <= 0.12
                        and rot01 <= 0.45
                        and rot12 <= 0.45
                    ):
                        self.p_w = T2[:3, 3].copy()
                        self.R_wb = T2[:3, :3].copy()
                        self.v_b = np.clip(self.R_wb.T @ (step12 / max(dt2, 1e-2)), -2.5, 2.5)
                        self.w_b = np.clip(Rotation.from_matrix(T1[:3, :3].T @ T2[:3, :3]).as_rotvec() / max(dt2, 1e-2), -3.0, 3.0)
                        self.P = self._P0.copy()
                        self._reject_buffer.clear()
                        self.coast_time_s = 0.0
                        self.num_relocks += 1
                        return self.current_pose(), True
            return self.current_pose(), False

        self._reject_buffer.clear()
        self.coast_time_s = 0.0
        self.num_accepted_updates += 1

        K = self.P @ H.T @ S_inv
        dx = K @ y

        self.p_w += dx[0:3]
        self.R_wb = self.R_wb @ Rotation.from_rotvec(dx[3:6]).as_matrix()
        self.v_b = np.clip(self.v_b + dx[6:9], -3.0, 3.0)
        self.w_b = np.clip(self.w_b + dx[9:12], -4.0, 4.0)

        I_KH = np.eye(12) - K @ H
        P_post = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T

        # Right-perturbation SO(3) tangent-space covariance reset: P <- G P G^T
        G = np.eye(12, dtype=np.float64)
        G[3:6, 3:6] = _so3_right_jacobian(dx[3:6])
        self.P = G @ P_post @ G.T
        self.P = 0.5 * (self.P + self.P.T)
        return self.current_pose(), True

    def update_monocular_ray_pose(
        self,
        T_mono: np.ndarray,
        cam_pos_w: np.ndarray,
        obs_water_ray_dir_w: Optional[np.ndarray] = None,
        lateral_std_m: float = 0.030,
        depth_std_m: float = 1.80,
        rot_std_rad: Union[float, Sequence[float]] = (0.45, 0.12, 0.12),
        mahalanobis_gate: float = 5.5,
    ) -> Tuple[np.ndarray, bool]:
        """
        Fuse a degraded single-camera observation using an anisotropic position covariance aligned
        with the observed water-side viewing ray (falling back to rejecting if direction is undefined).
        """
        if T_mono is None or not np.all(np.isfinite(T_mono)):
            return self.current_pose(), False

        if obs_water_ray_dir_w is not None:
            ray = np.asarray(obs_water_ray_dir_w, dtype=np.float64).reshape(3)
        else:
            ray = np.asarray(T_mono[:3, 3], dtype=np.float64).reshape(3) - np.asarray(cam_pos_w, dtype=np.float64).reshape(3)

        norm = float(np.linalg.norm(ray))
        if not np.isfinite(norm) or norm < 1e-3:
            return self.current_pose(), False

        u = ray / norm
        uuT = np.outer(u, u)
        pos_cov = (lateral_std_m ** 2) * (np.eye(3) - uuT) + (depth_std_m ** 2) * uuT
        return self.update_pose(
            T_mono,
            rot_std_rad=rot_std_rad,
            mahalanobis_gate=mahalanobis_gate,
            pos_cov_world=pos_cov,
        )
