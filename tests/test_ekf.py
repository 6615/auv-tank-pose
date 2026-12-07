"""TorpedoHydroEKF core invariants: dt=0 invariance, discrete Jacobian, and outlier guard."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import TorpedoHydroEKF


def test_ekf_dt_zero_covariance_invariance() -> None:
    ekf = TorpedoHydroEKF(np.eye(4))
    P0 = ekf.P.copy()
    ekf.predict(0.0)
    assert float(np.max(np.abs(ekf.P - P0))) == 0.0


def test_ekf_discrete_jacobian_matches_finite_difference() -> None:
    ekf_j = TorpedoHydroEKF(np.eye(4))
    ekf_j.v_b = np.array([0.8, 0.2, -0.1])
    ekf_j.w_b = np.array([0.1, -0.2, 0.3])
    dt_j = 0.2
    F = ekf_j.compute_discrete_jacobian(dt_j, np.zeros(6))

    eps = 1e-5
    R_p = ekf_j.R_wb @ Rotation.from_rotvec([eps, 0.0, 0.0]).as_matrix()
    R_m = ekf_j.R_wb @ Rotation.from_rotvec([-eps, 0.0, 0.0]).as_matrix()
    _, Rp1, _, wp1 = ekf_j._propagate_state(ekf_j.p_w, R_p, ekf_j.v_b, ekf_j.w_b, dt_j, np.zeros(6))
    _, Rm1, _, wm1 = ekf_j._propagate_state(ekf_j.p_w, R_m, ekf_j.v_b, ekf_j.w_b, dt_j, np.zeros(6))
    fd_33 = float(Rotation.from_matrix(Rm1.T @ Rp1).as_rotvec()[0] / (2.0 * eps))
    fd_93 = float((wp1[0] - wm1[0]) / (2.0 * eps))

    assert np.all(np.isfinite(F))
    assert abs(F[9, 3] - fd_93) < 1e-4
    assert abs(F[3, 3] - fd_33) < 1e-4
    assert F[9, 3] < -1.0


def test_ekf_rejects_three_adversarial_outliers() -> None:
    ekf_adv = TorpedoHydroEKF(np.eye(4))
    for _ in range(5):
        ekf_adv.predict(0.05)
        ekf_adv.update_pose(np.eye(4))
    for shift_x in [0.5, -0.7, 1.2]:
        ekf_adv.predict(0.05)
        T_bad = np.eye(4)
        T_bad[0, 3] = shift_x
        _, acc = ekf_adv.update_pose(T_bad)
        assert not acc
        assert abs(ekf_adv.p_w[0]) < 0.05
