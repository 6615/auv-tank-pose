"""TorpedoHydroEKF core invariants, WP7.1 gold standard, constant-velocity & README root-cause checks."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import RemusHydroParams, TorpedoHydroEKF
from auv_tank_pose.trajectories import readme_test_trajectory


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


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def test_ekf_default_matches_pre_wp7_gold_standard_bit_for_bit() -> None:
    """Default TorpedoHydroEKF must match pre-WP7 gold standard trace bit-for-bit (including relock)."""
    gold = np.load(Path(__file__).resolve().parent / "data" / "ekf_gold_standard.npz")

    T0 = np.eye(4)
    T0[:3, 3] = [1.5, 2.0, 0.5]
    ekf = TorpedoHydroEKF(T0, v_body_init=np.array([0.3, 0.0, 0.0]))
    tau = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0])

    for k in range(11):
        ekf.predict(0.1, tau_ctrl_body=tau)
        Tm = np.eye(4)
        if k < 5:
            Tm[:3, 3] = [1.5 + 0.04 * (k + 1), 2.0 + 0.01 * k, 0.5]
            Tm[:3, :3] = Rotation.from_euler("xyz", [5.0 * k, 2.0, -3.0], degrees=True).as_matrix()
        elif k < 8:
            Tm[:3, 3] = [2.05 + 0.03 * (k - 5), 2.05, 0.52]
            Tm[:3, :3] = Rotation.from_euler("xyz", [12.0, 1.0, -2.0], degrees=True).as_matrix()
        else:
            Tm[:3, 3] = [2.14 + 0.03 * (k - 8), 2.05, 0.52]
            Tm[:3, :3] = Rotation.from_euler("xyz", [12.0, 1.0, -2.0], degrees=True).as_matrix()
        _, acc = ekf.update_pose(Tm)
        assert np.array_equal(ekf.p_w, gold["ps"][k])
        assert np.array_equal(ekf.R_wb, gold["Rs"][k])
        assert np.array_equal(ekf.v_b, gold["vs"][k])
        assert np.array_equal(ekf.w_b, gold["ws"][k])
        assert np.array_equal(ekf.P, gold["Ps"][k])
        assert bool(acc) == bool(gold["accs"][k])

    assert ekf.num_relocks == int(gold["relocks"][0]) == 1


def test_constant_velocity_straight_line_prediction_is_exact() -> None:
    """Noiseless straight-line prediction error must be < 1e-9 for constant_velocity and non-zero for hydro."""
    T0 = np.eye(4)
    T0[:3, 3] = [1.2, 1.8, 0.5]
    v0 = np.array([0.35, -0.08, 0.04], dtype=np.float64)
    dt = 0.25

    ekf_cv = TorpedoHydroEKF(T0, v_body_init=v0, motion_model="constant_velocity")
    ekf_cv.predict(dt)
    p_expected = T0[:3, 3] + v0 * dt
    assert float(np.linalg.norm(ekf_cv.p_w - p_expected)) < 1e-9
    assert float(np.linalg.norm(ekf_cv.v_b - v0)) < 1e-9
    assert _rot_err_deg(ekf_cv.R_wb, np.eye(3)) < 1e-9

    ekf_hy = TorpedoHydroEKF(T0, v_body_init=v0, motion_model="hydro")
    ekf_hy.predict(dt)
    assert float(np.linalg.norm(ekf_hy.p_w - p_expected)) > 1e-3


def test_ekf_readme_gt_root_cause_hydro_vs_constant_velocity() -> None:
    """WP7.1 root-cause check: GT on README trajectory causes ~4 deg error in hydro EKF vs <0.5 deg in CV."""
    traj = readme_test_trajectory(48)
    dt = 1.0 / 6.0
    tau_cruise = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _run(motion_model: str, bg_z_m: float = 0.012) -> float:
        p0, R0 = traj[0]
        T0 = np.eye(4)
        T0[:3, :3], T0[:3, 3] = R0, p0
        ekf = TorpedoHydroEKF(
            T0,
            v_body_init=np.array([0.30, 0.0, 0.0]),
            params=RemusHydroParams(bg_z_m=bg_z_m),
            motion_model=motion_model,
        )
        upd_errs = []
        for p_gt, R_gt in traj[1:]:
            T_gt = np.eye(4)
            T_gt[:3, :3], T_gt[:3, 3] = R_gt, p_gt
            ekf.predict(dt, tau_ctrl_body=tau_cruise)
            T_u, _ = ekf.update_pose(T_gt, pos_std_m=0.011, rot_std_rad=(0.045, 0.022, 0.022), mahalanobis_gate=6.5)
            upd_errs.append(_rot_err_deg(T_u[:3, :3], R_gt))
        return float(np.median(upd_errs))

    med_cv = _run("constant_velocity")
    med_hydro = _run("hydro", bg_z_m=0.012)
    med_hydro_nobg = _run("hydro", bg_z_m=0.0)
    # Measured on 48-frame README GT: CV ~0.07 deg, hydro(bg_z=0.012) ~3.97 deg, hydro(bg_z=0) ~0.50 deg
    assert med_cv < 0.5, f"Expected constant_velocity GT median rot < 0.5 deg, got {med_cv:.3f}"
    assert abs(med_hydro - 4.0) < 1.0, f"Expected hydro GT median rot near 4.0 deg, got {med_hydro:.3f}"
    assert med_hydro_nobg < 1.0, f"Expected hydro(bg_z=0) GT median rot < 1.0 deg, got {med_hydro_nobg:.3f}"


def test_ekf_max_coast_s_and_custom_p0_relock() -> None:
    """Verify coast_time_s staleness tracking and reuse of custom P0_diag on relock."""
    p0_custom = [0.05**2] * 3 + [0.15**2] * 3 + [0.80**2] * 3 + [0.90**2] * 3
    ekf = TorpedoHydroEKF(
        np.eye(4),
        motion_model="constant_velocity",
        P0_diag=p0_custom,
        max_coast_s=0.5,
        process_noise={"rot_rw_rad": [0.08, 0.04, 0.04], "alpha_psd": [1.5, 0.8, 0.8]},
    )
    assert not ekf.is_stale()
    ekf.predict(0.3)
    assert not ekf.is_stale()
    ekf.predict(0.3)
    assert ekf.is_stale()
    ekf.update_pose(np.eye(4))
    assert not ekf.is_stale()
    assert ekf.coast_time_s == 0.0

    # Trigger 3-frame relock with large shift and confirm P resets to custom P0_diag
    for k in range(3):
        ekf.predict(0.1)
        T_shift = np.eye(4)
        T_shift[:3, 3] = [0.8 + 0.02 * k, 0.0, 0.0]
        _, acc = ekf.update_pose(T_shift, mahalanobis_gate=2.0)
    assert ekf.num_relocks == 1
    assert np.allclose(np.diag(ekf.P), p0_custom)
