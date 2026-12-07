"""WP5.4 (front-back alignment, holdout RMS, scale check) & WP5.6 (port tilt + correlation) tests."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    calibrate_dual_submerged_rig,
    compute_relative_extrinsics,
    create_charuco_board,
    look_at_extrinsics,
)
from auv_tank_pose.calibration_charuco import evaluate_dual_calibration_diagnostics
from auv_tank_pose.config import cameras_from_config, load_config


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def _synth_board_detections(
    cam1,
    cam2,
    corners_3d: np.ndarray,
    board_w: float,
    board_h: float,
    T_front_back_true: np.ndarray,
    n_views: int = 16,
    noise_px: float = 0.12,
    seed: int = 54,
):
    rng = np.random.default_rng(seed)
    dets1, dets2 = [], []
    T_w_b0 = None
    Lx, Ly = 5.28, 3.52
    for i in range(n_views):
        cw = np.array(
            [
                Lx * 0.5 + 0.70 * np.cos(i * 0.7),
                Ly * 0.5 + 0.45 * np.sin(i * 1.1),
                0.52 + 0.14 * np.cos(i * 1.3),
            ]
        )
        base = look_at_extrinsics(cw, cw + (cw - cam1.T_w_c[:3, 3]))
        # Diverse yaw/pitch/roll excitations including flips so front-back & tilt are strongly observable
        dR = Rotation.from_euler(
            "xyz",
            [28.0 * np.sin(i * 1.2), 26.0 * np.cos(i * 0.9), 35.0 * np.sin(i * 0.7)],
            degrees=True,
        ).as_matrix()
        R_wb = base[:3, :3] @ dR
        T_wf = np.eye(4)
        T_wf[:3, :3] = R_wb
        T_wf[:3, 3] = cw - R_wb @ np.array([board_w * 0.5, board_h * 0.5, 0.0])
        if i == 0:
            T_w_b0 = T_wf.copy()
        T_wb_back = T_wf @ T_front_back_true

        pts1_w = corners_3d @ T_wf[:3, :3].T + T_wf[:3, 3]
        pts2_w = corners_3d @ T_wb_back[:3, :3].T + T_wb_back[:3, 3]
        uv1, ok1 = cam1.project_world_point(pts1_w, return_valid=True)
        uv2, ok2 = cam2.project_world_point(pts2_w, return_valid=True)
        ok1 &= (uv1[:, 0] >= 5) & (uv1[:, 0] < 1915) & (uv1[:, 1] >= 5) & (uv1[:, 1] < 1075)
        ok2 &= (uv2[:, 0] >= 5) & (uv2[:, 0] < 1915) & (uv2[:, 1] >= 5) & (uv2[:, 1] < 1075)
        id1 = np.where(ok1)[0].astype(np.int32)
        id2 = np.where(ok2)[0].astype(np.int32)
        u1 = uv1[id1] + rng.normal(0.0, noise_px, size=(len(id1), 2))
        u2 = uv2[id2] + rng.normal(0.0, noise_px, size=(len(id2), 2))
        dets1.append((u1, id1))
        dets2.append((u2, id2))
    return dets1, dets2, T_w_b0


def test_calibrate_dual_raises_value_error_on_mismatched_lengths() -> None:
    """WP9.2: input length mismatch must raise ValueError (not AssertionError stripped under -O)."""
    cfg = load_config("configs/tank_and_cameras.yaml")
    cams = cameras_from_config(cfg)
    _, corners_3d = create_charuco_board(7, 5, 0.080, 0.060)
    empty = (np.zeros((0, 2)), np.zeros((0,), dtype=np.int32))
    with pytest.raises(ValueError, match="Mismatched"):
        calibrate_dual_submerged_rig(cams[0], cams[1], corners_3d, [empty, empty], [empty])


def test_wp54_estimate_front_back_and_post_calib_diagnostics() -> None:
    """WP5.4: Recover 1.5 mm / 0.3 deg front-back printing error (< 0.3 mm / 0.05 deg) + holdout & scale check."""
    cfg = load_config("configs/tank_and_cameras.yaml")
    cams = cameras_from_config(cfg)
    _, corners_3d = create_charuco_board(7, 5, 0.080, 0.060)
    bw, bh, thick = 7 * 0.080, 5 * 0.080, 0.005

    T_fb_nom = np.eye(4)
    T_fb_nom[0, 0], T_fb_nom[2, 2], T_fb_nom[0, 3], T_fb_nom[2, 3] = -1.0, -1.0, bw, thick

    # Inject 1.5 mm translation & 0.3 deg rotation misalignment between front and back prints
    dt_inj = np.array([0.0010, -0.0009, 0.00066], dtype=np.float64)  # norm = 1.50 mm
    dr_inj = Rotation.from_rotvec(np.radians(0.30) * np.array([0.5, -0.6, 0.6245]) / np.linalg.norm([0.5, -0.6, 0.6245])).as_matrix()
    T_delta_true = np.eye(4)
    T_delta_true[:3, :3], T_delta_true[:3, 3] = dr_inj, dt_inj
    T_fb_true = T_fb_nom @ T_delta_true

    dets1, dets2, T_w_b0 = _synth_board_detections(cams[0], cams[1], corners_3d, bw, bh, T_fb_true, n_views=16, noise_px=0.08)
    T_21_gt = compute_relative_extrinsics(cams[0].T_w_c, cams[1].T_w_c)

    # Without estimating front-back: extrinsics get biased!
    res_no_fb = calibrate_dual_submerged_rig(
        cams[0], cams[1], corners_3d, dets1, dets2, T_w_board0=T_w_b0,
        cam2_sees_back_face=True, board_thickness_m=thick, board_width_m=bw, estimate_front_back=False,
    )
    bias_t_no_fb = float(np.linalg.norm(res_no_fb["T_c2_c1"][:3, 3] - T_21_gt[:3, 3]) * 1000.0)
    bias_r_no_fb = _rot_err_deg(res_no_fb["T_c2_c1"][:3, :3], T_21_gt[:3, :3])

    # With estimate_front_back=True: recovers misalignment and removes extrinsic bias!
    res_fb = calibrate_dual_submerged_rig(
        cams[0], cams[1], corners_3d, dets1, dets2, T_w_board0=T_w_b0,
        cam2_sees_back_face=True, board_thickness_m=thick, board_width_m=bw, estimate_front_back=True,
    )
    T_fb_est = res_fb["T_front_back_est"]
    T_err_fb = np.linalg.inv(T_fb_true) @ T_fb_est
    fb_t_err_mm = float(np.linalg.norm(T_err_fb[:3, 3]) * 1000.0)
    fb_r_err_deg = _rot_err_deg(T_err_fb[:3, :3], np.eye(3))
    bias_t_fb = float(np.linalg.norm(res_fb["T_c2_c1"][:3, 3] - T_21_gt[:3, 3]) * 1000.0)

    print(
        f"\n[WP5.4] Without fb-est: T_21 bias={bias_t_no_fb:.2f} mm / {bias_r_no_fb:.3f} deg | "
        f"With fb-est: T_21 bias={bias_t_fb:.2f} mm | T_fb err={fb_t_err_mm:.3f} mm / {fb_r_err_deg:.4f} deg"
    )
    assert fb_t_err_mm < 0.30, f"Front-back trans error {fb_t_err_mm:.3f} mm >= 0.30 mm"
    assert fb_r_err_deg < 0.05, f"Front-back rot error {fb_r_err_deg:.4f} deg >= 0.05 deg"
    assert bias_t_fb < bias_t_no_fb

    diag = evaluate_dual_calibration_diagnostics(
        cams[0], cams[1], res_fb["cam1_opt"], res_fb["cam2_opt"], corners_3d, dets1, dets2,
        squares_x=7, squares_y=5, square_len_m=0.080, board_poses_w=res_fb["board_poses_w"],
        cam2_sees_back_face=True, T_front_back=T_fb_est, board_thickness_m=thick, board_width_m=bw,
        estimate_front_back=True,
    )
    assert diag["holdout_reproj_rmse_px"] is not None and diag["holdout_reproj_rmse_px"] < 0.70
    sc = diag["adjacent_corner_scale_check"]
    assert sc["n_adjacent_pairs"] >= 100
    assert abs(sc["median_bias_mm"]) < 0.30


def test_wp56_port_tilt_recovery_zero_drift_and_correlation() -> None:
    """WP5.6: 1.0 deg true tilt recovered < 0.2 deg; 0.0 deg true tilt stays < 0.1 deg."""
    cfg = load_config("configs/tank_and_cameras.yaml")
    cams_nom = cameras_from_config(cfg)
    _, corners_3d = create_charuco_board(7, 5, 0.080, 0.060)
    bw, bh, thick = 7 * 0.080, 5 * 0.080, 0.005
    T_fb = np.eye(4)
    T_fb[0, 0], T_fb[2, 2], T_fb[0, 3], T_fb[2, 3] = -1.0, -1.0, bw, thick

    # Case 1: True 1.0 deg viewport tilt on cam_1 (around X)
    n1_tilted = Rotation.from_euler("xy", [1.0, 0.0], degrees=True).as_matrix() @ np.array([0.0, 0.0, 1.0])
    cam1_true = replace(cams_nom[0], port_normal_cam=n1_tilted)
    dets1, dets2, T_w_b0 = _synth_board_detections(cam1_true, cams_nom[1], corners_3d, bw, bh, T_fb, n_views=18, noise_px=0.05, seed=56)
    res_tilt = calibrate_dual_submerged_rig(
        cams_nom[0], cams_nom[1], corners_3d, dets1, dets2, T_w_board0=T_w_b0,
        cam2_sees_back_face=True, board_thickness_m=thick, board_width_m=bw, optimize_port_tilt=True,
    )
    t1 = np.array(res_tilt["port_tilt_cam1_deg"])
    t2 = np.array(res_tilt["port_tilt_cam2_deg"])
    err_tilt1 = float(np.linalg.norm(t1 - np.array([1.0, 0.0])))
    err_tilt2 = float(np.linalg.norm(t2))
    print(f"\n[WP5.6 1deg] est cam1={t1.round(3)} deg (err={err_tilt1:.3f}), cam2={t2.round(3)} deg | corr_shape={res_tilt['rig_param_corr'].shape}")
    assert err_tilt1 < 0.20, f"Expected 1 deg tilt error < 0.20 deg, got {err_tilt1:.3f}"
    assert err_tilt2 < 0.20
    assert res_tilt["rig_param_corr"] is not None and res_tilt["rig_param_corr"].shape == (10, 10)

    # Case 2: Zero true tilt must not drift > 0.10 deg
    dets1_z, dets2_z, T_w_b0_z = _synth_board_detections(cams_nom[0], cams_nom[1], corners_3d, bw, bh, T_fb, n_views=18, noise_px=0.05, seed=57)
    res_zero = calibrate_dual_submerged_rig(
        cams_nom[0], cams_nom[1], corners_3d, dets1_z, dets2_z, T_w_board0=T_w_b0_z,
        cam2_sees_back_face=True, board_thickness_m=thick, board_width_m=bw, optimize_port_tilt=True,
    )
    drift = max(float(np.linalg.norm(res_zero["port_tilt_cam1_deg"])), float(np.linalg.norm(res_zero["port_tilt_cam2_deg"])))
    print(f"[WP5.6 0deg] max zero-tilt drift = {drift:.4f} deg")
    assert drift < 0.10, f"Expected zero-tilt drift < 0.10 deg, got {drift:.4f}"
