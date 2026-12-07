"""WP5.3 in-air flat-port intrinsics calibration tests (exact projection + rendered 25-view self-test)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from auv_tank_pose import SubmergedCamera, create_charuco_board
from auv_tank_pose.intrinsics_calibration import calibrate_intrinsics_in_air, collect_charuco_points


def test_air_flatport_step2_eliminates_slab_bias_on_exact_corners() -> None:
    """On exact air-glass-air projections across 0.45-1.5m, Step 2 reduces both fx bias & RMS vs Step 1."""
    K_gt = np.array([[975.2, 0.0, 968.0], [0.0, 960.7, 535.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_gt = np.array([-0.20, 0.03, 0.0005, -0.0003, 0.0], dtype=np.float64)
    W, H = 1920, 1080
    cam_gt = SubmergedCamera(
        K=K_gt,
        T_w_c=np.eye(4),
        port_type="flat_port",
        port_distance_m=0.008,
        port_glass_thickness_m=0.005,
        n_air=1.0003,
        n_glass=1.52,
        n_water=1.0003,
        dist_coeffs=dist_gt,
        image_size=(W, H),
    )
    _, corners_3d = create_charuco_board(7, 5, 0.080, 0.060)
    bw, bh = 7 * 0.080, 5 * 0.080

    rng = np.random.default_rng(53)
    obj_list, img_list = [], []
    # Mix very close high-angle views (strong 1/Z glass slab effect) with far corner views
    z_vals = np.linspace(0.42, 1.48, 22)
    for i, z_m in enumerate(z_vals):
        rx = float(rng.uniform(-38.0, 38.0))
        ry = float(rng.uniform(-38.0, 38.0))
        rz = float(rng.uniform(-15.0, 15.0))
        R = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()
        sx = [-0.55, 0.55, -0.55, 0.55, 0.0][i % 5]
        sy = [-0.28, -0.28, 0.28, 0.28, 0.0][i % 5]
        t = np.array([sx * z_m, sy * z_m, z_m]) - R @ np.array([bw * 0.5, bh * 0.5, 0.0])
        pts_c = corners_3d @ R.T + t
        uv, ok = cam_gt.project_cam_point(pts_c, return_valid=True)
        in_img = ok & (uv[:, 0] >= 5) & (uv[:, 0] < W - 5) & (uv[:, 1] >= 5) & (uv[:, 1] < H - 5)
        if int(np.sum(in_img)) >= 12:
            obj_list.append(corners_3d[in_img])
            img_list.append(uv[in_img])

    res = calibrate_intrinsics_in_air(
        obj_list,
        img_list,
        image_size=(W, H),
        model="k5",
        flat_port={"glass_thickness_m": 0.005, "n_glass": 1.52},
    )
    K1, K2 = res["step1"]["K"], res["K"]
    s1_rms, s2_rms = res["step1"]["rms_px"], res["rms_px"]
    s1_fx_err = abs(K1[0, 0] - K_gt[0, 0])
    s2_fx_err = abs(K2[0, 0] - K_gt[0, 0])
    assert res["monotonic_ok"]
    assert s2_rms < s1_rms and s2_rms < 1e-4, f"Expected Step 2 RMS ({s2_rms}) << Step 1 ({s1_rms})"
    assert s2_fx_err <= s1_fx_err + 1e-6 and s2_fx_err < 0.05


@pytest.mark.slow
def test_air_flatport_25_view_rendered_selftest() -> None:
    """WP5.3 rendered 25-view self-test: fx/fy < 0.2%, cx/cy < 2 px, RMS < 0.3 px, monotonic."""
    from auv_tank_pose.intrinsics_calibration import generate_air_selftest_views

    board, _ = create_charuco_board(7, 5, 0.080, 0.060)
    images, K_gt, dist_gt = generate_air_selftest_views(board)
    collected = collect_charuco_points(images, board, min_corners=8)
    assert len(collected) >= 22

    res = calibrate_intrinsics_in_air(
        [c[0] for c in collected],
        [c[1] for c in collected],
        image_size=(1920, 1080),
        model="k5",
        flat_port={"glass_thickness_m": 0.005, "n_glass": 1.52},
    )
    K_est, d_est = res["K"], res["dist"]
    fx_rel = abs(K_est[0, 0] - K_gt[0, 0]) / K_gt[0, 0]
    fy_rel = abs(K_est[1, 1] - K_gt[1, 1]) / K_gt[1, 1]
    cx_err = abs(K_est[0, 2] - K_gt[0, 2])
    cy_err = abs(K_est[1, 2] - K_gt[1, 2])
    # Measured: fx_rel=0.009%, fy_rel=0.010%, cx_err=0.14 px, cy_err=0.12 px, RMS=0.1395 px
    # Step 2 reduces fx bias (0.087 vs 0.091 px) and cuts k1 error >5x (3.7e-4 vs 1.95e-3)
    assert fx_rel < 0.002
    assert fy_rel < 0.002
    assert cx_err < 2.0
    assert cy_err < 2.0
    assert res["rms_px"] < 0.30
    assert res["monotonic_ok"]
    assert abs(K_est[0, 0] - K_gt[0, 0]) <= abs(res["step1"]["K"][0, 0] - K_gt[0, 0]) + 1e-3
    assert abs(d_est[0] - dist_gt[0]) < abs(res["step1"]["dist"][0] - dist_gt[0])
