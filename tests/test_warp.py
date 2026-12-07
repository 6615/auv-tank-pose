"""Discontinuity-aware RGB-D flat-port refraction warp test."""

from __future__ import annotations

import numpy as np

from auv_tank_pose import SubmergedCamera


def test_rgbd_flatport_warp_zero_foreground_dropouts() -> None:
    H, W = 180, 320
    K_small = np.array([[220.0, 0.0, W * 0.5], [0.0, 220.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam_small = SubmergedCamera(
        K=K_small,
        T_w_c=np.eye(4),
        port_type="flat_port",
        port_distance_m=0.012,
        port_glass_thickness_m=0.006,
        n_air=1.0,
        n_glass=1.52,
        n_water=1.333,
    )
    rgb_pin = np.zeros((H, W, 3), dtype=np.uint8)
    depth_pin = np.full((H, W), 3.0, dtype=np.float32)
    rgb_pin[:, : W // 2] = (0, 255, 0)
    depth_pin[:, : W // 2] = 0.30
    rgb_pin[:, W // 2 :] = (255, 0, 0)

    rgb_warp = cam_small.warp_pinhole_rgbd_to_flatport(rgb_pin, depth_pin, K_pinhole=K_small)
    row_mid = rgb_warp[H // 2]
    us = np.arange(W, dtype=np.float64)
    uv_row = np.column_stack([us, np.full(W, H // 2, dtype=np.float64)])
    o_r, d_r = cam_small.pixel_to_water_ray_cam(uv_row, force_pinhole=False)
    t_fg = (0.30 - o_r[:, 2]) / np.maximum(d_r[:, 2], 1e-6)
    x_at_fg = o_r[:, 0] + t_fg * d_r[:, 0]
    true_fg = x_at_fg < -1e-3
    got_fg = row_mid[:, 1] > 180
    assert int(np.sum(true_fg & (~got_fg))) == 0
