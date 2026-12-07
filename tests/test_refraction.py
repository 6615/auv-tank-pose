"""Flat-port Snell refraction roundtrip and physical domain checks."""

from __future__ import annotations

import numpy as np

from auv_tank_pose.config import cameras_from_config, load_config


def test_flatport_snell_roundtrip_and_domain(proj_root) -> None:
    cfg = load_config(proj_root / "configs/tank_and_cameras.yaml")
    cam1 = cameras_from_config(cfg)[0]

    uv_in = np.array([[420.0, 260.0], [960.0, 540.0], [1510.0, 810.0]], dtype=np.float64)
    oc, dc = cam1.pixel_to_water_ray_cam(uv_in, force_pinhole=False)
    pts_c = oc + 2.5 * dc
    uv_rt, ok_rt = cam1.project_cam_point(pts_c, force_pinhole=False, return_valid=True)
    rt_err = float(np.max(np.linalg.norm(uv_rt - uv_in, axis=1)))
    assert np.all(ok_rt) and rt_err < 1e-8

    invalid_pts = np.array([[0.0, 0.0, -2.0], [0.2, 0.1, 0.001], [0.0, 0.0, 0.0]], dtype=np.float64)
    uv_inv, ok_inv = cam1.project_cam_point(invalid_pts, force_pinhole=False, return_valid=True)
    assert not np.any(ok_inv) and np.all(np.isnan(uv_inv))
