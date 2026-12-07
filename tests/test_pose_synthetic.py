"""Synthetic 10-frame Snell refractive vs naive pinhole 6D pose test (0.5 px noise)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import estimate_pose_multiview_refractive
from auv_tank_pose.config import cameras_from_config, load_config


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def test_snell_refractive_vs_naive_pinhole_synthetic(proj_root) -> None:
    cfg = load_config(proj_root / "configs/tank_and_cameras.yaml")
    cams = cameras_from_config(cfg)
    res_w, res_h = cfg["cameras"]["resolution"]
    pts_body = np.array(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)

    rng = np.random.default_rng(42)
    pin_pos, ref_pos, ref_rot = [], [], []
    for step, x_pos in enumerate(np.linspace(1.38, 3.76, 10)):
        y_pos = 2.10 - 0.45 * (step / 9.0) + 0.10 * np.sin(step * 0.7)
        z_pos = 0.52 + 0.08 * np.cos(step * 0.5)
        rpy_gt = np.array([18.0 * np.sin(step * 0.5), -5.0, -10.0 + 8.0 * np.cos(step * 0.4)])
        T_gt = np.eye(4)
        T_gt[:3, :3] = Rotation.from_euler("xyz", rpy_gt, degrees=True).as_matrix()
        T_gt[:3, 3] = [x_pos, y_pos, z_pos]

        pts_w = pts_body @ T_gt[:3, :3].T + T_gt[:3, 3]
        obs_uv, vis_masks = [], []
        for cam in cams:
            uv = cam.project_world_point(pts_w) + rng.normal(0.0, 0.5, size=(len(pts_body), 2))
            in_fov = (uv[:, 0] >= 0) & (uv[:, 0] < res_w) & (uv[:, 1] >= 0) & (uv[:, 1] < res_h)
            obs_uv.append(uv)
            vis_masks.append(in_fov)

        r_pin = estimate_pose_multiview_refractive(cams, pts_body, obs_uv, vis_masks, force_pinhole=True)
        r_ref = estimate_pose_multiview_refractive(cams, pts_body, obs_uv, vis_masks, force_pinhole=False)
        pin_pos.append(float(np.linalg.norm(r_pin["T_w_b"][:3, 3] - T_gt[:3, 3]) * 1000.0))
        ref_pos.append(float(np.linalg.norm(r_ref["T_w_b"][:3, 3] - T_gt[:3, 3]) * 1000.0))
        ref_rot.append(_rot_err_deg(r_ref["T_w_b"][:3, :3], T_gt[:3, :3]))

    # Measured on seed=42: Snell mean_pos=1.20 mm, mean_rot=0.22 deg; Pinhole mean_pos=252.27 mm (210x worse)
    mean_ref_pos = float(np.mean(ref_pos))
    mean_ref_rot = float(np.mean(ref_rot))
    mean_pin_pos = float(np.mean(pin_pos))
    assert mean_ref_pos < 5.0
    assert mean_ref_rot < 0.5
    assert mean_pin_pos > 50.0 * mean_ref_pos
