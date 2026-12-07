#!/usr/bin/env python3
"""
Verification & Baseline Demo on Real Tank (5.28 x 3.52 x 1.28 m) + Real REMUS.stl Keypoints.

Demonstrates:
1. Dual submerged inner-diagonal camera extrinsics T_{C2 <- C1} across the 5.74 m diagonal.
2. Visibility & pixel footprint of the 0.778 m REMUS AUV starting from P0 = (1.47, 2.10, Z) across the tank.
3. Naive Pinhole vs Exact Snell Refractive Multi-View 6D Pose accuracy (including Roll angle!).
"""

from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    SubmergedCamera,
    compute_relative_extrinsics,
    estimate_pose_multiview_refractive,
    look_at_extrinsics,
)


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    R_diff = R_est.T @ R_gt
    trace = np.clip((np.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(trace)))


def main() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "tank_and_cameras.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    media = cfg["media"]
    res_w, res_h = cfg["cameras"]["resolution"]
    cams = []
    T_w_cams = []
    for key in ("cam_1", "cam_2"):
        cc = cfg["cameras"][key]
        K = np.array(
            [[cc["fx"], 0.0, cc["cx"]], [0.0, cc["fy"], cc["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        T_w_c = look_at_extrinsics(cc["position_world_m"], cc["look_at_world_m"])
        T_w_cams.append(T_w_c)
        cams.append(
            SubmergedCamera(
                K=K,
                T_w_c=T_w_c,
                port_type=cc["port_type"],
                port_distance_m=cc["port_distance_m"],
                port_glass_thickness_m=cc["port_glass_thickness_m"],
                n_air=media["n_air"],
                n_glass=media["n_glass"],
                n_water=media["n_water"],
            )
        )

    Lx, Ly, Hz = cfg["tank"]["length_m"], cfg["tank"]["width_m"], cfg["tank"]["height_m"]
    T_c2_c1 = compute_relative_extrinsics(T_w_cams[0], T_w_cams[1])
    print(f"=== 1. {Lx:.2f}x{Ly:.2f}x{Hz:.2f}m Inner-Glass Tank: Dual Diagonal Extrinsics T_{{C2 <- C1}} ===")
    print(np.array2string(T_c2_c1, precision=4, suppress_small=True))
    print(f"Diagonal camera baseline: {np.linalg.norm(T_c2_c1[:3, 3]):.3f} m\n")

    kpt_dict = cfg["torpedo_auv"]["keypoints_body_m"]
    pts_body = np.array(list(kpt_dict.values()), dtype=np.float64)

    # Trajectory starting at X=1.47, Y=2.10 (P0 horizontal coords) and cruising along X to 4.10m
    rng = np.random.default_rng(42)
    pinhole_pos_errs, pinhole_rot_errs = [], []
    refrac_pos_errs, refrac_rot_errs, roll_errs = [], [], []
    px_spans_c1, px_spans_c2 = [], []

    for step, x_pos in enumerate(np.linspace(1.38, 3.76, 10)):
        y_pos = 2.10 - 0.45 * (step / 9.0) + 0.10 * np.sin(step * 0.7)
        z_pos = 0.52 + 0.08 * np.cos(step * 0.5)
        rpy_gt = np.array([18.0 * np.sin(step * 0.5), -5.0, -10.0 + 8.0 * np.cos(step * 0.4)])

        T_gt = np.eye(4)
        T_gt[:3, :3] = Rotation.from_euler("xyz", rpy_gt, degrees=True).as_matrix()
        T_gt[:3, 3] = [x_pos, y_pos, z_pos]

        pts_world_gt = pts_body @ T_gt[:3, :3].T + T_gt[:3, 3]
        obs_uv = []
        vis_masks = []
        for c_idx, cam in enumerate(cams):
            uv = cam.project_world_point(pts_world_gt) + rng.normal(0.0, 0.5, size=(len(pts_body), 2))
            in_fov = (uv[:, 0] >= 0) & (uv[:, 0] < res_w) & (uv[:, 1] >= 0) & (uv[:, 1] < res_h)
            obs_uv.append(uv)
            vis_masks.append(in_fov)
            span = float(np.linalg.norm(uv[0] - uv[1]))  # nose-to-tail pixel length
            if c_idx == 0:
                px_spans_c1.append(span)
            else:
                px_spans_c2.append(span)

        res_pin = estimate_pose_multiview_refractive(cams, pts_body, obs_uv, vis_masks, force_pinhole=True)
        pinhole_pos_errs.append(np.linalg.norm(res_pin["T_w_b"][:3, 3] - T_gt[:3, 3]) * 1000.0)
        pinhole_rot_errs.append(rotation_error_deg(res_pin["T_w_b"][:3, :3], T_gt[:3, :3]))

        res_ref = estimate_pose_multiview_refractive(cams, pts_body, obs_uv, vis_masks, force_pinhole=False)
        refrac_pos_errs.append(np.linalg.norm(res_ref["T_w_b"][:3, 3] - T_gt[:3, 3]) * 1000.0)
        refrac_rot_errs.append(rotation_error_deg(res_ref["T_w_b"][:3, :3], T_gt[:3, :3]))
        rpy_est = Rotation.from_matrix(res_ref["T_w_b"][:3, :3]).as_euler("xyz", degrees=True)
        roll_errs.append(abs(rpy_est[0] - rpy_gt[0]))

    print(f"REMUS Apparent Pixel Length -> Cam1: {min(px_spans_c1):.0f}~{max(px_spans_c1):.0f} px | Cam2: {min(px_spans_c2):.0f}~{max(px_spans_c2):.0f} px")
    print("=== 2. 10-Frame Real-Scale REMUS Trajectory Evaluation (0.5 px 2D noise) ===")
    print(
        f"[Naive In-Air Pinhole]   Mean Pos Error: {np.mean(pinhole_pos_errs):7.2f} mm | "
        f"Mean Rot Error: {np.mean(pinhole_rot_errs):5.2f} deg"
    )
    print(
        f"[Snell Refractive PnP]   Mean Pos Error: {np.mean(refrac_pos_errs):7.2f} mm | "
        f"Mean Rot Error: {np.mean(refrac_rot_errs):5.2f} deg | Mean Roll Error: {np.mean(roll_errs):5.2f} deg"
    )
    assert np.mean(refrac_pos_errs) < 5.0 and np.mean(refrac_rot_errs) < 0.5
    print(f"\n[PASS] {Lx:.2f}x{Ly:.2f}x{Hz:.2f}m tank + REMUS.stl refractive 6D pose geometry verified!")


if __name__ == "__main__":
    main()
