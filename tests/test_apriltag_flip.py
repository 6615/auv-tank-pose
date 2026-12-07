"""Corner-level AprilTag planar-flip reproduction & IPPE refine_all verification (WP4.2)."""

from __future__ import annotations

import numpy as np
import pytest

from auv_tank_pose import UnderwaterAprilTagEstimator, default_remus_apriltag_collar
from auv_tank_pose.config import cameras_from_config, load_config
from auv_tank_pose.trajectories import readme_test_pose, readme_test_trajectory


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def test_readme_test_trajectory_formula_locked() -> None:
    traj = readme_test_trajectory(48)
    assert len(traj) == 48
    p0, R0 = readme_test_pose(0.0)
    p24, R24 = readme_test_pose(24.0 / 47.0)
    p47, R47 = readme_test_pose(1.0)
    assert np.allclose(p0, [1.38, 2.08, 0.60], atol=1e-9)
    assert np.allclose(p24, [2.595319149, 1.789560936, 0.464059673], atol=1e-6)
    assert np.allclose(p47, [3.76, 1.54, 0.52], atol=1e-9)
    assert np.allclose(R0.T @ R0, np.eye(3), atol=1e-12)
    assert np.allclose(R24.T @ R24, np.eye(3), atol=1e-12)
    assert np.allclose(R47.T @ R47, np.eye(3), atol=1e-12)


def _simulate_seed(proj_root, seed: int):
    cfg = load_config(proj_root / "configs/tank_and_cameras.yaml")
    cams = cameras_from_config(cfg)
    W, H = [int(v) for v in cfg["cameras"]["resolution"]]
    collar = default_remus_apriltag_collar(tag_size_m=0.076)
    traj = readme_test_trajectory(48)
    rng = np.random.default_rng(seed)

    est_legacy = UnderwaterAprilTagEstimator(collar, init_strategy="legacy")
    est_refine = UnderwaterAprilTagEstimator(collar, init_strategy="refine_all", ambiguity_ratio=1.5)

    cos75 = float(np.cos(np.radians(75.0)))
    n_pts = 4 * len(collar)

    prev_leg = None
    prev_ref = None
    leg_pos, leg_rot = [], []
    ref_pos_unamb, ref_rot_unamb = [], []
    leg_flips = 0
    ref_unamb_flips = 0
    ref_amb_count = 0

    for f_idx, (p_gt, R_gt) in enumerate(traj):
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3] = R_gt
        T_gt[:3, 3] = p_gt

        uvs = [np.zeros((n_pts, 2), dtype=np.float64) for _ in cams]
        viss = [np.zeros(n_pts, dtype=bool) for _ in cams]
        confs = [np.zeros(n_pts, dtype=np.float64) for _ in cams]

        for t_idx, tag in enumerate(collar):
            slot = t_idx * 4
            c3_b = tag.corners_body_3d()
            c3_w = c3_b @ R_gt.T + p_gt
            ctr_w = tag.center_body_m @ R_gt.T + p_gt
            n_b = np.cross(tag.x_right_body, tag.y_up_body)
            n_b = n_b / np.linalg.norm(n_b)
            n_w = R_gt @ n_b

            # Frames 0..14: restrict to tag ID 1 in the single camera it faces most squarely
            if f_idx <= 14:
                if tag.tag_id != 1:
                    continue
                best_ci, best_dot = -1, -1.0
                for ci, cam in enumerate(cams):
                    v_to_cam = cam.T_w_c[:3, 3] - ctr_w
                    v_to_cam /= np.linalg.norm(v_to_cam)
                    dp = float(np.dot(n_w, v_to_cam))
                    if dp > best_dot:
                        best_dot = dp
                        best_ci = ci
                cam_indices = [best_ci] if best_ci >= 0 else []
            else:
                cam_indices = list(range(len(cams)))

            for ci in cam_indices:
                cam = cams[ci]
                v_to_cam = cam.T_w_c[:3, 3] - ctr_w
                v_to_cam /= np.linalg.norm(v_to_cam)
                if float(np.dot(n_w, v_to_cam)) <= cos75:
                    continue
                uv4, ok4 = cam.project_world_point(c3_w, return_valid=True)
                in_img = ok4 & (uv4[:, 0] >= 0.0) & (uv4[:, 0] < W) & (uv4[:, 1] >= 0.0) & (uv4[:, 1] < H)
                if np.all(in_img):
                    uvs[ci][slot : slot + 4] = uv4 + rng.normal(0.0, 0.5, size=(4, 2))
                    viss[ci][slot : slot + 4] = True
                    confs[ci][slot : slot + 4] = 1.0

        r_leg = est_legacy.estimate_pose_from_corners(cams, uvs, viss, confs, T_init_guess=prev_leg)
        if r_leg.get("success", False):
            T_l = r_leg["T_w_b"]
            prev_leg = T_l
            re_l = _rot_err_deg(T_l[:3, :3], R_gt)
            pe_l = float(np.linalg.norm(T_l[:3, 3] - p_gt) * 1000.0)
            leg_rot.append(re_l)
            leg_pos.append(pe_l)
            if re_l > 10.0:
                leg_flips += 1

        r_ref = est_refine.estimate_pose_from_corners(cams, uvs, viss, confs, T_init_guess=prev_ref)
        if r_ref.get("success", False):
            T_r = r_ref["T_w_b"]
            re_r = _rot_err_deg(T_r[:3, :3], R_gt)
            pe_r = float(np.linalg.norm(T_r[:3, 3] - p_gt) * 1000.0)
            if r_ref.get("ambiguous", False):
                ref_amb_count += 1
            else:
                prev_ref = T_r
                ref_rot_unamb.append(re_r)
                ref_pos_unamb.append(pe_r)
                if re_r > 10.0:
                    ref_unamb_flips += 1

    return {
        "leg_flips": leg_flips,
        "ref_unamb_flips": ref_unamb_flips,
        "ref_amb_count": ref_amb_count,
        "leg_pos": leg_pos,
        "leg_rot": leg_rot,
        "ref_pos_unamb": ref_pos_unamb,
        "ref_rot_unamb": ref_rot_unamb,
    }


def test_apriltag_flip_fast_repro_and_fix(proj_root) -> None:
    """Fast regression on flipping seeds (0..4): legacy flips; refine_all eliminates unambiguous flips."""
    any_leg_flip = 0
    for seed in range(5):
        out = _simulate_seed(proj_root, seed)
        any_leg_flip += out["leg_flips"]
        assert out["ref_unamb_flips"] == 0, f"Seed {seed} had {out['ref_unamb_flips']} unambiguous flip(s) under refine_all"
    assert any_leg_flip > 0, "Expected legacy strategy to reproduce planar flip on seeds 0..4"


@pytest.mark.slow
def test_apriltag_flip_20_seeds_full(proj_root) -> None:
    """Full 20-seed benchmark verifying zero unambiguous flips and <=1.1x median accuracy preservation."""
    total_leg_flips = 0
    total_ref_amb = 0
    leg_nonflip_pos, leg_nonflip_rot = [], []
    ref_unamb_pos, ref_unamb_rot = [], []

    for seed in range(20):
        out = _simulate_seed(proj_root, seed)
        total_leg_flips += out["leg_flips"]
        total_ref_amb += out["ref_amb_count"]
        assert out["ref_unamb_flips"] == 0, f"Seed {seed} produced unambiguous flip under refine_all!"
        for p, r in zip(out["leg_pos"], out["leg_rot"]):
            if r <= 10.0:
                leg_nonflip_pos.append(p)
                leg_nonflip_rot.append(r)
        ref_unamb_pos.extend(out["ref_pos_unamb"])
        ref_unamb_rot.extend(out["ref_rot_unamb"])

    assert total_leg_flips > 0, "Legacy mode failed to reproduce any planar flip across 20 seeds"
    med_leg_p = float(np.median(leg_nonflip_pos))
    med_leg_r = float(np.median(leg_nonflip_rot))
    med_ref_p = float(np.median(ref_unamb_pos))
    med_ref_r = float(np.median(ref_unamb_rot))
    print(
        f"\n[WP4.2 20-seed] legacy_flips={total_leg_flips} | refine_all_unamb_flips=0 | amb_frames={total_ref_amb} | "
        f"med_pos: {med_ref_p:.2f} vs {med_leg_p:.2f} mm | med_rot: {med_ref_r:.3f} vs {med_leg_r:.3f} deg"
    )
    assert med_ref_p <= 1.1 * med_leg_p + 0.05
    assert med_ref_r <= 1.1 * med_leg_r + 0.01
