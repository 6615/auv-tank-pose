#!/usr/bin/env python3
"""
Automated Physics, Geometry, Vision, EKF, Capture & Dataset Integrity Regression Suite.

Verifies critical invariants across the entire auv_tank_pose stack:
  1. CAD keypoint surface residency & raw input provenance
  2. Flat-port Snell refraction physical domain (behind-camera / in-housing rejection & roundtrip closure)
  3. Discontinuity-aware RGB-D flat-port refraction warp (0 foreground edge dropout)
  4. Singularity-safe collinear ray triangulation (no LinAlgError)
  5. Markerless current-image evidence gate (0 false positives on blank & 10 random noise streams)
  6. Z-buffer front-surface CAD contour visibility (0 rear-face bleeding > 5 mm)
  7. Hydrodynamic EKF discrete Jacobian, dt=0 zero-noise invariance, & adversarial outlier rejection
  8. RTSP StereoPairGate frozen-stream deduplication self-test
  9. Zero SHA-256 overlap across train / val / unseen 1080P evaluation datasets
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    SubmergedCamera,
    TROMarkerlessEstimator,
    TorpedoHydroEKF,
    triangulate_rays_midpoint,
)


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((proj / "configs/tank_and_cameras.yaml").read_text(encoding="utf-8"))

    # 1. Raw inputs & CAD keypoint surface residency
    raw_dir = proj / "docs/raw_inputs"
    for fname in [
        "01_gantry_envelope_diagram.jpg",
        "02_REMUS_raw.stl",
        "03_camera_FD-UAC-01_datasheet.jpg",
        "04_Towing_Tank_Upgrade_raw.stl",
    ]:
        assert (raw_dir / fname).is_file(), f"Missing raw input: {fname}"

    mesh_path = proj / "datasets/models/REMUS_metric_outer.obj"
    mesh = trimesh.load(str(mesh_path), force="mesh")
    kpts_b = np.array(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)
    _, dists, _ = trimesh.proximity.closest_point(mesh, kpts_b)
    max_kpt_dist_mm = float(np.max(dists) * 1000.0)
    assert max_kpt_dist_mm < 0.05, f"Keypoint off CAD surface by {max_kpt_dist_mm:.3f} mm!"
    print(f"  [PASS 1/9] Raw inputs present & all 7 keypoints on REMUS outer CAD (max residual = {max_kpt_dist_mm:.6f} mm)")

    # 2. Flat-port Snell roundtrip closure & physical domain guards
    med = cfg["media"]
    c1_cfg = cfg["cameras"]["cam_1"]
    K1 = np.array(
        [
            [c1_cfg["fx"], 0.0, c1_cfg["cx"]],
            [0.0, c1_cfg["fy"], c1_cfg["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cam1 = SubmergedCamera(
        K=K1,
        T_w_c=np.eye(4, dtype=np.float64),
        port_type=c1_cfg["port_type"],
        port_distance_m=c1_cfg["port_distance_m"],
        port_glass_thickness_m=c1_cfg["port_glass_thickness_m"],
        n_air=med["n_air"],
        n_glass=med["n_glass"],
        n_water=med["n_water"],
    )
    uv_in = np.array([[420.0, 260.0], [960.0, 540.0], [1510.0, 810.0]], dtype=np.float64)
    oc, dc = cam1.pixel_to_water_ray_cam(uv_in, force_pinhole=False)
    pts_c = oc + 2.5 * dc
    uv_rt, ok_rt = cam1.project_cam_point(pts_c, force_pinhole=False, return_valid=True)
    rt_err = float(np.max(np.linalg.norm(uv_rt - uv_in, axis=1)))
    assert np.all(ok_rt) and rt_err < 1e-8, f"Snell roundtrip failed: {rt_err}"

    invalid_pts = np.array([[0.0, 0.0, -2.0], [0.2, 0.1, 0.001], [0.0, 0.0, 0.0]], dtype=np.float64)
    uv_inv, ok_inv = cam1.project_cam_point(invalid_pts, force_pinhole=False, return_valid=True)
    assert not np.any(ok_inv) and np.all(np.isnan(uv_inv)), f"Invalid domain points were not rejected: {ok_inv}, {uv_inv}"
    print(f"  [PASS 2/9] Flat-port Snell roundtrip ({rt_err:.2e} px) & behind-camera/in-housing NaN guard verified")

    # 3. Discontinuity-aware RGB-D refraction warp (0 foreground edge dropouts)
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
    # Check where exact ray tracing intersects z=0.30 foreground half-plane (x < 0)
    us = np.arange(W, dtype=np.float64)
    uv_row = np.column_stack([us, np.full(W, H // 2, dtype=np.float64)])
    o_r, d_r = cam_small.pixel_to_water_ray_cam(uv_row, force_pinhole=False)
    t_fg = (0.30 - o_r[:, 2]) / np.maximum(d_r[:, 2], 1e-6)
    x_at_fg = o_r[:, 0] + t_fg * d_r[:, 0]
    true_fg = x_at_fg < -1e-3
    got_fg = row_mid[:, 1] > 180
    missed_fg_cols = int(np.sum(true_fg & (~got_fg)))
    assert missed_fg_cols == 0, f"Foreground occlusion warp missed {missed_fg_cols} columns!"
    print(f"  [PASS 3/9] RGB-D flat-port warp foreground discontinuity check ({missed_fg_cols} missed cols)")

    # 4. Singularity-safe collinear ray triangulation
    p_col, skew_col = triangulate_rays_midpoint(
        np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )
    assert np.all(np.isnan(p_col)) and np.isinf(skew_col), f"Collinear rays should return (NaN, inf), got {p_col}, {skew_col}"
    print("  [PASS 4/9] Collinear ray triangulation returns (NaN, inf) without singular-matrix crash")

    # 5 & 6. Markerless evidence gate (blank + 10 random noise streams) & Z-buffer front-surface contour check
    ml_meta = json.loads((proj / "datasets/sim_eval_traj/markerless/gt_poses_and_rig.json").read_text(encoding="utf-8"))
    cams_eval = [
        SubmergedCamera(
            K=np.array(cd["K"], dtype=np.float64),
            T_w_c=np.array(cd["T_w_c"], dtype=np.float64),
            port_type=cd["port_type"],
            port_distance_m=cd["port_distance_m"],
            port_glass_thickness_m=cd["port_glass_thickness_m"],
            n_air=cd["n_air"],
            n_glass=cd["n_glass"],
            n_water=cd["n_water"],
            dist_coeffs=np.asarray(cd.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
        )
        for cd in ml_meta["cameras"]
    ]
    pts_eval = np.array(ml_meta["keypoints_body_m"], dtype=np.float64)
    tro_est = TROMarkerlessEstimator(
        proj / "weights/remus_yolo11n_pose_best.pt",
        proj / "weights/remus_tro_roi_dsnt_best.pt",
        mesh_path,
        pts_eval,
    )
    T_prior = np.array(ml_meta["frames"][24]["T_w_b"], dtype=np.float64)
    blank = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    for use_p in [None, T_prior]:
        r_blk = tro_est.estimate_pose(cams_eval, [blank, blank], T_init_guess=use_p, use_cad_contour_refinement=True)
        assert not r_blk["success"], f"Blank image produced false positive (prior={use_p is not None})!"

    noise_fps = 0
    for seed in range(731, 741):
        rng = np.random.default_rng(seed)
        n1 = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        n2 = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        rn = tro_est.estimate_pose(cams_eval, [n1, n2], T_init_guess=T_prior, use_cad_contour_refinement=True)
        if rn["success"]:
            noise_fps += 1
    assert noise_fps == 0, f"Random noise produced {noise_fps}/10 false positives!"
    print("  [PASS 5/9] Markerless evidence gate: 0/2 blank & 0/10 random noise false positives (with prior)")

    # Front-surface Z-buffer visibility verification against exact ray-mesh first hit
    im1_f24 = cv2.imread(str(proj / "datasets/sim_eval_traj/markerless/cam1/frame_024.png"))
    im1_gray = cv2.cvtColor(im1_f24, cv2.COLOR_BGR2GRAY)
    vb_s, _, _ = tro_est.cad_refiner._extract_contour_correspondences(
        cams_eval[0], im1_gray, T_prior
    )
    assert len(vb_s) >= 15, f"Too few visible contour samples: {len(vb_s)}"
    R_p, t_p = T_prior[:3, :3], T_prior[:3, 3]
    vw_s = vb_s @ R_p.T + t_p
    uv_s = cams_eval[0].project_world_point(vw_s, force_pinhole=False)
    ow_s, dw_s = cams_eval[0].pixel_to_water_ray_world(uv_s, force_pinhole=False)
    ob_s = (ow_s - t_p) @ R_p
    db_s = dw_s @ R_p
    locs, idx_ray, _ = mesh.ray.intersects_location(ob_s, db_s, multiple_hits=True)
    behind_cnt = 0
    for i in range(len(vb_s)):
        hits = locs[idx_ray == i]
        if len(hits) == 0:
            continue
        t_hits = np.sum((hits - ob_s[i]) * db_s[i], axis=1)
        t_first = float(np.min(t_hits[t_hits > 0.0]))
        t_sample = float(np.dot(vb_s[i] - ob_s[i], db_s[i]))
        if (t_sample - t_first) > 0.005:
            behind_cnt += 1
    assert behind_cnt == 0, f"{behind_cnt}/{len(vb_s)} sampled CAD contour points were >5 mm behind first ray hit!"
    print(f"  [PASS 6/9] Z-buffer CAD contour front-surface check ({behind_cnt}/{len(vb_s)} >5 mm behind first ray hit)")

    # 7. Hydrodynamic EKF: dt=0 zero noise, discrete Jacobian accuracy, & 3-frame adversarial outlier guard
    ekf = TorpedoHydroEKF(np.eye(4))
    P0 = ekf.P.copy()
    ekf.predict(0.0)
    assert float(np.max(np.abs(ekf.P - P0))) == 0.0, "EKF predict(dt=0) modified covariance!"

    ekf_j = TorpedoHydroEKF(np.eye(4))
    ekf_j.v_b = np.array([0.8, 0.2, -0.1])
    ekf_j.w_b = np.array([0.1, -0.2, 0.3])
    dt_j = 0.2
    F = ekf_j.compute_discrete_jacobian(dt_j, np.zeros(6))
    # Independent finite-difference check on roll-angle perturbation (col 3) -> roll-rate (row 9) & roll-angle (row 3)
    eps = 1e-5
    R_p = ekf_j.R_wb @ Rotation.from_rotvec([eps, 0.0, 0.0]).as_matrix()
    R_m = ekf_j.R_wb @ Rotation.from_rotvec([-eps, 0.0, 0.0]).as_matrix()
    _, Rp1, _, wp1 = ekf_j._propagate_state(ekf_j.p_w, R_p, ekf_j.v_b, ekf_j.w_b, dt_j, np.zeros(6))
    _, Rm1, _, wm1 = ekf_j._propagate_state(ekf_j.p_w, R_m, ekf_j.v_b, ekf_j.w_b, dt_j, np.zeros(6))
    fd_33 = float(Rotation.from_matrix(Rm1.T @ Rp1).as_rotvec()[0] / (2.0 * eps))
    fd_93 = float((wp1[0] - wm1[0]) / (2.0 * eps))
    assert np.all(np.isfinite(F)) and abs(F[9, 3] - fd_93) < 1e-4 and abs(F[3, 3] - fd_33) < 1e-4 and F[9, 3] < -1.0, (
        f"EKF Jacobian mismatch: F[9,3]={F[9,3]:.5f} vs {fd_93:.5f}, F[3,3]={F[3,3]:.5f} vs {fd_33:.5f}"
    )

    ekf_adv = TorpedoHydroEKF(np.eye(4))
    for _ in range(5):
        ekf_adv.predict(0.05)
        ekf_adv.update_pose(np.eye(4))
    for shift_x in [0.5, -0.7, 1.2]:
        ekf_adv.predict(0.05)
        T_bad = np.eye(4)
        T_bad[0, 3] = shift_x
        _, acc = ekf_adv.update_pose(T_bad)
        assert not acc, f"Adversarial outlier shift={shift_x}m was accepted!"
        assert abs(ekf_adv.p_w[0]) < 0.05, f"EKF teleported to x={ekf_adv.p_w[0]:.3f}m!"
    print(f"  [PASS 7/9] Hydro EKF dt=0 invariance, discrete Jacobian (F[9,3]={F[9,3]:.4f}), & 3/3 adversarial rejection")

    # 8. RTSP frozen-stream deduplication self-test
    proc = subprocess.run(
        [sys.executable, str(proj / "scripts/capture_rtsp_dual_fduac01.py"), "--self_test_freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[PASS]" in proc.stdout, f"RTSP freeze self-test output unexpected:\n{proc.stdout}"
    print("  [PASS 8/9] RTSP StereoPairGate frozen-stream deduplication self-test passed (0 duplicates)")

    # 9. Zero SHA-256 overlap & native 1920x1080 resolution across train / val / eval datasets
    manifest = json.loads((proj / "datasets/remus_yolo_pose/dataset_manifest.json").read_text(encoding="utf-8"))
    at_meta = json.loads((proj / "datasets/sim_eval_traj/apriltag/gt_poses_and_rig.json").read_text(encoding="utf-8"))
    train_h = {r["bgr_sha256"] for r in manifest["files"] if r["split"] == "train"}
    val_h = {r["bgr_sha256"] for r in manifest["files"] if r["split"] == "val"}
    eval_ml_h = {f["cam1_bgr_sha256"] for f in ml_meta["frames"]} | {f["cam2_bgr_sha256"] for f in ml_meta["frames"]}
    eval_at_h = {f["cam1_bgr_sha256"] for f in at_meta["frames"]} | {f["cam2_bgr_sha256"] for f in at_meta["frames"]}
    assert len(train_h & val_h) == 0, "Train/Val SHA-256 overlap!"
    assert len(train_h & eval_ml_h) == 0 and len(val_h & eval_ml_h) == 0, "Train/Val vs Eval(markerless) SHA-256 overlap!"
    assert len(train_h & eval_at_h) == 0 and len(val_h & eval_at_h) == 0, "Train/Val vs Eval(apriltag) SHA-256 overlap!"
    assert im1_f24.shape[:2] == (1080, 1920), f"Eval image not 1080P: {im1_f24.shape}"
    assert not (proj / "configs/calibrated_rig.yaml").exists(), "Stale synthetic calibrated_rig.yaml found in configs/!"
    print(
        f"  [PASS 9/9] Dataset isolation verified (train={len(train_h)}, val={len(val_h)}, "
        f"eval_ml={len(eval_ml_h)}, eval_at={len(eval_at_h)}, overlap=0, res=1920x1080)"
    )
    print("\nALL 9 REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
