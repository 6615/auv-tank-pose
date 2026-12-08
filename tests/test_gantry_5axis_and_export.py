"""Unit tests for 5-axis gantry hand-eye calibration, RTSP-gantry time sync, and auto-dataset export."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from auv_tank_pose.config import cameras_from_config, load_config
from auv_tank_pose.gantry import (
    calibrate_5axis_gantry_hand_eye,
    estimate_gantry_time_offset,
    evaluate_poses_vs_gantry,
    forward_kinematics_5axis_gantry,
)
from auv_tank_pose.real_dataset_export import (
    apply_clamp_and_sting_cutout,
    compute_keypoint_visibilities_refractive,
    export_gantry_runs_to_yolo_dataset,
)


@pytest.mark.parametrize("euler_order", ["ZY", "YZ"])
def test_5axis_hand_eye_recovers_base_and_wrist_lever_arm_both_euler_orders(euler_order: str) -> None:
    rng = np.random.default_rng(20261208 + (1 if euler_order == "YZ" else 0))
    T_tg_gt = np.eye(4, dtype=np.float64)
    T_tg_gt[:3, :3] = Rotation.from_euler("xyz", [1.4, -1.9, 178.7], degrees=True).as_matrix()
    T_tg_gt[:3, 3] = np.array([5.38, 3.52, 0.91], dtype=np.float64)

    T_wc_gt = np.eye(4, dtype=np.float64)
    T_wc_gt[:3, :3] = Rotation.from_euler("xyz", [-0.8, 2.2, -1.5], degrees=True).as_matrix()
    T_wc_gt[:3, 3] = np.array([0.042, -0.015, -0.345], dtype=np.float64)

    pts_g, yaws, pitches, rolls, T_obs = [], [], [], [], []
    for i in range(16):
        xg = float(rng.uniform(0.6, 4.6))
        yg = float(rng.uniform(0.5, 3.0))
        zg = float(rng.uniform(-0.65, -0.15))
        yw = float(rng.uniform(-35.0, 35.0))
        pt = float(rng.uniform(-18.0, 18.0))
        rl = float((i % 3 - 1) * 20.0)
        T_clean = forward_kinematics_5axis_gantry(
            T_tg_gt, xg, yg, zg, yaw_deg=yw, pitch_deg=pt, T_wrist_clamp=T_wc_gt, clamp_roll_deg=rl, wrist_euler_order=euler_order
        )
        Tn = T_clean.copy()
        Tn[:3, 3] += rng.normal(0.0, 0.0007, size=3)
        Tn[:3, :3] = Tn[:3, :3] @ Rotation.from_rotvec(np.radians(rng.normal(0.0, 0.10, size=3))).as_matrix()
        pts_g.append([xg, yg, zg])
        yaws.append(yw)
        pitches.append(pt)
        rolls.append(rl)
        T_obs.append(Tn)

    res = calibrate_5axis_gantry_hand_eye(pts_g, yaws, pitches, T_obs, clamp_roll_deg=rolls, wrist_euler_order=euler_order)
    assert res["five_axis_hand_eye_calibrated"] is True
    assert res["wrist_lever_arm_observable"] is True
    assert res["rms_mm"] <= 3.0 and res["rot_rms_deg"] <= 0.5

    lever_err_mm = float(np.linalg.norm(res["T_wrist_clamp"][:3, 3] - T_wc_gt[:3, 3]) * 1000.0)
    base_err_mm = float(np.linalg.norm(res["T_tank_gantry"][:3, 3] - T_tg_gt[:3, 3]) * 1000.0)
    assert lever_err_mm < 2.5, f"Lever arm error too high: {lever_err_mm:.3f} mm"
    assert base_err_mm < 2.5, f"Base translation error too high: {base_err_mm:.3f} mm"


def test_5axis_hand_eye_flags_unobservable_when_wrist_locked() -> None:
    rng = np.random.default_rng(77)
    T_tg = np.eye(4, dtype=np.float64)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, 3] = [0.0, 0.0, -0.30]
    pts_g = rng.uniform([0.5, 0.5, -0.6], [4.5, 3.0, -0.1], size=(12, 3))
    yaws = np.zeros(12)
    pitches = np.zeros(12)
    T_obs = [forward_kinematics_5axis_gantry(T_tg, *pg, yaw_deg=0.0, pitch_deg=0.0, T_wrist_clamp=T_wc) for pg in pts_g]

    res = calibrate_5axis_gantry_hand_eye(pts_g, yaws, pitches, T_obs)
    assert res["wrist_lever_arm_observable"] is False
    assert res["five_axis_hand_eye_calibrated"] is False


def test_estimate_gantry_time_offset_sub_2ms_recovery_and_6dof_eval() -> None:
    rng = np.random.default_rng(909)
    T_tg = np.eye(4, dtype=np.float64)
    T_tg[:3, :3] = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    T_tg[:3, 3] = np.array([5.28, 3.52, 0.92], dtype=np.float64)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, 3] = np.array([0.03, 0.0, -0.32], dtype=np.float64)

    true_dt = 0.0924  # 92.4 ms RTSP stream lag behind gantry PLC clock
    g_rows = []
    for t in np.linspace(0.0, 6.0, 301):
        xg = 1.0 + 1.6 * (0.5 - 0.5 * np.cos(np.pi * np.clip(t / 4.8, 0.0, 1.0)))
        yg = 1.7 + 0.35 * np.sin(1.3 * t)
        zg = -0.35 + 0.08 * np.cos(0.9 * t)
        yw = 22.0 * np.sin(1.1 * t)
        pt = -9.0 * np.sin(0.8 * t)
        g_rows.append({"t": float(t), "x_g": xg, "y_g": yg, "z_g": zg, "yaw_deg": yw, "pitch_deg": pt, "clamp_roll_deg": 15.0})

    t_cam = np.linspace(0.3, 5.2, 40)
    cam_pts = []
    pose_rows = []
    for k, tc in enumerate(t_cam):
        tg = tc + true_dt
        xg = 1.0 + 1.6 * (0.5 - 0.5 * np.cos(np.pi * np.clip(tg / 4.8, 0.0, 1.0)))
        yg = 1.7 + 0.35 * np.sin(1.3 * tg)
        zg = -0.35 + 0.08 * np.cos(0.9 * tg)
        yw = 22.0 * np.sin(1.1 * tg)
        pt = -9.0 * np.sin(0.8 * tg)
        Tw = forward_kinematics_5axis_gantry(T_tg, xg, yg, zg, yaw_deg=yw, pitch_deg=pt, T_wrist_clamp=T_wc, clamp_roll_deg=15.0)
        p_noisy = Tw[:3, 3] + rng.normal(0.0, 0.0012, size=3)
        if k == 17:
            p_noisy_sync = p_noisy + np.array([0.18, -0.14, 0.09])  # single outlier spike
        else:
            p_noisy_sync = p_noisy
        cam_pts.append(p_noisy_sync)
        R_noisy = Tw[:3, :3] @ Rotation.from_rotvec(np.radians(rng.normal(0.0, 0.25, size=3))).as_matrix()
        q = Rotation.from_matrix(R_noisy).as_quat()
        pose_rows.append(
            {
                "idx": k,
                "t": float(tc),
                "method": "tro_markerless",
                "success": "True",
                "x": p_noisy[0],
                "y": p_noisy[1],
                "z": p_noisy[2],
                "qx": q[0],
                "qy": q[1],
                "qz": q[2],
                "qw": q[3],
            }
        )

    sync = estimate_gantry_time_offset(t_cam, np.asarray(cam_pts), g_rows, T_tg, T_wrist_clamp=T_wc, default_clamp_roll_deg=15.0)
    assert abs(sync["delta_t_s"] - true_dt) * 1000.0 < 2.5, f"Expected <2.5 ms sync error, got {sync}"
    assert sync["rms_before_sync_mm"] > 35.0

    ev_unsynced = evaluate_poses_vs_gantry(pose_rows, g_rows, T_tg, T_wrist_clamp=T_wc, delta_t_s=0.0)
    ev_synced = evaluate_poses_vs_gantry(pose_rows, g_rows, T_tg, T_wrist_clamp=T_wc, delta_t_s=sync["delta_t_s"])
    assert ev_unsynced["tro_markerless"]["pos_median_mm"] > 30.0
    assert ev_synced["tro_markerless"]["pos_median_mm"] < 3.0
    assert ev_synced["tro_markerless"]["rot_so3_median_deg"] < 0.7
    assert "yaw_median_deg" in ev_synced["tro_markerless"]


def test_export_gantry_dataset_run_split_snell_projection_and_clamp_cutout(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[1]
    cfg = load_config(proj / "configs" / "tank_and_cameras.yaml")
    cams = cameras_from_config(cfg)
    kpt_dict = cfg["torpedo_auv"]["keypoints_body_m"]
    pts_b = np.array([kpt_dict[k] for k in kpt_dict], dtype=np.float64)

    # Check analytical self-occlusion & clamp cutout protection directly
    T_wb = np.eye(4, dtype=np.float64)
    T_wb[:3, 3] = np.array([2.6, 1.7, 0.55], dtype=np.float64)
    T_wb[:3, :3] = Rotation.from_euler("xyz", [25.0, -5.0, -35.0], degrees=True).as_matrix()

    uv, vflag = compute_keypoint_visibilities_refractive(cams[0], T_wb, pts_b, (1920, 1080), opaque_tris_body=None)
    assert int(np.sum(vflag > 0)) == 7

    img = np.full((1080, 1920, 3), (120, 95, 60), dtype=np.uint8)
    # Paint bright red clamp at mid-body and bright green markers at all 7 keypoints
    uv_mid, _ = cams[0].project_world_point(T_wb[:3, 3][None, :], return_valid=True)
    cv2.circle(img, tuple(np.round(uv_mid[0]).astype(int)), 22, (0, 0, 255), -1)
    for u, v in uv:
        cv2.circle(img, (int(round(u)), int(round(v))), 4, (0, 255, 0), -1)

    cut_img, mask = apply_clamp_and_sting_cutout(img, cams[0], T_wb, protected_kpts_uv=uv, kpt_keepout_px=15)
    assert np.any(mask > 0)
    # Center clamp red pixel must be erased, while all 7 green keypoint pixels must remain untouched!
    cx_m, cy_m = int(round(uv_mid[0, 0])), int(round(uv_mid[0, 1]))
    assert int(cut_img[cy_m, cx_m, 2]) < 150
    for u, v in uv:
        px, py = int(round(u)), int(round(v))
        assert mask[py, px] == 0
        assert tuple(int(x) for x in cut_img[py, px]) == (0, 255, 0)

    # End-to-end 2-run export checking label Snell round-trip & strict run-level split
    T_tg = np.eye(4, dtype=np.float64)
    runs = []
    for rid, croll in (("run_train", 0.0), ("run_val", 20.0)):
        rdir = tmp_path / rid
        (rdir / "cam1").mkdir(parents=True)
        (rdir / "cam2").mkdir(parents=True)
        g_csv = tmp_path / f"{rid}.csv"
        with open(g_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x_g", "y_g", "z_g", "yaw_deg", "pitch_deg", "clamp_roll_deg"])
            for k in range(10):
                w.writerow([k * 0.1, 2.5 + 0.02 * k, 1.7, 0.55, 15.0, -3.0, croll])
        for f_i in range(2):
            cv2.imwrite(str(rdir / "cam1" / f"pair_{f_i:04d}.jpg"), img)
            cv2.imwrite(str(rdir / "cam2" / f"pair_{f_i:04d}.jpg"), img)
        (rdir / "sync_timestamps.jsonl").write_text(
            "\n".join(json.dumps({"idx": f_i, "t": f_i * 0.2}) for f_i in range(2)) + "\n", encoding="utf-8"
        )
        runs.append({"run_id": rid, "recording_dir": rdir, "gantry_csv": g_csv, "clamp_roll_deg": croll})

    out_ds = tmp_path / "ds"
    manifest = export_gantry_runs_to_yolo_dataset(
        runs=runs, cams=cams, keypoints_body_m=pts_b, T_tank_gantry=T_tg, out_dir=out_ds, val_run_ids=["run_val"]
    )
    assert manifest["train_runs"] == ["run_train"] and manifest["val_runs"] == ["run_val"]
    assert manifest["run_overlap_count"] == 0
    assert manifest["n_train_images"] == 4 and manifest["n_val_images"] == 4

    # Verify normalized label coordinates match exact Snell projection within < 0.05 px
    lbl_txt = (out_ds / "labels" / "train" / "run_train_f0000_cam1.txt").read_text(encoding="utf-8").strip().split()
    assert len(lbl_txt) == 5 + 7 * 3
    T_f0 = forward_kinematics_5axis_gantry(T_tg, 2.5, 1.7, 0.55, yaw_deg=15.0, pitch_deg=-3.0, clamp_roll_deg=0.0)
    uv_gt, _ = cams[0].project_world_point((T_f0[:3, :3] @ pts_b.T).T + T_f0[:3, 3], return_valid=True)
    for k in range(7):
        u_lbl = float(lbl_txt[5 + 3 * k]) * 1920.0
        v_lbl = float(lbl_txt[5 + 3 * k + 1]) * 1080.0
        assert np.hypot(u_lbl - uv_gt[k, 0], v_lbl - uv_gt[k, 1]) < 0.05


def test_cli_self_tests_register_5axis_and_exporter(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[1]
    p1 = subprocess.run(
        [sys.executable, str(proj / "scripts" / "register_gantry.py"), "--self_test_5axis", "--out", str(tmp_path / "he.yaml")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert "[SELF-TEST PASS]" in p1.stdout

    p2 = subprocess.run(
        [sys.executable, str(proj / "scripts" / "export_real_gantry_dataset.py"), "--self_test"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert "[SELF-TEST PASS]" in p2.stdout
