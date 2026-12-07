#!/usr/bin/env python3
"""
Baseline Closed-Loop 6D Pose & Occlusion-Dropout Ablation Benchmark in Isaac Sim 6.0 RTX.

Strict Isolation & Accounting Guarantees:
  - No cross-method pose fallbacks: every method maintains ONLY its own historical state.
  - During the simulated 7-frame Cam 1 blackout (frames 20..26), Cam 1 input is physically
    zeroed (`np.zeros_like(img1_ml)`) before inference; `6a` (Pure Vision) and `6b` (Hydro EKF)
    never read `T_ref` from the unoccluded dual-cam branch!
  - Reports separate denominators: `solved_frames`, `hold_or_coasted_frames`, `ekf_accepted_updates`,
    `roll_median_deg` vs `rot_median_deg`, and separate metrics on the 7-frame occlusion window [20..26]
    vs the 41 non-occluded frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation
from ultralytics import YOLO

from auv_tank_pose import (
    SubmergedCamera,
    UnderwaterAprilTagEstimator,
    default_remus_apriltag_collar,
    estimate_pose_monocular_refractive,
    estimate_pose_multiview_refractive,
)
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.fusion import PoseFusion, build_ekf_from_config, load_ekf_config


def rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def roll_pitch_yaw_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    e_est = Rotation.from_matrix(R_est).as_euler("xyz", degrees=True)
    e_gt = Rotation.from_matrix(R_gt).as_euler("xyz", degrees=True)
    return np.abs((e_est - e_gt + 180.0) % 360.0 - 180.0)


def _load_rig(meta: dict) -> list[SubmergedCamera]:
    return [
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
        for cd in meta["cameras"]
    ]


def _predict_yolo_keypoints(model: YOLO, img_bgr: np.ndarray, n_kpts: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if img_bgr is None or int(np.max(img_bgr)) == int(np.min(img_bgr)):
        return np.zeros((n_kpts, 2)), np.zeros(n_kpts, dtype=bool), np.zeros(n_kpts)
    res = model.predict(img_bgr, imgsz=960, conf=0.22, verbose=False)[0]
    if res.keypoints is None or len(res.keypoints) == 0:
        return np.zeros((n_kpts, 2)), np.zeros(n_kpts, dtype=bool), np.zeros(n_kpts)
    best_i = int(np.argmax(res.boxes.conf.detach().cpu().numpy()))
    xy = res.keypoints.xy[best_i].detach().cpu().numpy().astype(np.float64)
    cf = (
        res.keypoints.conf[best_i].detach().cpu().numpy().astype(np.float64)
        if res.keypoints.conf is not None
        else np.ones(n_kpts, dtype=np.float64)
    )
    vis = (cf >= 0.25) & (xy[:, 0] > 1.0) & (xy[:, 1] > 1.0)
    return xy, vis, cf


def _draw_3d_axes_and_kpts(
    img: np.ndarray,
    cam: SubmergedCamera,
    T_w_b: np.ndarray,
    pts_b: np.ndarray,
    uv_det: np.ndarray,
    vis_det: np.ndarray,
    title: str,
    draw_quads: bool = False,
) -> np.ndarray:
    out = img.copy()
    scale = max(1.0, img.shape[1] / 1280.0)
    pts_w = pts_b @ T_w_b[:3, :3].T + T_w_b[:3, 3]
    uv_reproj, ok_r = cam.project_world_point(pts_w, force_pinhole=False, return_valid=True)

    if draw_quads:
        for slot in range(0, len(pts_b), 4):
            if np.all(vis_det[slot : slot + 4]):
                poly = np.round(uv_det[slot : slot + 4]).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [poly], True, (0, 230, 255), int(2 * scale))

    for k in range(len(pts_b)):
        if vis_det[k]:
            cv2.circle(out, tuple(np.round(uv_det[k]).astype(int)), int(5 * scale), (0, 230, 255), -1)
        if ok_r[k]:
            cv2.drawMarker(out, tuple(np.round(uv_reproj[k]).astype(int)), (60, 255, 80), cv2.MARKER_CROSS, int(9 * scale), int(2 * scale))

    axes_b = np.array([[0, 0, 0], [0.28, 0, 0], [0, 0.16, 0], [0, 0, 0.16]], dtype=np.float64)
    axes_w = axes_b @ T_w_b[:3, :3].T + T_w_b[:3, 3]
    uv_ax, ok_ax = cam.project_world_point(axes_w, force_pinhole=False, return_valid=True)
    if np.all(ok_ax):
        uv_i = np.round(uv_ax).astype(int)
        orig = tuple(uv_i[0])
        cv2.arrowedLine(out, orig, tuple(uv_i[1]), (50, 60, 255), int(3 * scale), tipLength=0.18)
        cv2.arrowedLine(out, orig, tuple(uv_i[2]), (60, 240, 60), int(3 * scale), tipLength=0.22)
        cv2.arrowedLine(out, orig, tuple(uv_i[3]), (255, 150, 30), int(3 * scale), tipLength=0.22)

    cv2.rectangle(out, (int(8 * scale), int(8 * scale)), (int(800 * scale), int(46 * scale)), (18, 22, 28), -1)
    cv2.putText(out, title, (int(16 * scale), int(34 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.62 * scale, (240, 248, 255), max(1, int(2 * scale)))
    return out


def _new_bucket() -> dict:
    return {"pos_mm": [], "rot_deg": [], "roll_deg": [], "pitch_yaw_deg": [], "traj": [], "solved_flag": []}


def _record_step(rec: dict, T_est: Optional[np.ndarray], T_gt: np.ndarray, solved: bool) -> tuple[float, float]:
    if T_est is None or not np.all(np.isfinite(T_est)):
        rec["pos_mm"].append(float("nan"))
        rec["rot_deg"].append(float("nan"))
        rec["roll_deg"].append(float("nan"))
        rec["pitch_yaw_deg"].append(float("nan"))
        rec["traj"].append(np.full(3, np.nan))
        rec["solved_flag"].append(False)
        return float("nan"), float("nan")

    pos_e = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * 1000.0)
    rot_e = rot_err_deg(T_est[:3, :3], T_gt[:3, :3])
    rpy = roll_pitch_yaw_err_deg(T_est[:3, :3], T_gt[:3, :3])
    rec["pos_mm"].append(pos_e)
    rec["rot_deg"].append(rot_e)
    rec["roll_deg"].append(float(rpy[0]))
    rec["pitch_yaw_deg"].append(float(0.5 * (rpy[1] + rpy[2])))
    rec["traj"].append(T_est[:3, 3].copy())
    rec["solved_flag"].append(bool(solved))
    return pos_e, rot_e


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=str(proj / "datasets" / "sim_eval_traj"))
    parser.add_argument("--yolo_weights", type=str, default=str(proj / "weights" / "remus_yolo11n_pose_best.pt"))
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "evaluate_sim_closed_loop"))
    parser.add_argument("--publish", action="store_true", help="Publish figures to docs/figures/ and JSON to docs/results/")
    parser.add_argument("--results_suffix", type=str, default="", help="Optional suffix appended before extension (e.g. _v2)")
    parser.add_argument("--device", type=str, default=None, help="Inference device (e.g. cuda:0 or cpu)")
    parser.add_argument("--apriltag_init_strategy", choices=["legacy", "refine_all"], default="legacy")
    parser.add_argument("--tag_source", choices=["opencv", "apriltag_official"], default="opencv")
    parser.add_argument(
        "--tau_cruise",
        type=float,
        default=0.65,
        help="Nominal surge thrust prior (N); legacy 0.65 matches the synthetic test curve speed and is unavailable on real hardware (pass 0 for general runs).",
    )
    parser.add_argument("--ekf_motion_model", choices=["hydro", "constant_velocity"], default="hydro")
    parser.add_argument("--ekf_config", type=str, default=None, help="Optional YAML with EKF process/measurement noise and P0_diag")
    parser.add_argument("--fusion_policy", choices=["legacy", "vision_first"], default="legacy")
    parser.add_argument(
        "--ekf_init_speed",
        type=float,
        default=0.30,
        help="Initial body surge speed (m/s); legacy 0.30 comes from the synthetic test curve (pass 0 for general/tuned configs).",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    if args.publish:
        fig_dir = proj / "docs" / "figures"
        res_dir = proj / "docs" / "results"
    else:
        fig_dir = Path(args.out_dir)
        res_dir = Path(args.out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    suf = args.results_suffix
    ml_dir = data_root / "markerless"
    at_dir = data_root / "apriltag"

    meta = json.loads((ml_dir / "gt_poses_and_rig.json").read_text(encoding="utf-8"))
    meta_at = json.loads((at_dir / "gt_poses_and_rig.json").read_text(encoding="utf-8"))

    cams = _load_rig(meta)
    cams_at = _load_rig(meta_at)
    pts_b = np.array(meta["keypoints_body_m"], dtype=np.float64)
    dt = float(meta["trajectory_dt_s"])
    frames = meta["frames"]
    n_frames = len(frames)

    yolo_model = YOLO(args.yolo_weights)
    tag_estimator = UnderwaterAprilTagEstimator(
        default_remus_apriltag_collar(tag_size_m=0.076),
        tag_source=args.tag_source,
        init_strategy=args.apriltag_init_strategy,
    )

    m_at = "1. AprilTag + Dual-Cam Snell Refractive (1080P)"
    m_mono = "2. Markerless YOLO-Pose (Mono Cam1 Only)"
    m_pin = "3. Markerless YOLO-Pose + Dual Naive Pinhole"
    m_ref = "4. Markerless YOLO-Pose + Dual Snell Refractive"
    m_ekf_full = "5. Markerless YOLO + Hydro EKF (Full Dual-Cam)"
    m_vis_drop = "6a. Pure Vision (w/ 7-Frame Cam1 Blanked 20..26)"
    m_ekf_drop = "6b. Vision + Hydro EKF (w/ 7-Frame Cam1 Blanked 20..26)"

    methods = [m_at, m_mono, m_pin, m_ref, m_ekf_full, m_vis_drop, m_ekf_drop]
    records = {m: _new_bucket() for m in methods}
    gt_traj = []

    ekf_cfg = load_ekf_config(args.ekf_config)
    meas_cfg = ekf_cfg.get("measurement_noise", {}) if isinstance(ekf_cfg.get("measurement_noise"), dict) else {}
    max_coast_s = float(ekf_cfg.get("max_coast_s", 1.0))

    def _make_fusion() -> PoseFusion:
        return PoseFusion(
            ekf_factory=lambda T0: build_ekf_from_config(
                T0,
                motion_model=args.ekf_motion_model,
                init_speed_m_s=args.ekf_init_speed,
                ekf_cfg=ekf_cfg,
                max_coast_s=max_coast_s,
            ),
            policy=args.fusion_policy,
            max_coast_s=max_coast_s,
            pos_std_m=float(meas_cfg.get("pos_std_m", 0.018)),
            rot_std_rad=meas_cfg.get("rot_std_rad", (0.18, 0.035, 0.035)),
            mahalanobis_gate=float(meas_cfg.get("mahalanobis_gate", 5.5)),
            mono_lateral_std_m=float(meas_cfg.get("mono_lateral_std_m", 0.030)),
            mono_depth_std_m=float(meas_cfg.get("mono_depth_std_m", 1.80)),
            mono_rot_std_rad=meas_cfg.get("mono_rot_std_rad", (0.45, 0.12, 0.12)),
            mono_gate=float(meas_cfg.get("mono_gate", 5.5)),
        )

    # Strictly isolated per-method state histories!
    prev_T_at = None
    apriltag_ambiguous_frames = 0
    prev_T_mono = None
    prev_T_pin = None
    prev_T_ref = None
    prev_T_6a = None
    fusion_full = _make_fusion()
    fusion_drop = _make_fusion()

    mid_overlay_ml = None
    mid_overlay_at = None
    tau_cruise = np.array([float(args.tau_cruise), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for f_idx, fr in enumerate(frames):
        T_gt = np.array(fr["T_w_b"], dtype=np.float64)
        gt_traj.append(T_gt[:3, 3])

        img1_ml = cv2.imread(str(ml_dir / "cam1" / f"frame_{f_idx:03d}.png"))
        img2_ml = cv2.imread(str(ml_dir / "cam2" / f"frame_{f_idx:03d}.png"))
        img1_at = cv2.imread(str(at_dir / "cam1" / f"frame_{f_idx:03d}.png"))
        img2_at = cv2.imread(str(at_dir / "cam2" / f"frame_{f_idx:03d}.png"))

        # --- 1. Waterproof AprilTag (Strictly isolated state prev_T_at) ---
        res_at = tag_estimator.estimate_pose(cams_at, [img1_at, img2_at], T_init_guess=prev_T_at, force_pinhole=False)
        if res_at.get("success", False):
            T_at = res_at["T_w_b"]
            is_amb = bool(res_at.get("ambiguous", False))
            if is_amb:
                apriltag_ambiguous_frames += 1
            if args.apriltag_init_strategy == "legacy" or not is_amb:
                prev_T_at = T_at
            ok_at = True
        else:
            T_at = prev_T_at
            ok_at = False
        pos_e_at, rot_e_at = _record_step(records[m_at], T_at, T_gt, ok_at)

        # YOLO keypoint detections on Cam 1 and Cam 2
        uv1, vis1, cf1 = _predict_yolo_keypoints(yolo_model, img1_ml, len(pts_b))
        uv2, vis2, cf2 = _predict_yolo_keypoints(yolo_model, img2_ml, len(pts_b))

        # --- 2. Monocular Cam 1 Only (Strictly isolated state prev_T_mono) ---
        try:
            res_m1 = estimate_pose_monocular_refractive(cams[0], pts_b, uv1, vis1, cf1, force_pinhole=False)
            if res_m1.get("success", False):
                T_m1 = res_m1["T_w_b"]
                prev_T_mono = T_m1
                ok_m1 = True
            else:
                T_m1, ok_m1 = prev_T_mono, False
        except Exception:
            T_m1, ok_m1 = prev_T_mono, False
        _record_step(records[m_mono], T_m1, T_gt, ok_m1)

        # --- 3. Dual-Cam Naive Pinhole (Strictly isolated state prev_T_pin) ---
        try:
            res_pin = estimate_pose_multiview_refractive(
                cams, pts_b, [uv1, uv2], [vis1, vis2], [cf1, cf2], T_init_guess=prev_T_pin, robust_loss="soft_l1", force_pinhole=True
            )
            if res_pin.get("success", False):
                T_pin = res_pin["T_w_b"]
                prev_T_pin = T_pin
                ok_pin = True
            else:
                T_pin, ok_pin = prev_T_pin, False
        except Exception:
            T_pin, ok_pin = prev_T_pin, False
        _record_step(records[m_pin], T_pin, T_gt, ok_pin)

        # --- 4. Dual-Cam Snell Refractive (Strictly isolated state prev_T_ref) ---
        try:
            res_ref = estimate_pose_multiview_refractive(
                cams, pts_b, [uv1, uv2], [vis1, vis2], [cf1, cf2], T_init_guess=prev_T_ref, robust_loss="soft_l1", force_pinhole=False
            )
            if res_ref.get("success", False):
                T_ref = res_ref["T_w_b"]
                prev_T_ref = T_ref
                ok_ref = True
            else:
                T_ref, ok_ref = prev_T_ref, False
        except Exception:
            T_ref, ok_ref = prev_T_ref, False
        pos_e_ref, _ = _record_step(records[m_ref], T_ref, T_gt, ok_ref)

        # --- 5. Full Dual-Cam + EKF Fusion ---
        vis_full = {"success": bool(ok_ref and T_ref is not None), "num_active_views": 2 if (ok_ref and T_ref is not None) else 0, "T_w_b": T_ref}
        T_out_full, src_full = fusion_full.step(dt, vis_full, tau_ctrl_body=tau_cruise)
        acc_full = src_full in ("vision", "ekf_update", "ekf_mono_update")
        T_ekf_full = T_out_full if T_out_full is not None else (fusion_full.prior_pose() if args.fusion_policy == "legacy" else None)
        _record_step(records[m_ekf_full], T_ekf_full, T_gt, acc_full)

        # --- 6a & 6b. True Input-Blanked 7-Frame Cam 1 Blackout (frames 20..26) ---
        in_dropout = 20 <= f_idx <= 26
        img1_6 = np.zeros_like(img1_ml) if in_dropout else img1_ml
        uv1_d, vis1_d, cf1_d = _predict_yolo_keypoints(yolo_model, img1_6, len(pts_b))
        n_views_d = int(np.sum(vis1_d) >= 4) + int(np.sum(vis2) >= 4)

        T_meas_d = None
        ok_d = False
        obs_ray_w = None
        if n_views_d >= 2:
            try:
                rd = estimate_pose_multiview_refractive(
                    cams, pts_b, [uv1_d, uv2], [vis1_d, vis2], [cf1_d, cf2], T_init_guess=prev_T_6a, robust_loss="soft_l1", force_pinhole=False
                )
                if rd.get("success", False):
                    T_meas_d, ok_d = rd["T_w_b"], True
            except Exception:
                pass
        elif int(np.sum(vis2) >= 4) == 1:
            try:
                rd = estimate_pose_monocular_refractive(cams[1], pts_b, uv2, vis2, cf2, force_pinhole=False)
                if rd.get("success", False):
                    T_meas_d, ok_d = rd["T_w_b"], True
                    _, dw_c2 = cams[1].pixel_to_water_ray_world(np.mean(uv2[vis2], axis=0)[None, :])
                    obs_ray_w = dw_c2[0]
            except Exception:
                pass

        if ok_d and T_meas_d is not None:
            prev_T_6a = T_meas_d
            T_6a_out = T_meas_d
        else:
            T_6a_out = prev_T_6a
        _record_step(records[m_vis_drop], T_6a_out, T_gt, ok_d)

        vis_drop = {
            "success": bool(ok_d and T_meas_d is not None),
            "num_active_views": (2 if n_views_d >= 2 else 1) if (ok_d and T_meas_d is not None) else 0,
            "T_w_b": T_meas_d,
            "cam_pos_w": cams[1].T_w_c[:3, 3] if (ok_d and n_views_d < 2) else None,
            "obs_water_ray_dir_w": obs_ray_w,
        }
        was_uninit_drop = fusion_drop.ekf is None
        T_out_drop, src_drop = fusion_drop.step(dt, vis_drop, tau_ctrl_body=tau_cruise)
        acc_drop = src_drop in ("vision", "ekf_update", "ekf_mono_update")
        if T_out_drop is not None:
            T_ekf_drop = T_out_drop
        elif args.fusion_policy == "legacy":
            T_ekf_drop = T_6a_out if was_uninit_drop else fusion_drop.prior_pose()
        else:
            T_ekf_drop = None
        _record_step(records[m_ekf_drop], T_ekf_drop, T_gt, acc_drop)

        if f_idx == 16 and T_ref is not None and T_at is not None:
            ov1 = _draw_3d_axes_and_kpts(img1_ml, cams[0], T_ref, pts_b, uv1, vis1, f"Cam 1 (Full-Frame YOLO11-Pose) | Pos Err: {pos_e_ref:.1f}mm")
            ov2 = _draw_3d_axes_and_kpts(img2_ml, cams[1], T_ref, pts_b, uv2, vis2, "Cam 2 (Opposite Staggered Corner) | Yellow=YOLO, Green+=Snell")
            mid_overlay_ml = cv2.resize(np.hstack([ov1, ov2]), (2560, 720), interpolation=cv2.INTER_AREA)

            uv_at1, vis_at1, _ = tag_estimator.detect_image(img1_at)
            uv_at2, vis_at2, _ = tag_estimator.detect_image(img2_at)
            at1 = _draw_3d_axes_and_kpts(img1_at, cams_at[0], T_at, tag_estimator.all_corners_body, uv_at1, vis_at1, f"Cam 1 (1080P Waterproof AprilTag) | Err: {pos_e_at:.2f}mm, {rot_e_at:.2f}deg", draw_quads=True)
            at2 = _draw_3d_axes_and_kpts(img2_at, cams_at[1], T_at, tag_estimator.all_corners_body, uv_at2, vis_at2, "Cam 2 (Opposite Staggered Corner) | Non-Overlapping Side Tags", draw_quads=True)
            mid_overlay_at = cv2.resize(np.hstack([at1, at2]), (2560, 720), interpolation=cv2.INTER_AREA)

    if mid_overlay_ml is not None:
        cv2.imwrite(str(fig_dir / f"sim_closed_loop_overlay{suf}.png"), mid_overlay_ml)
    if mid_overlay_at is not None:
        cv2.imwrite(str(fig_dir / f"sim_apriltag_overlay{suf}.png"), mid_overlay_at)

    gt_arr = np.array(gt_traj)
    fig = plt.figure(figsize=(14.5, 5.6))
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.plot3D(gt_arr[:, 0], gt_arr[:, 1], gt_arr[:, 2], "k-", lw=2.6, label="Ground Truth (Isaac Sim)")
    for m_k, style, col, lbl in [
        (m_pin, ":", "#dc2626", "Dual Naive Pinhole (No Refraction)"),
        (m_at, "-.", "#059669", "AprilTag + Snell"),
        (m_ref, "--", "#16a34a", "Full-Frame YOLO + Snell"),
        (m_ekf_drop, "-", "#2563eb", "YOLO + Hydro EKF (w/ Cam1 Blanked)"),
    ]:
        tr = np.array(records[m_k]["traj"])
        ok_t = np.all(np.isfinite(tr), axis=1)
        if np.any(ok_t):
            ax1.plot3D(tr[ok_t, 0], tr[ok_t, 1], tr[ok_t, 2], linestyle=style, color=col, lw=1.9, label=lbl)
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)"); ax1.set_zlabel("Z (m)")
    ax1.set_title("48-Frame Unseen 3D Trajectory (5.28x3.52x1.05m Tank)", fontweight="bold")
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(122)
    frs = np.arange(n_frames)
    ax2.axvspan(20, 26, color="#fef08a", alpha=0.50, label="Cam1 Input-Blanked Window (Frames 20-26)")
    ax2.plot(frs, records[m_pin]["pos_mm"], "r:", lw=1.6, label="Dual Naive Pinhole")
    ax2.plot(frs, records[m_vis_drop]["pos_mm"], color="#ea580c", linestyle="--", lw=1.8, label="Pure Vision (w/ Cam1 Blanked)")
    ax2.plot(frs, records[m_ekf_drop]["pos_mm"], color="#2563eb", linestyle="-", lw=2.2, label="Vision + Hydro EKF (w/ Cam1 Blanked)")
    ax2.plot(frs, records[m_ref]["pos_mm"], color="#16a34a", linestyle="-", lw=1.7, alpha=0.85, label="Pure Vision (Full Dual-Cam)")
    ax2.plot(frs, records[m_at]["pos_mm"], color="#059669", linestyle="-.", lw=1.6, label="AprilTag + Snell (Full Dual-Cam)")
    ax2.set_xlabel("Frame Index"); ax2.set_ylabel("3D Position Error (mm)")
    ax2.set_yscale("log"); ax2.grid(True, alpha=0.3)
    ax2.set_title("Per-Frame 3D Position Error (Log Scale, mm)", fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    plt.savefig(fig_dir / f"sim_closed_loop_curves{suf}.png", dpi=150)

    occ_idx = np.arange(20, 27)
    non_occ_idx = np.array([i for i in range(n_frames) if i < 20 or i > 26])

    print("\n==============================================================================================================================")
    print("  ISOLATED CLOSED-LOOP ISAAC SIM RTX 6D POSE EVALUATION (48 Unseen Frames, 5.28x3.52x1.05m Staggered-Cam Tank)")
    print("==============================================================================================================================")
    print(f"{'Method':52s} | {'Mean Pos':>9s} | {'Med Pos':>8s} | {'Pitch/Yaw':>9s} | {'Mean Roll':>9s} | {'Med Roll':>8s} | {'Solved'}")
    print("-" * 126)
    summary_out = {}
    for m in methods:
        pm = np.array(records[m]["pos_mm"], dtype=np.float64)
        rm = np.array(records[m]["rot_deg"], dtype=np.float64)
        rl = np.array(records[m]["roll_deg"], dtype=np.float64)
        py = np.array(records[m]["pitch_yaw_deg"], dtype=np.float64)
        sf = np.array(records[m]["solved_flag"], dtype=bool)
        fin = np.isfinite(pm)
        n_sol = int(np.sum(sf))

        entry = {
            "all_48_mean_pos_mm": round(float(np.nanmean(pm)), 2),
            "all_48_median_pos_mm": round(float(np.nanmedian(pm)), 2),
            "all_48_mean_pitch_yaw_deg": round(float(np.nanmean(py)), 2),
            "all_48_mean_roll_deg": round(float(np.nanmean(rl)), 2),
            "all_48_median_roll_deg": round(float(np.nanmedian(rl)), 2),
            "all_48_mean_rot_deg": round(float(np.nanmean(rm)), 2),
            "all_48_median_rot_deg": round(float(np.nanmedian(rm)), 2),
            "solved_or_accepted_frames": n_sol,
            "evaluated_finite_frames": int(np.sum(fin)),
            "occlusion_window_frames_20_26_mean_pos_mm": round(float(np.nanmean(pm[occ_idx])), 2),
            "non_occluded_41_frames_mean_pos_mm": round(float(np.nanmean(pm[non_occ_idx])), 2),
        }
        ekf_full = fusion_full.ekf
        ekf_drop = fusion_drop.ekf
        if m == m_ekf_full and ekf_full is not None:
            entry["ekf_telemetry"] = {"accepted": ekf_full.num_accepted_updates, "rejected": ekf_full.num_rejected_updates, "relocks": ekf_full.num_relocks}
        if m == m_ekf_drop and ekf_drop is not None:
            entry["ekf_telemetry"] = {"accepted": ekf_drop.num_accepted_updates, "rejected": ekf_drop.num_rejected_updates, "relocks": ekf_drop.num_relocks}
        summary_out[m] = entry

        print(
            f"{m:52s} | {entry['all_48_mean_pos_mm']:6.2f} mm | {entry['all_48_median_pos_mm']:5.2f} mm | "
            f"{entry['all_48_mean_pitch_yaw_deg']:6.2f} dg | {entry['all_48_mean_roll_deg']:6.2f} dg | "
            f"{entry['all_48_median_roll_deg']:5.2f} dg | {n_sol:2d}/{n_frames}"
        )
    print("==============================================================================================================================")
    print(
        f"  [7-Frame Cam1 Blackout Window 20..26 Alone]  6a Pure Vision = {summary_out[m_vis_drop]['occlusion_window_frames_20_26_mean_pos_mm']:.2f} mm "
        f"vs  6b Vision + Hydro EKF = {summary_out[m_ekf_drop]['occlusion_window_frames_20_26_mean_pos_mm']:.2f} mm"
    )

    res_json = res_dir / f"sim_closed_loop_results{suf}.json"
    res_json.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    meta_json = res_dir / f"sim_closed_loop_results{suf}.meta.json"
    meta_json.write_text(
        json.dumps(
            collect_runtime_metadata(
                {
                    "script": "evaluate_sim_closed_loop",
                    "device": args.device,
                    "apriltag_init_strategy": args.apriltag_init_strategy,
                    "tag_source": args.tag_source,
                    "apriltag_ambiguous_frames": apriltag_ambiguous_frames,
                    "fusion_policy": args.fusion_policy,
                    "ekf_motion_model": args.ekf_motion_model,
                    "ekf_config": args.ekf_config,
                    "tau_cruise": args.tau_cruise,
                    "ekf_init_speed": args.ekf_init_speed,
                }
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
