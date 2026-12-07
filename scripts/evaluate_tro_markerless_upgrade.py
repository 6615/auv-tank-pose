#!/usr/bin/env python3
"""
Strictly Isolated Benchmark of Hardened T-RO Markerless Pipeline vs Baselines on:
  Part A: Clean 48-Frame Unseen 3D Trajectory (Separating Cold-Start vs Self-History vs Hydro EKF)
  Part B: In-Family Synthetic Underwater Optical Degradation (`degrade_underwater_image`, severity=1.15)
          with ZERO borrowing from clean frames and ZERO state sharing between Pure Vision (B2) and EKF (B3)!
  Part C: Out-of-Distribution (OOD) Camera Degradation (`degrade_ood_camera_stream`: yellow-brown sediment
          + radial vignetting + spotlight glare + directional motion blur + JPEG Q=28 block compression,
          NEVER used in training!).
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
    TROMarkerlessEstimator,
    UnderwaterAprilTagEstimator,
    default_remus_apriltag_collar,
    degrade_underwater_image,
    estimate_pose_multiview_refractive,
    extract_torpedo_roi,
)
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.fusion import PoseFusion, build_ekf_from_config, load_ekf_config
from auv_tank_pose.tro_markerless_pose import degrade_ood_camera_stream, full_uv_to_roi_norm


def rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def rpy_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    e1 = Rotation.from_matrix(R_est).as_euler("xyz", degrees=True)
    e2 = Rotation.from_matrix(R_gt).as_euler("xyz", degrees=True)
    return np.abs((e1 - e2 + 180.0) % 360.0 - 180.0)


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


def _predict_yolo_kpts(model: YOLO, img_bgr: np.ndarray, n_kpts: int = 7):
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
    vis = (cf >= 0.22) & (xy[:, 0] > 1.0) & (xy[:, 1] > 1.0)
    return xy, vis, cf


def _new_bucket() -> dict:
    return {
        "pos_mm_solved": [],
        "rot_deg_solved": [],
        "roll_deg_solved": [],
        "py_deg_solved": [],
        "pos_mm_all": [],
        "rot_deg_all": [],
        "roll_deg_all": [],
        "py_deg_all": [],
        "traj_all": [],
        "dual_solved": 0,
        "mono_solved": 0,
        "no_solution": 0,
        "box_source_counts": {},
    }


def _rec(
    bucket: dict,
    T_curr_solved: Optional[np.ndarray],
    T_held_all: Optional[np.ndarray],
    T_gt: np.ndarray,
    n_views: int,
    box_sources: Optional[list[str]] = None,
) -> None:
    if box_sources:
        for bs in box_sources:
            bucket["box_source_counts"][bs] = bucket["box_source_counts"].get(bs, 0) + 1

    if T_curr_solved is not None and np.all(np.isfinite(T_curr_solved)):
        pe = float(np.linalg.norm(T_curr_solved[:3, 3] - T_gt[:3, 3]) * 1000.0)
        re = rot_err_deg(T_curr_solved[:3, :3], T_gt[:3, :3])
        rpy = rpy_err_deg(T_curr_solved[:3, :3], T_gt[:3, :3])
        bucket["pos_mm_solved"].append(pe)
        bucket["rot_deg_solved"].append(re)
        bucket["roll_deg_solved"].append(float(rpy[0]))
        bucket["py_deg_solved"].append(float(0.5 * (rpy[1] + rpy[2])))
        if n_views >= 2:
            bucket["dual_solved"] += 1
        else:
            bucket["mono_solved"] += 1
    else:
        bucket["no_solution"] += 1

    T_use = T_curr_solved if (T_curr_solved is not None and np.all(np.isfinite(T_curr_solved))) else T_held_all
    if T_use is not None and np.all(np.isfinite(T_use)):
        pe_a = float(np.linalg.norm(T_use[:3, 3] - T_gt[:3, 3]) * 1000.0)
        re_a = rot_err_deg(T_use[:3, :3], T_gt[:3, :3])
        rpy_a = rpy_err_deg(T_use[:3, :3], T_gt[:3, :3])
        bucket["pos_mm_all"].append(pe_a)
        bucket["rot_deg_all"].append(re_a)
        bucket["roll_deg_all"].append(float(rpy_a[0]))
        bucket["py_deg_all"].append(float(0.5 * (rpy_a[1] + rpy_a[2])))
        bucket["traj_all"].append(T_use[:3, 3].copy())
    else:
        bucket["pos_mm_all"].append(float("nan"))
        bucket["rot_deg_all"].append(float("nan"))
        bucket["roll_deg_all"].append(float("nan"))
        bucket["py_deg_all"].append(float("nan"))
        bucket["traj_all"].append(np.full(3, np.nan))


def _summarize(bucket: dict) -> dict:
    ps = np.array(bucket["pos_mm_solved"], dtype=np.float64) if bucket["pos_mm_solved"] else np.array([np.nan])
    rs = np.array(bucket["rot_deg_solved"], dtype=np.float64) if bucket["rot_deg_solved"] else np.array([np.nan])
    rls = np.array(bucket["roll_deg_solved"], dtype=np.float64) if bucket["roll_deg_solved"] else np.array([np.nan])
    pys = np.array(bucket["py_deg_solved"], dtype=np.float64) if bucket["py_deg_solved"] else np.array([np.nan])

    pa = np.array(bucket["pos_mm_all"], dtype=np.float64)
    ra = np.array(bucket["rot_deg_all"], dtype=np.float64)
    rla = np.array(bucket["roll_deg_all"], dtype=np.float64)
    pya = np.array(bucket["py_deg_all"], dtype=np.float64)

    return {
        "dual_solved_frames": bucket["dual_solved"],
        "mono_solved_frames": bucket["mono_solved"],
        "no_solution_frames": bucket["no_solution"],
        "solved_only": {
            "count": len(bucket["pos_mm_solved"]),
            "mean_pos_mm": round(float(np.nanmean(ps)), 2),
            "median_pos_mm": round(float(np.nanmedian(ps)), 2),
            "mean_pitch_yaw_deg": round(float(np.nanmean(pys)), 2),
            "mean_roll_deg": round(float(np.nanmean(rls)), 2),
            "median_roll_deg": round(float(np.nanmedian(rls)), 2),
            "mean_rot_deg": round(float(np.nanmean(rs)), 2),
            "median_rot_deg": round(float(np.nanmedian(rs)), 2),
        },
        "all_frames_with_hold_or_ekf": {
            "evaluated_finite_count": int(np.sum(np.isfinite(pa))),
            "mean_pos_mm": round(float(np.nanmean(pa)), 2),
            "median_pos_mm": round(float(np.nanmedian(pa)), 2),
            "mean_pitch_yaw_deg": round(float(np.nanmean(pya)), 2),
            "mean_roll_deg": round(float(np.nanmean(rla)), 2),
            "median_roll_deg": round(float(np.nanmedian(rla)), 2),
            "mean_rot_deg": round(float(np.nanmean(ra)), 2),
            "median_rot_deg": round(float(np.nanmedian(ra)), 2),
        },
        "box_source_counts": bucket["box_source_counts"],
    }


def _render_roi_cad_panel(
    img_bgr: np.ndarray,
    cam: SubmergedCamera,
    tro_est: TROMarkerlessEstimator,
    res_dict: dict,
    T_pose: Optional[np.ndarray],
    title_prefix: str,
    T_gt: np.ndarray,
) -> np.ndarray:
    """Render an INDEPENDENT ROI panel using ONLY this branch's own image, bbox, keypoints, and 3D pose!"""
    if T_pose is None or not np.all(np.isfinite(T_pose)):
        panel = cv2.resize(img_bgr, (520, 260))
        cv2.putText(panel, f"{title_prefix} | NO SOLUTION", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 60, 255), 2)
        return panel

    bb = res_dict["bboxes"][0]
    if bb is None:
        kw = tro_est.kpts_body @ T_pose[:3, :3].T + T_pose[:3, 3]
        uvp = cam.project_world_point(kw)
        bb = np.array([uvp[:, 0].min() - 18, uvp[:, 1].min() - 18, uvp[:, 0].max() + 18, uvp[:, 1].max() + 18])

    crop, meta_c = extract_torpedo_roi(img_bgr, bb, out_w=520, out_h=260, pad_scale=1.42)
    vw = tro_est.cad_refiner.verts_b @ T_pose[:3, :3].T + T_pose[:3, 3]
    uv_cad, ok_c = cam.project_world_point(vw, force_pinhole=False, return_valid=True)
    if np.all(ok_c):
        uv_cad_roi = np.round(full_uv_to_roi_norm(uv_cad, meta_c) * np.array([[520.0, 260.0]])).astype(np.int32)
        sil_mask = np.zeros((260, 520), dtype=np.uint8)
        for f_tri in tro_est.cad_refiner.faces:
            cv2.fillConvexPoly(sil_mask, uv_cad_roi[f_tri], 255)
        cnts, _ = cv2.findContours(sil_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, cnts, -1, (80, 255, 100), 2)

    uv_k = res_dict["uvs"][0]
    vis_k = res_dict["viss"][0]
    uv_k_roi = np.round(full_uv_to_roi_norm(uv_k, meta_c) * np.array([[520.0, 260.0]])).astype(int)
    for k_i, pt in enumerate(uv_k_roi):
        if vis_k[k_i]:
            cv2.circle(crop, tuple(pt), 4, (0, 230, 255), -1)

    pos_mm = float(np.linalg.norm(T_pose[:3, 3] - T_gt[:3, 3]) * 1000.0)
    roll_dg = float(rpy_err_deg(T_pose[:3, :3], T_gt[:3, :3])[0])
    bsrc = res_dict["box_sources"][0]
    cv2.rectangle(crop, (4, 4), (516, 32), (18, 22, 28), -1)
    cv2.putText(
        crop,
        f"{title_prefix} [{bsrc}] | Pos:{pos_mm:.1f}mm Roll:{roll_dg:.1f}deg",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    return crop


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=str(proj / "datasets" / "sim_eval_traj"))
    parser.add_argument("--yolo_weights", type=str, default=str(proj / "weights" / "remus_yolo11n_pose_best.pt"))
    parser.add_argument("--roi_weights", type=str, default=str(proj / "weights" / "remus_tro_roi_dsnt_best.pt"))
    parser.add_argument("--cad_path", type=str, default=str(proj / "datasets" / "models" / "REMUS_metric_outer.obj"))
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "evaluate_tro_markerless_upgrade"))
    parser.add_argument("--publish", action="store_true", help="Publish figures to docs/figures/ and JSON to docs/results/")
    parser.add_argument("--results_suffix", type=str, default="", help="Optional suffix appended before extension (e.g. _v2)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Inference device (cuda:0 or cpu)")
    parser.add_argument("--cad_decimation", choices=["auto", "open3d", "stride"], default="auto")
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

    yolo_model = YOLO(args.yolo_weights)
    tag_est = UnderwaterAprilTagEstimator(
        default_remus_apriltag_collar(tag_size_m=0.076),
        tag_source=args.tag_source,
        init_strategy=args.apriltag_init_strategy,
    )
    tro_est = TROMarkerlessEstimator(
        args.yolo_weights,
        args.roi_weights,
        args.cad_path,
        pts_b,
        device=args.device,
        cad_decimation=args.cad_decimation,
    )

    k_a1 = "A1. AprilTag + Snell (1080P Marker Reference)"
    k_a2 = "A2. Full-Image YOLO + Naive Pinhole (No Refraction)"
    k_a3 = "A3. V1: Full-Image YOLO + Snell (Baseline)"
    k_a4 = "A4. V2: T-RO ROI-DSNT + Snell (Cold-Start, No CAD)"
    k_a5c = "A5a. V2+: T-RO ROI-DSNT + ZBuf-CAD (Per-Frame Cold-Start)"
    k_a5s = "A5b. V2+: T-RO ROI-DSNT + ZBuf-CAD (Self-History Pure Vision)"
    k_a6 = "A6. V2+ Full: T-RO + ZBuf-CAD + Hydro EKF"
    k_b1 = "B1. In-Family Degraded: V1 Full-Image YOLO + Snell"
    k_b2c = "B2a. In-Family Degraded: T-RO + CAD (Per-Frame Cold-Start)"
    k_b2s = "B2b. In-Family Degraded: T-RO + CAD (Self-History Pure Vision)"
    k_b3 = "B3. In-Family Degraded: T-RO + CAD + Hydro EKF"
    k_c1 = "C1. Unseen OOD Stream: V1 Full-Image YOLO + Snell"
    k_c2 = "C2. Unseen OOD Stream: T-RO + CAD + Hydro EKF"

    names = [k_a1, k_a2, k_a3, k_a4, k_a5c, k_a5s, k_a6, k_b1, k_b2c, k_b2s, k_b3, k_c1, k_c2]
    recs = {k: _new_bucket() for k in names}
    gt_traj = []

    ekf_cfg = load_ekf_config(args.ekf_config)
    meas_cfg = ekf_cfg.get("measurement_noise", {}) if isinstance(ekf_cfg.get("measurement_noise"), dict) else {}
    max_coast_s = float(ekf_cfg.get("max_coast_s", 1.0))

    def _make_fusion(default_pos_std: float, default_rot_std: tuple[float, float, float], default_gate: float) -> PoseFusion:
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
            pos_std_m=float(meas_cfg.get("pos_std_m", default_pos_std)),
            rot_std_rad=meas_cfg.get("rot_std_rad", default_rot_std),
            mahalanobis_gate=float(meas_cfg.get("mahalanobis_gate", default_gate)),
            mono_lateral_std_m=float(meas_cfg.get("mono_lateral_std_m", 0.030)),
            mono_depth_std_m=float(meas_cfg.get("mono_depth_std_m", 1.80)),
            mono_rot_std_rad=meas_cfg.get("mono_rot_std_rad", (0.45, 0.12, 0.12)),
            mono_gate=float(meas_cfg.get("mono_gate", 5.5)),
        )

    def _to_vision_payload(res: dict) -> dict:
        ok_v = bool(res.get("success", False))
        na_v = int(res.get("num_active_views", 0)) if ok_v else 0
        payload = {"success": ok_v, "num_active_views": na_v, "T_w_b": res.get("T_w_b") if ok_v else None}
        if ok_v and na_v == 1:
            cs = int(res["active_cam_idx"])
            _, dw_s = cams[cs].pixel_to_water_ray_world(np.mean(res["uvs"][cs][res["viss"][cs]], axis=0)[None, :])
            payload["cam_pos_w"] = cams[cs].T_w_c[:3, 3]
            payload["obs_water_ray_dir_w"] = dw_s[0]
        return payload

    # 100% Independent per-branch state variables (ZERO cross-branch sharing!)
    prev_a1 = None
    apriltag_ambiguous_frames = 0
    prev_a3 = None
    prev_a5s = None
    fusion_a6 = _make_fusion(0.011, (0.045, 0.022, 0.022), 6.5)

    prev_b1 = None
    prev_b2s = None
    fusion_b3 = _make_fusion(0.015, (0.060, 0.030, 0.030), 6.5)

    prev_c1 = None
    fusion_c2 = _make_fusion(0.016, (0.065, 0.032, 0.032), 6.5)

    tau_cruise = np.array([float(args.tau_cruise), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    in_fam_rng = np.random.default_rng(20261207)
    ood_rng = np.random.default_rng(990812)

    for f_idx, fr in enumerate(frames):
        T_gt = np.array(fr["T_w_b"], dtype=np.float64)
        gt_traj.append(T_gt[:3, 3])

        im1 = cv2.imread(str(ml_dir / "cam1" / f"frame_{f_idx:03d}.png"))
        im2 = cv2.imread(str(ml_dir / "cam2" / f"frame_{f_idx:03d}.png"))
        im1_at = cv2.imread(str(at_dir / "cam1" / f"frame_{f_idx:03d}.png"))
        im2_at = cv2.imread(str(at_dir / "cam2" / f"frame_{f_idx:03d}.png"))

        # --- A1: AprilTag ---
        r_at = tag_est.estimate_pose(cams_at, [im1_at, im2_at], T_init_guess=prev_a1)
        if r_at.get("success", False):
            T_a1 = r_at["T_w_b"]
            is_amb = bool(r_at.get("ambiguous", False))
            if is_amb:
                apriltag_ambiguous_frames += 1
            if args.apriltag_init_strategy == "legacy" or not is_amb:
                prev_a1 = T_a1
            _rec(recs[k_a1], T_a1, T_a1, T_gt, 2)
        else:
            _rec(recs[k_a1], None, prev_a1, T_gt, 0)

        # --- A2 & A3: Full-frame YOLO11-Pose ---
        uv1, v1, cf1 = _predict_yolo_kpts(yolo_model, im1)
        uv2, v2, cf2 = _predict_yolo_kpts(yolo_model, im2)
        nv_yolo_clean = int(np.sum(v1) >= 4) + int(np.sum(v2) >= 4)

        T_a2 = None
        if nv_yolo_clean >= 2:
            try:
                rp = estimate_pose_multiview_refractive(cams, pts_b, [uv1, uv2], [v1, v2], [cf1, cf2], robust_loss="soft_l1", force_pinhole=True)
                if rp.get("success"):
                    T_a2 = rp["T_w_b"]
            except Exception:
                pass
        _rec(recs[k_a2], T_a2, T_a2, T_gt, nv_yolo_clean)

        T_a3 = None
        if nv_yolo_clean >= 2:
            try:
                rv1 = estimate_pose_multiview_refractive(cams, pts_b, [uv1, uv2], [v1, v2], [cf1, cf2], T_init_guess=prev_a3, robust_loss="soft_l1", force_pinhole=False)
                if rv1.get("success"):
                    T_a3 = rv1["T_w_b"]; prev_a3 = T_a3
            except Exception:
                pass
        _rec(recs[k_a3], T_a3, prev_a3, T_gt, nv_yolo_clean)

        # --- A4: T-RO ROI-DSNT Only (Per-Frame Cold-Start, No Prior, No CAD) ---
        r_a4 = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=None, use_cad_contour_refinement=False, allow_prior_box=False, allow_monocular_fallback=False)
        T_a4 = r_a4["T_w_b"] if r_a4.get("success") else None
        _rec(recs[k_a4], T_a4, T_a4, T_gt, r_a4.get("num_active_views", 0), r_a4.get("box_sources"))

        # --- A5a: T-RO ROI-DSNT + ZBuf-CAD (Per-Frame Cold-Start, No Prior!) ---
        r_a5c = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=None, use_cad_contour_refinement=True, allow_prior_box=False, allow_monocular_fallback=False)
        T_a5c = r_a5c["T_w_b"] if r_a5c.get("success") else None
        _rec(recs[k_a5c], T_a5c, T_a5c, T_gt, r_a5c.get("num_active_views", 0), r_a5c.get("box_sources"))

        # --- A5b: T-RO ROI-DSNT + ZBuf-CAD (Sequential Self-History Pure Vision) ---
        r_a5s = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=prev_a5s, use_cad_contour_refinement=True, allow_prior_box=True)
        T_a5s = r_a5s["T_w_b"] if r_a5s.get("success") else None
        if T_a5s is not None and r_a5s.get("num_active_views", 0) >= 2:
            prev_a5s = T_a5s
        _rec(recs[k_a5s], T_a5s, prev_a5s, T_gt, r_a5s.get("num_active_views", 0), r_a5s.get("box_sources"))

        # --- A6: T-RO + ZBuf-CAD + EKF Fusion (Strictly its own EKF history!) ---
        prior_a6 = fusion_a6.prior_pose()
        r_a6 = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=prior_a6, use_cad_contour_refinement=True, allow_prior_box=True)
        vis_a6 = _to_vision_payload(r_a6)
        T_a6_sol, _ = fusion_a6.step(dt, vis_a6, tau_ctrl_body=tau_cruise)
        T_a6_held = fusion_a6.prior_pose() if args.fusion_policy == "legacy" else T_a6_sol
        _rec(recs[k_a6], T_a6_sol, T_a6_held, T_gt, vis_a6["num_active_views"], r_a6.get("box_sources"))

        # =================================================================================
        # Part B: In-Family Synthetic Underwater Optical Degradation (ZERO clean borrowing!)
        # =================================================================================
        im1_m = degrade_underwater_image(im1, in_fam_rng, severity=1.15)
        im2_m = degrade_underwater_image(im2, in_fam_rng, severity=1.15)

        # B1: Full-Image YOLO (Strictly isolated: NO clean T_v1 fallback!)
        u1m, vm1, c1m = _predict_yolo_kpts(yolo_model, im1_m)
        u2m, vm2, c2m = _predict_yolo_kpts(yolo_model, im2_m)
        nv_b1 = int(np.sum(vm1) >= 4) + int(np.sum(vm2) >= 4)
        T_b1_sol = None
        if nv_b1 >= 2:
            try:
                rb1 = estimate_pose_multiview_refractive(cams, pts_b, [u1m, u2m], [vm1, vm2], [c1m, c2m], T_init_guess=prev_b1, robust_loss="soft_l1", force_pinhole=False)
                if rb1.get("success"):
                    T_b1_sol = rb1["T_w_b"]; prev_b1 = T_b1_sol
            except Exception:
                pass
        _rec(recs[k_b1], T_b1_sol, prev_b1, T_gt, nv_b1)

        # B2a: Per-Frame Cold-Start on Degraded Frames (No Prior Box, No History!)
        r_b2c = tro_est.estimate_pose(cams, [im1_m, im2_m], T_init_guess=None, use_cad_contour_refinement=True, allow_prior_box=False, allow_monocular_fallback=False)
        T_b2c = r_b2c["T_w_b"] if r_b2c.get("success") else None
        _rec(recs[k_b2c], T_b2c, T_b2c, T_gt, r_b2c.get("num_active_views", 0), r_b2c.get("box_sources"))

        # B2b: Sequential Pure Vision using ONLY B2b's OWN pure-vision history (ZERO EKF sharing, ZERO clean sharing!)
        r_b2s = tro_est.estimate_pose(cams, [im1_m, im2_m], T_init_guess=prev_b2s, use_cad_contour_refinement=True, allow_prior_box=True)
        na_b2s = r_b2s.get("num_active_views", 0) if r_b2s.get("success") else 0
        T_b2s = r_b2s["T_w_b"] if na_b2s > 0 else None
        if T_b2s is not None and na_b2s >= 2:
            prev_b2s = T_b2s
        _rec(recs[k_b2s], T_b2s, prev_b2s, T_gt, na_b2s, r_b2s.get("box_sources"))

        # B3: T-RO + CAD + EKF Fusion using ONLY B3's OWN degraded EKF history (ZERO clean sharing!)
        prior_b3 = fusion_b3.prior_pose()
        r_b3 = tro_est.estimate_pose(cams, [im1_m, im2_m], T_init_guess=prior_b3, use_cad_contour_refinement=True, allow_prior_box=True)
        vis_b3 = _to_vision_payload(r_b3)
        T_b3_sol, _ = fusion_b3.step(dt, vis_b3, tau_ctrl_body=tau_cruise)
        T_b3_held = fusion_b3.prior_pose() if args.fusion_policy == "legacy" else T_b3_sol
        _rec(recs[k_b3], T_b3_sol, T_b3_held, T_gt, vis_b3["num_active_views"], r_b3.get("box_sources"))

        # =================================================================================
        # Part C: Out-of-Distribution (OOD) Degradation (Sediment + Glare + Blur + JPEG Q28)
        # =================================================================================
        im1_o = degrade_ood_camera_stream(im1, ood_rng)
        im2_o = degrade_ood_camera_stream(im2, ood_rng)

        u1o, vo1, c1o = _predict_yolo_kpts(yolo_model, im1_o)
        u2o, vo2, c2o = _predict_yolo_kpts(yolo_model, im2_o)
        nv_c1 = int(np.sum(vo1) >= 4) + int(np.sum(vo2) >= 4)
        T_c1_sol = None
        if nv_c1 >= 2:
            try:
                rc1 = estimate_pose_multiview_refractive(cams, pts_b, [u1o, u2o], [vo1, vo2], [c1o, c2o], T_init_guess=prev_c1, robust_loss="soft_l1", force_pinhole=False)
                if rc1.get("success"):
                    T_c1_sol = rc1["T_w_b"]; prev_c1 = T_c1_sol
            except Exception:
                pass
        _rec(recs[k_c1], T_c1_sol, prev_c1, T_gt, nv_c1)

        prior_c2 = fusion_c2.prior_pose()
        r_c2 = tro_est.estimate_pose(cams, [im1_o, im2_o], T_init_guess=prior_c2, use_cad_contour_refinement=True, allow_prior_box=True)
        vis_c2 = _to_vision_payload(r_c2)
        T_c2_sol, _ = fusion_c2.step(dt, vis_c2, tau_ctrl_body=tau_cruise)
        T_c2_held = fusion_c2.prior_pose() if args.fusion_policy == "legacy" else T_c2_sol
        _rec(recs[k_c2], T_c2_sol, T_c2_held, T_gt, vis_c2["num_active_views"], r_c2.get("box_sources"))

        # Save 100% honest, independent visual panels on Frame 18 (each panel uses ONLY its own predictions!)
        if f_idx == 18:
            p_clean = _render_roi_cad_panel(im1, cams[0], tro_est, r_a5s, T_a5s, "Clean Pure-Vis", T_gt)
            p_degr = _render_roi_cad_panel(im1_m, cams[0], tro_est, r_b2s, T_b2s, "Degraded Pure-Vis", T_gt)
            p_ood = _render_roi_cad_panel(im1_o, cams[0], tro_est, r_c2, T_c2_held if T_c2_held is not None else T_c2_sol, "Unseen OOD+EKF", T_gt)
            cv2.imwrite(str(fig_dir / f"tro_roi_cad_showcase{suf}.png"), np.hstack([p_clean, p_degr, p_ood]))

    gt_arr = np.array(gt_traj)
    fig = plt.figure(figsize=(15.2, 5.2))
    ax1 = fig.add_subplot(131, projection="3d")
    ax1.plot3D(gt_arr[:, 0], gt_arr[:, 1], gt_arr[:, 2], "k-", lw=2.8, label="Ground Truth")
    for mk, st, col, lb in [
        (k_a2, ":", "#dc2626", "Naive Pinhole (No Snell)"),
        (k_a3, "--", "#f59e0b", "V1 Full-Frame YOLO + Snell"),
        (k_a5s, "-", "#2563eb", "T-RO Markerless Pure Vision"),
    ]:
        tr = np.array(recs[mk]["traj_all"])
        ok = np.all(np.isfinite(tr), axis=1)
        if np.any(ok):
            ax1.plot3D(tr[ok, 0], tr[ok, 1], tr[ok, 2], linestyle=st, color=col, lw=2.0, label=lb)
    ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)"); ax1.set_zlabel("Z (m)")
    ax1.set_title("1. 3D Trajectory in 5.28x3.52x1.05m Tank", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.6)

    frs = np.arange(len(frames))
    ax2 = fig.add_subplot(132)
    ax2.plot(frs, recs[k_a2]["pos_mm_all"], "r:", lw=1.5, label="Naive Pinhole")
    ax2.plot(frs, recs[k_a3]["pos_mm_all"], color="#f59e0b", ls="--", lw=1.7, label="V1 Full-Frame YOLO+Snell")
    ax2.plot(frs, recs[k_a5s]["pos_mm_all"], color="#2563eb", ls="-", lw=2.1, label="T-RO Markerless (Pure Vision)")
    ax2.plot(frs, recs[k_a6]["pos_mm_all"], color="#1d4ed8", ls="-.", lw=1.8, label="T-RO Markerless + Hydro EKF")
    ax2.plot(frs, recs[k_a1]["pos_mm_all"], color="#16a34a", ls=":", lw=1.7, label="AprilTag Reference")
    ax2.set_yscale("log"); ax2.set_xlabel("Frame Index"); ax2.set_ylabel("3D Position Error (mm)")
    ax2.set_title("2. Per-Frame Position Error (mm)", fontsize=10, fontweight="bold")
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=7.4)

    ax3 = fig.add_subplot(133)
    ax3.plot(frs, recs[k_a3]["roll_deg_all"], color="#f59e0b", ls="--", lw=1.7, label="V1 YOLO Roll Error")
    ax3.plot(frs, recs[k_a5s]["roll_deg_all"], color="#2563eb", ls="-", lw=2.1, label="T-RO Pure Vision Roll Error")
    ax3.plot(frs, recs[k_a5s]["py_deg_all"], color="#0ea5e9", ls="-", lw=1.6, label="T-RO Pure Vision Pitch/Yaw")
    ax3.set_xlabel("Frame Index"); ax3.set_ylabel("Angle Error (deg)")
    ax3.set_title("3. Markerless Attitude Error (deg)", fontsize=10, fontweight="bold")
    ax3.grid(True, alpha=0.3); ax3.legend(fontsize=7.8)

    plt.tight_layout()
    plt.savefig(fig_dir / f"tro_markerless_upgrade_curves{suf}.png", dpi=150)

    summary = {k: _summarize(recs[k]) for k in names}
    res_json = res_dir / f"tro_markerless_upgrade_results{suf}.json"
    res_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    meta_json = res_dir / f"tro_markerless_upgrade_results{suf}.meta.json"
    meta_json.write_text(
        json.dumps(
            collect_runtime_metadata(
                {
                    "script": "evaluate_tro_markerless_upgrade",
                    "device": str(tro_est.device),
                    "cad_decimation_requested": args.cad_decimation,
                    "cad_decimation_used": tro_est.cad_refiner.decimation_used,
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

    print("\n=========================================================================================================================================")
    print("  ISOLATED T-RO MARKERLESS BENCHMARK (Clean 1080P + In-Family Corruption + Unseen OOD Stream)")
    print("=========================================================================================================================================")
    print(f"{'Pipeline':61s} | {'Solved Pos':>10s} | {'All48 Pos':>9s} | {'Pitch/Yaw':>9s} | {'Mean Roll':>9s} | {'Med Roll':>8s} | {'2Cam/1Cam/Fail'}")
    print("-" * 137)
    for k in names:
        s = summary[k]
        so = s["solved_only"]
        al = s["all_frames_with_hold_or_ekf"]
        counts = f"{s['dual_solved_frames']:2d}/{s['mono_solved_frames']:2d}/{s['no_solution_frames']:2d}"
        print(
            f"{k:61s} | {so['mean_pos_mm']:7.2f} mm | {al['mean_pos_mm']:6.2f} mm | "
            f"{al['mean_pitch_yaw_deg']:6.2f} dg | {al['mean_roll_deg']:6.2f} dg | "
            f"{al['median_roll_deg']:5.2f} dg | {counts}"
        )
    print("=========================================================================================================================================")


if __name__ == "__main__":
    main()
