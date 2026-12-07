#!/usr/bin/env python3
"""
WP6.1 Calibration Error & Inter-Camera Time-Offset Sensitivity Study.

Uses Common Random Numbers (CRN) across perturbations to quantify how each calibration error
(fx/fy, cx/cy, unmodeled k1, port_distance, glass_thickness, port_tilt, n_water, n_glass,
extrinsic rotation/translation, inter-camera time offset) degrades 6D pose accuracy for both
markerless (7 keypoints, sigma=1.65 px with 0-2 self-occluded drops) and AprilTag (4 side tags,
sigma=0.5 px) pipelines across the README 48-frame trajectory + 20 random multi-family trajectories.

Outputs:
  - `sensitivity_study.json` (+ `.meta.json`)
  - `tolerance_table.md` (max allowable error for <= +2.0 mm pos and <= +0.2 deg rot median increase)
  - `sensitivity_tornado.png` (if matplotlib is installed)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    SubmergedCamera,
    default_remus_apriltag_collar,
    estimate_pose_multiview_refractive,
)
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.config import cameras_from_config, load_config
from auv_tank_pose.trajectories import (
    pose_at_time_offset,
    random_smooth_trajectory,
    readme_test_trajectory,
)


def rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def roll_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    e1 = Rotation.from_matrix(R_est).as_euler("xyz", degrees=True)
    e2 = Rotation.from_matrix(R_gt).as_euler("xyz", degrees=True)
    return float(abs((e1[0] - e2[0] + 180.0) % 360.0 - 180.0))


def _perturb_cameras(
    cams_nom: Sequence[SubmergedCamera],
    param: str,
    val: float,
    scope: str,
) -> List[SubmergedCamera]:
    """Create perturbed 'true' cameras while nominal cameras remain unchanged for solving."""
    c1, c2 = replace(cams_nom[0]), replace(cams_nom[1])
    targets = [0] if scope == "cam1_only" else ([1] if scope == "cam2_only" else [0, 1])
    cams = [c1, c2]

    if param == "baseline":
        return cams

    if param in ("fx_fy_pct", "cx_cy_px", "unmodeled_k1", "port_distance_mm", "glass_thickness_mm", "port_tilt_x_deg", "port_tilt_y_deg", "n_water", "n_glass"):
        for idx in targets:
            c = cams[idx]
            K = c.K.copy()
            dist = None if c.dist_coeffs is None else c.dist_coeffs.copy()
            d_port = c.port_distance_m
            t_g = c.port_glass_thickness_m
            n_c = c.port_normal_cam.copy()
            nw = c.n_water
            ng = c.n_glass
            if param == "fx_fy_pct":
                scale = 1.0 + val / 100.0
                K[0, 0] *= scale
                K[1, 1] *= scale
            elif param == "cx_cy_px":
                K[0, 2] += val
                K[1, 2] += val
            elif param == "unmodeled_k1":
                dist = np.array([val, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            elif param == "port_distance_mm":
                d_port = max(0.001, d_port + val * 1e-3)
            elif param == "glass_thickness_mm":
                t_g = max(0.0005, t_g + val * 1e-3)
            elif param == "port_tilt_x_deg":
                n_c = Rotation.from_euler("x", val, degrees=True).as_matrix() @ np.array([0.0, 0.0, 1.0])
            elif param == "port_tilt_y_deg":
                n_c = Rotation.from_euler("y", val, degrees=True).as_matrix() @ np.array([0.0, 0.0, 1.0])
            elif param == "n_water":
                nw = val
            elif param == "n_glass":
                ng = ng + val
            cams[idx] = SubmergedCamera(
                K=K,
                T_w_c=c.T_w_c.copy(),
                port_type=c.port_type,
                port_distance_m=d_port,
                port_glass_thickness_m=t_g,
                port_normal_cam=n_c,
                n_air=c.n_air,
                n_glass=ng,
                n_water=nw,
                dist_coeffs=dist,
            )
        return cams

    if param.startswith("extrinsic_rot_") or param.startswith("extrinsic_trans_"):
        # Perturb cam_2 relative to cam_1: T_w_c2_true = T_w_c2_nom @ delta
        T2 = c2.T_w_c.copy()
        axis_map = {"x": 0, "y": 1, "z": 2}
        ax = param.split("_")[2]
        if param.startswith("extrinsic_rot_"):
            vec = np.zeros(3)
            vec[axis_map[ax]] = np.radians(val)
            T2[:3, :3] = T2[:3, :3] @ Rotation.from_rotvec(vec).as_matrix()
        else:
            vec = np.zeros(3)
            vec[axis_map[ax]] = val * 1e-3
            T2[:3, 3] = T2[:3, 3] + T2[:3, :3] @ vec
        cams[1] = replace(c2, T_w_c=T2)
        return cams

    if param == "time_offset_ms":
        return cams
    raise ValueError(f"Unknown perturbation param: {param}")


def _eval_perturbation_worker(task: Tuple[Any, ...]) -> Dict[str, Any]:
    (
        label,
        param,
        val,
        scope,
        cams_nom,
        kpts_body,
        tags,
        all_tag_corners_b,
        samples,
        img_w,
        img_h,
        dt,
    ) = task
    cams_true = _perturb_cameras(cams_nom, param, val, scope)
    delta_s = (val * 1e-3) if param == "time_offset_ms" else 0.0
    cos_min = float(np.cos(np.radians(75.0)))

    tag_normals_b = []
    tag_centers_b = []
    for t in tags:
        xr = t.x_right_body / np.linalg.norm(t.x_right_body)
        yu = t.y_up_body / np.linalg.norm(t.y_up_body)
        n_b = np.cross(xr, yu)
        tag_normals_b.append(n_b / np.linalg.norm(n_b))
        tag_centers_b.append(t.center_body_m)

    metrics: Dict[str, Dict[str, List[float]]] = {
        "markerless": {"pos": [], "rot": [], "roll": []},
        "apriltag": {"pos": [], "rot": [], "roll": []},
    }

    for samp in samples:
        p_gt, R_gt = samp["pose_c1"]
        p_c2, R_c2 = (
            pose_at_time_offset(samp["traj"], samp["f_idx"], delta_s, dt=dt, is_readme=samp["is_readme"])
            if abs(delta_s) > 1e-12
            else (p_gt, R_gt)
        )
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3], T_gt[:3, 3] = R_gt, p_gt

        # --- 1. Markerless (7 keypoints, sigma=1.65 px + 0..2 CRN dropped points) ---
        uvs_ml, viss_ml, confs_ml = [], [], []
        for ci, (p_use, R_use) in enumerate(((p_gt, R_gt), (p_c2, R_c2))):
            pts_w = kpts_body @ R_use.T + p_use
            uv, ok = cams_true[ci].project_world_point(pts_w, return_valid=True)
            vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h) & samp["ml_keep"][ci]
            uv_n = uv + samp["ml_noise"][ci]
            uvs_ml.append(uv_n)
            viss_ml.append(vis)
            confs_ml.append(np.ones(len(kpts_body), dtype=np.float64))

        if int(np.sum(viss_ml[0])) + int(np.sum(viss_ml[1])) >= 6:
            try:
                res = estimate_pose_multiview_refractive(
                    cams_nom, kpts_body, uvs_ml, viss_ml, confs_ml, T_init_guess=T_gt, robust_loss="soft_l1"
                )
                if res.get("success"):
                    T_e = res["T_w_b"]
                    metrics["markerless"]["pos"].append(float(np.linalg.norm(T_e[:3, 3] - p_gt) * 1000.0))
                    metrics["markerless"]["rot"].append(rot_err_deg(T_e[:3, :3], R_gt))
                    metrics["markerless"]["roll"].append(roll_err_deg(T_e[:3, :3], R_gt))
            except Exception:
                pass

        # --- 2. AprilTag (4 side tags, sigma=0.5 px, facing-angle > cos 75 deg) ---
        uvs_at, viss_at, confs_at = [], [], []
        for ci, (p_use, R_use) in enumerate(((p_gt, R_gt), (p_c2, R_c2))):
            uv_all = np.zeros((16, 2), dtype=np.float64)
            vis_all = np.zeros(16, dtype=bool)
            pts_w = all_tag_corners_b @ R_use.T + p_use
            uv_p, ok_p = cams_true[ci].project_world_point(pts_w, return_valid=True)
            cam_pos = cams_true[ci].T_w_c[:3, 3]
            for ti in range(4):
                s0 = 4 * ti
                c_w = R_use @ tag_centers_b[ti] + p_use
                n_w = R_use @ tag_normals_b[ti]
                to_cam = cam_pos - c_w
                to_cam /= max(float(np.linalg.norm(to_cam)), 1e-12)
                facing = float(np.dot(n_w, to_cam)) > cos_min
                in_img = (
                    np.all(ok_p[s0 : s0 + 4])
                    and np.all(uv_p[s0 : s0 + 4, 0] >= 0)
                    and np.all(uv_p[s0 : s0 + 4, 0] < img_w)
                    and np.all(uv_p[s0 : s0 + 4, 1] >= 0)
                    and np.all(uv_p[s0 : s0 + 4, 1] < img_h)
                )
                if facing and in_img:
                    uv_all[s0 : s0 + 4] = uv_p[s0 : s0 + 4] + samp["at_noise"][ci][s0 : s0 + 4]
                    vis_all[s0 : s0 + 4] = True
            uvs_at.append(uv_all)
            viss_at.append(vis_all)
            confs_at.append(np.ones(16, dtype=np.float64))

        if int(np.sum(viss_at[0])) + int(np.sum(viss_at[1])) >= 4:
            try:
                res = estimate_pose_multiview_refractive(
                    cams_nom, all_tag_corners_b, uvs_at, viss_at, confs_at, T_init_guess=T_gt, robust_loss="soft_l1"
                )
                if res.get("success"):
                    T_e = res["T_w_b"]
                    metrics["apriltag"]["pos"].append(float(np.linalg.norm(T_e[:3, 3] - p_gt) * 1000.0))
                    metrics["apriltag"]["rot"].append(rot_err_deg(T_e[:3, :3], R_gt))
                    metrics["apriltag"]["roll"].append(roll_err_deg(T_e[:3, :3], R_gt))
            except Exception:
                pass

    summary = {"label": label, "param": param, "value": val, "scope": scope}
    for mod in ("markerless", "apriltag"):
        p_arr = np.asarray(metrics[mod]["pos"], dtype=np.float64)
        r_arr = np.asarray(metrics[mod]["rot"], dtype=np.float64)
        rl_arr = np.asarray(metrics[mod]["roll"], dtype=np.float64)
        summary[mod] = {
            "n_solved": len(p_arr),
            "pos_median_mm": round(float(np.median(p_arr)), 3) if len(p_arr) else None,
            "pos_p95_mm": round(float(np.percentile(p_arr, 95)), 3) if len(p_arr) else None,
            "rot_median_deg": round(float(np.median(r_arr)), 4) if len(r_arr) else None,
            "rot_p95_deg": round(float(np.percentile(r_arr, 95)), 4) if len(r_arr) else None,
            "roll_median_deg": round(float(np.median(rl_arr)), 4) if len(rl_arr) else None,
            "roll_p95_deg": round(float(np.percentile(rl_arr, 95)), 4) if len(rl_arr) else None,
        }
    return summary


def _interp_tolerance(mags: List[float], deltas: List[float], limit: float) -> Tuple[float | None, bool]:
    """Return (interpolated_max_mag, exceeded_grid_max) where delta(mag) <= limit."""
    prev_m, prev_d = 0.0, 0.0
    for m, d in sorted(zip(mags, deltas), key=lambda kv: kv[0]):
        if d > limit:
            if d <= prev_d + 1e-12:
                return m, False
            frac = (limit - prev_d) / (d - prev_d)
            return prev_m + frac * (m - prev_m), False
        prev_m, prev_d = m, d
    return prev_m, True


def _build_tolerance_table(rows: List[Dict[str, Any]], baseline: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    # Group by (param, scope) and take worst-case delta across +val and -val at each magnitude
    groups: Dict[Tuple[str, str], Dict[float, Dict[str, Tuple[float, float]]]] = {}
    for r in rows:
        if r["param"] == "baseline":
            continue
        param, scope = r["param"], r["scope"]
        mag = abs(r["value"] - 1.333) if param == "n_water" else abs(r["value"])
        if mag < 1e-12:
            continue
        key = (param, scope)
        groups.setdefault(key, {}).setdefault(mag, {})
        for mod in ("markerless", "apriltag"):
            dp = max(0.0, float(r[mod]["pos_median_mm"]) - float(baseline[mod]["pos_median_mm"]))
            dr = max(0.0, float(r[mod]["rot_median_deg"]) - float(baseline[mod]["rot_median_deg"]))
            cur = groups[key][mag].get(mod, (0.0, 0.0))
            groups[key][mag][mod] = (max(cur[0], dp), max(cur[1], dr))

    unit_map = {
        "fx_fy_pct": "%",
        "cx_cy_px": "px",
        "unmodeled_k1": "(|k1|)",
        "port_distance_mm": "mm",
        "glass_thickness_mm": "mm",
        "port_tilt_x_deg": "deg",
        "port_tilt_y_deg": "deg",
        "n_water": "Δn",
        "n_glass": "Δn",
        "extrinsic_rot_x_deg": "deg",
        "extrinsic_rot_y_deg": "deg",
        "extrinsic_rot_z_deg": "deg",
        "extrinsic_trans_x_mm": "mm",
        "extrinsic_trans_y_mm": "mm",
        "extrinsic_trans_z_mm": "mm",
        "time_offset_ms": "ms",
    }

    entries = []
    lines = [
        "| 参数项 | 作用范围 | 单位 | 无标记容差 (+2mm/+0.2°) | AprilTag 容差 (+2mm/+0.2°) | 建议标定上限（取更严值） |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for (param, scope), mag_map in sorted(groups.items()):
        mags = sorted(mag_map.keys())
        unit = unit_map.get(param, "")
        rec: Dict[str, Any] = {"param": param, "scope": scope, "unit": unit}
        str_vals = {}
        tightest = None
        tightest_gt = False
        for mod in ("markerless", "apriltag"):
            dp_list = [mag_map[m][mod][0] for m in mags]
            dr_list = [mag_map[m][mod][1] for m in mags]
            tp, gp = _interp_tolerance(mags, dp_list, 2.0)
            tr, gr = _interp_tolerance(mags, dr_list, 0.2)
            assert tp is not None and tr is not None
            lim = min(tp, tr)
            gt_max = gp and gr
            rec[mod] = {"max_for_2mm": round(tp, 4), "max_for_0_2deg": round(tr, 4), "combined_limit": round(lim, 4), "exceeds_tested_max": gt_max}
            str_vals[mod] = f">{lim:.3g} {unit}" if gt_max else f"≤ {lim:.3g} {unit}"
            if tightest is None or lim < tightest:
                tightest = lim
                tightest_gt = gt_max
        assert tightest is not None
        rec["recommended_limit"] = round(tightest, 4)
        rec["recommended_exceeds_tested_max"] = tightest_gt
        entries.append(rec)
        rec_str = f">{tightest:.3g} {unit}" if tightest_gt else f"**≤ {tightest:.3g} {unit}**"
        lines.append(f"| `{param}` | `{scope}` | {unit} | {str_vals['markerless']} | {str_vals['apriltag']} | {rec_str} |")
    return entries, "\n".join(lines) + "\n"


def _save_tornado_plot(rows: List[Dict[str, Any]], baseline: Dict[str, Any], out_png: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    # Representative single-step magnitudes for clear tornado comparison
    rep_specs = [
        ("fx/fy +1%", "fx_fy_pct", 1.0, "cam1_only"),
        ("cx/cy +10 px", "cx_cy_px", 10.0, "cam1_only"),
        ("k1 = -0.05", "unmodeled_k1", -0.05, "both_cams"),
        ("d_port +2 mm", "port_distance_mm", 2.0, "cam1_only"),
        ("t_glass +1 mm", "glass_thickness_mm", 1.0, "cam1_only"),
        ("port_tilt_x 1°", "port_tilt_x_deg", 1.0, "cam1_only"),
        ("port_tilt_y 1°", "port_tilt_y_deg", 1.0, "cam1_only"),
        ("n_water 1.338", "n_water", 1.338, "both_cams"),
        ("n_glass +0.02", "n_glass", 0.02, "both_cams"),
        ("ext_rot_y 0.1°", "extrinsic_rot_y_deg", 0.1, "cam2_only"),
        ("ext_trans_x 2mm", "extrinsic_trans_x_mm", 2.0, "cam2_only"),
        ("time_offset 33ms", "time_offset_ms", 33.0, "cam2_only"),
    ]
    lookup = {(r["param"], r["value"], r["scope"]): r for r in rows}
    labels, dp_ml, dp_at, dr_ml, dr_at = [], [], [], [], []
    for name, p, v, sc in rep_specs:
        r = lookup.get((p, v, sc))
        if r is None:
            continue
        labels.append(name)
        dp_ml.append(max(0.0, r["markerless"]["pos_median_mm"] - baseline["markerless"]["pos_median_mm"]))
        dp_at.append(max(0.0, r["apriltag"]["pos_median_mm"] - baseline["apriltag"]["pos_median_mm"]))
        dr_ml.append(max(0.0, r["markerless"]["rot_median_deg"] - baseline["markerless"]["rot_median_deg"]))
        dr_at.append(max(0.0, r["apriltag"]["rot_median_deg"] - baseline["apriltag"]["rot_median_deg"]))

    order = np.argsort([max(a, b) for a, b in zip(dp_ml, dp_at)])
    labels = [labels[i] for i in order]
    dp_ml = [dp_ml[i] for i in order]
    dp_at = [dp_at[i] for i in order]
    dr_ml = [dr_ml[i] for i in order]
    dr_at = [dr_at[i] for i in order]

    y = np.arange(len(labels))
    h = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    ax1.barh(y + h / 2, dp_ml, height=h, color="#2563eb", label="Markerless (7 kpts, σ=1.65 px)")
    ax1.barh(y - h / 2, dp_at, height=h, color="#16a34a", label="AprilTag (4 tags, σ=0.5 px)")
    ax1.axvline(2.0, color="#dc2626", ls="--", lw=1.2, label="+2.0 mm tolerance")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Median 3D Position Error Increase Δpos (mm)")
    ax1.set_title("Position Sensitivity (CRN, 21 Trajectories)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.barh(y + h / 2, dr_ml, height=h, color="#2563eb", label="Markerless")
    ax2.barh(y - h / 2, dr_at, height=h, color="#16a34a", label="AprilTag")
    ax2.axvline(0.2, color="#dc2626", ls="--", lw=1.2, label="+0.2° tolerance")
    ax2.set_xlabel("Median SO(3) Rotation Error Increase Δrot (deg)")
    ax2.set_title("Rotation Sensitivity (CRN, 21 Trajectories)", fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="WP6.1 Calibration & Time-Offset Sensitivity Study")
    parser.add_argument("--config", type=str, default=str(proj / "configs" / "tank_and_cameras.yaml"))
    parser.add_argument("--n_random_trajs", type=int, default=20, help="Additional random WP7.3 trajectories")
    parser.add_argument("--frames_per_random", type=int, default=16, help="Subsampled poses per random trajectory")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "sensitivity"))
    parser.add_argument("--publish", action="store_true", help="Publish JSON to docs/results/sensitivity_study.json and plot to docs/figures/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    img_w, img_h = cfg["cameras"]["resolution"]
    cams_nom = cameras_from_config(cfg)
    kpts_body = np.array(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)
    tags = default_remus_apriltag_collar(tag_size_m=0.076)
    all_tag_corners_b = np.vstack([t.corners_body_3d() for t in tags])
    dt = 1.0 / 6.0

    # Baseline demo check: 0.5 px noise on README trajectory -> mean pos error < 5 mm
    rng_demo = np.random.default_rng(42)
    readme_traj = readme_test_trajectory(48)
    demo_pos = []
    for p_gt, R_gt in readme_traj:
        T_gt = np.eye(4); T_gt[:3, :3], T_gt[:3, 3] = R_gt, p_gt
        uvs, viss, confs = [], [], []
        for c in cams_nom:
            uv, ok = c.project_world_point(kpts_body @ R_gt.T + p_gt, return_valid=True)
            vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < img_w) & (uv[:, 1] >= 0) & (uv[:, 1] < img_h)
            uvs.append(uv + rng_demo.normal(0.0, 0.5, size=uv.shape))
            viss.append(vis)
            confs.append(np.ones(len(kpts_body)))
        res = estimate_pose_multiview_refractive(cams_nom, kpts_body, uvs, viss, confs, T_init_guess=T_gt)
        if res.get("success"):
            demo_pos.append(float(np.linalg.norm(res["T_w_b"][:3, 3] - p_gt) * 1000.0))
    demo_mean_pos_mm = float(np.mean(demo_pos))
    print(f"[WP6.1 Baseline Sanity] 0.5 px noise 7-kpt mean pos error = {demo_mean_pos_mm:.3f} mm (must be < 5.0 mm)", flush=True)
    assert demo_mean_pos_mm < 5.0

    # Build CRN evaluation sample pool: README 48 frames + 20 random multi-family trajectories
    rng = np.random.default_rng(20260601)
    samples: List[Dict[str, Any]] = []

    def _add_traj(traj_poses: List[Tuple[np.ndarray, np.ndarray]], indices: Sequence[int], is_readme: bool) -> None:
        for fi in indices:
            ml_keep = []
            for _ci in range(2):
                keep = np.ones(len(kpts_body), dtype=bool)
                n_drop = int(rng.integers(0, 3))  # 0-2 dropped points simulating self-occlusion
                if n_drop > 0:
                    keep[rng.choice(len(kpts_body), size=n_drop, replace=False)] = False
                ml_keep.append(keep)
            samples.append(
                {
                    "traj": traj_poses,
                    "f_idx": int(fi),
                    "pose_c1": traj_poses[int(fi)],
                    "is_readme": is_readme,
                    "ml_keep": ml_keep,
                    "ml_noise": [rng.normal(0.0, 1.65, size=(len(kpts_body), 2)) for _ in range(2)],
                    "at_noise": [rng.normal(0.0, 0.50, size=(16, 2)) for _ in range(2)],
                }
            )

    _add_traj(readme_traj, range(len(readme_traj)), is_readme=True)
    fam_cycle = ["kinematic", "hydro", "towed"]
    for k in range(args.n_random_trajs):
        fam = fam_cycle[k % 3]
        tr = random_smooth_trajectory(100 + k, fam, n_frames=96, dt=dt)
        idxs = np.linspace(0, 95, args.frames_per_random, dtype=int).tolist()
        _add_traj(tr, idxs, is_readme=False)

    # Assemble full WP6.1 perturbation sweep
    sweep: List[Tuple[str, str, float, str]] = [("baseline", "baseline", 0.0, "both_cams")]
    for sc in ("cam1_only", "both_cams"):
        for v in (-2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0):
            sweep.append((f"fx_fy_{v:+.2f}pct_{sc}", "fx_fy_pct", v, sc))
        for v in (-20.0, -10.0, -5.0, -2.0, 2.0, 5.0, 10.0, 20.0):
            sweep.append((f"cx_cy_{v:+.0f}px_{sc}", "cx_cy_px", v, sc))
        for v in (-0.02, -0.05, -0.10, -0.20):
            sweep.append((f"k1_{v:.2f}_{sc}", "unmodeled_k1", v, sc))
        for v in (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0):
            sweep.append((f"d_port_{v:+.1f}mm_{sc}", "port_distance_mm", v, sc))
        for v in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
            sweep.append((f"t_glass_{v:+.2f}mm_{sc}", "glass_thickness_mm", v, sc))
        for p_tilt in ("port_tilt_x_deg", "port_tilt_y_deg"):
            for v in (0.25, 0.5, 1.0, 2.0):
                sweep.append((f"{p_tilt}_{v:.2f}_{sc}", p_tilt, v, sc))
        for v in (-0.02, -0.01, 0.01, 0.02):
            sweep.append((f"n_glass_{v:+.2f}_{sc}", "n_glass", v, sc))

    for v in (1.329, 1.331, 1.335, 1.338):
        sweep.append((f"n_water_{v:.3f}", "n_water", v, "both_cams"))
    for ax in ("x", "y", "z"):
        for v in (0.02, 0.05, 0.10, 0.20):
            sweep.append((f"ext_rot_{ax}_{v:.2f}deg", f"extrinsic_rot_{ax}_deg", v, "cam2_only"))
        for v in (0.5, 1.0, 2.0, 5.0):
            sweep.append((f"ext_trans_{ax}_{v:.1f}mm", f"extrinsic_trans_{ax}_mm", v, "cam2_only"))
    for v in (0.0, 5.0, 10.0, 20.0, 33.0, 67.0):
        sweep.append((f"time_offset_{v:.0f}ms", "time_offset_ms", v, "cam2_only"))

    print(f"[WP6.1] Running {len(sweep)} perturbations across {len(samples)} CRN poses (workers={args.workers})...", flush=True)
    tasks = [
        (lbl, p, v, sc, cams_nom, kpts_body, tags, all_tag_corners_b, samples, img_w, img_h, dt)
        for lbl, p, v, sc in sweep
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_eval_perturbation_worker, tasks))

    baseline = next(r for r in rows if r["param"] == "baseline")
    tol_entries, tol_md = _build_tolerance_table(rows, baseline)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_poses": len(samples),
        "n_random_trajs": args.n_random_trajs,
        "demo_0_5px_mean_pos_mm": round(demo_mean_pos_mm, 4),
        "baseline": baseline,
        "perturbations": rows,
        "tolerance_table": tol_entries,
    }
    (out_dir / "sensitivity_study.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "tolerance_table.md").write_text(tol_md, encoding="utf-8")
    plot_ok = _save_tornado_plot(rows, baseline, out_dir / "sensitivity_tornado.png")

    if args.publish:
        res_dir = proj / "docs" / "results"
        fig_dir = proj / "docs" / "figures"
        res_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "sensitivity_study.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (res_dir / "sensitivity_study.meta.json").write_text(
            json.dumps(collect_runtime_metadata({"script": "sensitivity_study"}), indent=2), encoding="utf-8"
        )
        if plot_ok:
            _save_tornado_plot(rows, baseline, fig_dir / "sensitivity_tornado.png")

    print("\n=== WP6.1 BASELINE ===")
    print("  Markerless:", baseline["markerless"])
    print("  AprilTag:  ", baseline["apriltag"])
    print("\n=== WP6.1 TOLERANCE TABLE (+2.0 mm / +0.2 deg) ===")
    print(tol_md)
    print(f"[PASS] Saved sensitivity study outputs to {out_dir} (tornado plot={plot_ok})")


if __name__ == "__main__":
    main()
