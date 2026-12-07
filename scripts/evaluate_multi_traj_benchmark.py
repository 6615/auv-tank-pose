#!/usr/bin/env python3
"""
Multi-Trajectory (10 Unseen Isaac Sim RTX Sequences) 6D Pose Benchmark (WP7.5 Stage C).

Evaluates 7 isolated pipelines across 10 diverse unseen 1080P rendered sequences
(`kinematic` x4, `hydro` x3, `towed` x3 = 480 stereo frames total), computing per-sequence,
per-family, and combined metrics with 2000-resample trajectory-level Bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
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
    estimate_pose_multiview_refractive,
)
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.fusion import PoseFusion, build_ekf_from_config, load_ekf_config


def rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def rpy_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> np.ndarray:
    e1 = Rotation.from_matrix(R_est).as_euler("xyz", degrees=True)
    e2 = Rotation.from_matrix(R_gt).as_euler("xyz", degrees=True)
    return np.abs((e1 - e2 + 180.0) % 360.0 - 180.0)


def _load_rig(meta: dict) -> List[SubmergedCamera]:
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


def _to_vision_payload(res: dict, cams: List[SubmergedCamera]) -> dict:
    ok_v = bool(res.get("success", False))
    na_v = int(res.get("num_active_views", 0)) if ok_v else 0
    payload: Dict[str, Any] = {"success": ok_v, "num_active_views": na_v, "T_w_b": res.get("T_w_b") if ok_v else None}
    if ok_v and na_v == 1:
        cs = int(res["active_cam_idx"])
        _, dw_s = cams[cs].pixel_to_water_ray_world(np.mean(res["uvs"][cs][res["viss"][cs]], axis=0)[None, :])
        payload["cam_pos_w"] = cams[cs].T_w_c[:3, 3]
        payload["obs_water_ray_dir_w"] = dw_s[0]
    return payload


def _bootstrap_ci(seq_lists: List[Dict[str, Any]], key: str, stat_fn, n_boot: int = 2000, seed: int = 2026) -> Dict[str, Any]:
    def _eval(items):
        vals = [v for it in items for v in it[key] if np.isfinite(v)]
        return float(stat_fn(vals)) if vals else float("nan")

    pt = _eval(seq_lists)
    if not np.isfinite(pt) or len(seq_lists) == 0:
        return {"val": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    m = len(seq_lists)
    bs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        bs[b] = _eval([seq_lists[i] for i in idx])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return {"val": round(pt, 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}


def _summarize_group(seq_lists: List[Dict[str, Any]]) -> Dict[str, Any]:
    tot_frames = sum(s["n_frames"] for s in seq_lists)
    tot_solved = sum(s["n_solved"] for s in seq_lists)
    tot_dual = sum(s["n_dual"] for s in seq_lists)
    tot_mono = sum(s["n_mono"] for s in seq_lists)
    tot_flips = sum(s["unamb_flips_gt10deg"] for s in seq_lists)
    tot_amb = sum(s["ambiguous_frames"] for s in seq_lists)
    return {
        "n_sequences": len(seq_lists),
        "total_frames": tot_frames,
        "solved_frames": tot_solved,
        "solved_rate_pct": round(100.0 * tot_solved / max(1, tot_frames), 1),
        "dual_frames": tot_dual,
        "mono_frames": tot_mono,
        "unamb_flips_gt10deg": tot_flips,
        "ambiguous_frames": tot_amb,
        "pos_median_mm": _bootstrap_ci(seq_lists, "pos_mm", np.median),
        "pos_mean_mm": _bootstrap_ci(seq_lists, "pos_mm", np.mean),
        "rot_median_deg": _bootstrap_ci(seq_lists, "rot_deg", np.median),
        "rot_mean_deg": _bootstrap_ci(seq_lists, "rot_deg", np.mean),
        "roll_median_deg": _bootstrap_ci(seq_lists, "roll_deg", np.median),
        "pitch_yaw_mean_deg": _bootstrap_ci(seq_lists, "py_deg", np.mean),
    }


def _plot_summary_figure(combined_summary: Dict[str, Any], out_path: Path) -> None:
    plot_methods = [
        ("A1_v2_apriltag_refine_all", "A1 (v2)\nAprilTag", "#16a34a"),
        ("A3_v1_yolo_snell", "A3 (V1)\nYOLO+Snell", "#f59e0b"),
        ("A5a_pure_vision_cold", "A5a (V2+)\nPure Vis Cold", "#2563eb"),
        ("A5b_pure_vision_hist", "A5b (V2+)\nPure Vis Hist", "#0ea5e9"),
        ("A6_v1_hydro_ekf", "A6 (v1)\nHydro EKF", "#ef4444"),
        ("A6_v2_cv_vision_first", "A6 (v2)\nVisFirst+CV", "#7c3aed"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    xs = np.arange(len(plot_methods))
    for ax, key, ylabel, title in [
        (ax1, "pos_median_mm", "Median 3D Position Error (mm)", "10 Unseen Sequences (480 Frames): Position Median + 95% CI"),
        (ax2, "roll_median_deg", "Median Roll Error (deg)", "10 Unseen Sequences (480 Frames): Roll Median + 95% CI"),
    ]:
        vals = [combined_summary[m][key]["val"] or 0.0 for m, _, _ in plot_methods]
        lo = [max(0.0, v - (combined_summary[m][key]["ci95"][0] or v)) for (m, _, _), v in zip(plot_methods, vals)]
        hi = [max(0.0, (combined_summary[m][key]["ci95"][1] or v) - v) for (m, _, _), v in zip(plot_methods, vals)]
        cols = [c for _, _, c in plot_methods]
        bars = ax.bar(xs, vals, yerr=[lo, hi], capsize=5, color=cols, alpha=0.88, error_kw={"ecolor": "#334155", "lw": 1.4})
        y_top = max(v + h for v, h in zip(vals, hi))
        ax.set_ylim(0.0, y_top * 1.16)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl, _ in plot_methods], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        for bar, v, h in zip(bars, vals, hi):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + h + y_top * 0.025,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#0f172a",
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Multi-Trajectory (10 Unseen Sequences) RTX Benchmark")
    parser.add_argument("--data_root", type=str, default=str(proj / "datasets" / "sim_eval_multi_traj"))
    parser.add_argument("--yolo_weights", type=str, default=str(proj / "weights" / "remus_yolo11n_pose_best.pt"))
    parser.add_argument("--roi_weights", type=str, default=str(proj / "weights" / "remus_tro_roi_dsnt_best.pt"))
    parser.add_argument("--cad_path", type=str, default=str(proj / "datasets" / "models" / "REMUS_metric_outer.obj"))
    parser.add_argument("--ekf_config", type=str, default=str(proj / "configs" / "ekf_tuned.yaml"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "multi_traj_10seq"))
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--replot_json", type=str, default=None, help="Re-generate summary figure from an existing JSON")
    args = parser.parse_args()

    if args.replot_json:
        payload = json.loads(Path(args.replot_json).read_text(encoding="utf-8"))
        fig_dir = (proj / "docs" / "figures") if args.publish else Path(args.out_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        out_fig = fig_dir / "multi_traj_10seq_summary.png"
        _plot_summary_figure(payload["combined"], out_fig)
        print(f"[PASS] Replotted {out_fig} from {args.replot_json}")
        return

    data_root = Path(args.data_root)
    seq_dirs = sorted([d for d in data_root.iterdir() if d.is_dir() and (d / "markerless" / "gt_poses_and_rig.json").is_file()])
    if not seq_dirs:
        raise FileNotFoundError(f"No rendered sequences found in {data_root}")

    first_meta = json.loads((seq_dirs[0] / "markerless" / "gt_poses_and_rig.json").read_text(encoding="utf-8"))
    pts_b = np.array(first_meta["keypoints_body_m"], dtype=np.float64)

    yolo_model = YOLO(args.yolo_weights)
    tag_legacy = UnderwaterAprilTagEstimator(default_remus_apriltag_collar(0.076), tag_source="opencv", init_strategy="legacy")
    tag_refine = UnderwaterAprilTagEstimator(default_remus_apriltag_collar(0.076), tag_source="opencv", init_strategy="refine_all")
    tro_est = TROMarkerlessEstimator(args.yolo_weights, args.roi_weights, args.cad_path, pts_b, device=args.device)
    ekf_cfg = load_ekf_config(args.ekf_config)
    mc_v2 = ekf_cfg["measurement_noise"]

    methods = [
        "A1_v1_apriltag_legacy",
        "A1_v2_apriltag_refine_all",
        "A3_v1_yolo_snell",
        "A5a_pure_vision_cold",
        "A5b_pure_vision_hist",
        "A6_v1_hydro_ekf",
        "A6_v2_cv_vision_first",
    ]
    all_seq_records: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    by_family: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    per_seq_summary: Dict[str, Any] = {}

    for s_idx, sdir in enumerate(seq_dirs, start=1):
        ml_dir = sdir / "markerless"
        at_dir = sdir / "apriltag"
        has_at = (at_dir / "gt_poses_and_rig.json").is_file()

        meta = json.loads((ml_dir / "gt_poses_and_rig.json").read_text(encoding="utf-8"))
        cams = _load_rig(meta)
        cams_at = _load_rig(json.loads((at_dir / "gt_poses_and_rig.json").read_text(encoding="utf-8"))) if has_at else cams
        dt = float(meta["trajectory_dt_s"])
        frames = meta["frames"]
        fam = meta.get("trajectory_family", sdir.name.split("_")[0])
        seq_name = meta.get("trajectory_name", sdir.name)
        print(f"[{s_idx:02d}/{len(seq_dirs)}] Evaluating {seq_name} ({fam}, {len(frames)} frames, has_at={has_at})...", flush=True)

        buckets = {
            m: {
                "seq_name": seq_name,
                "family": fam,
                "n_frames": len(frames),
                "n_solved": 0,
                "n_dual": 0,
                "n_mono": 0,
                "unamb_flips_gt10deg": 0,
                "ambiguous_frames": 0,
                "pos_mm": [],
                "rot_deg": [],
                "roll_deg": [],
                "py_deg": [],
            }
            for m in methods
        }

        prev_at_leg = None
        prev_at_ref = None
        prev_a3 = None
        prev_a5b = None
        fus_v1 = PoseFusion(
            ekf_factory=lambda T0: build_ekf_from_config(T0, "hydro", 0.30, None, None),
            policy="legacy",
            pos_std_m=0.011,
            rot_std_rad=(0.045, 0.022, 0.022),
            mahalanobis_gate=6.5,
        )
        fus_v2 = PoseFusion(
            ekf_factory=lambda T0: build_ekf_from_config(T0, "constant_velocity", 0.0, ekf_cfg, 1.0),
            policy="vision_first",
            max_coast_s=1.0,
            pos_std_m=float(mc_v2["pos_std_m"]),
            rot_std_rad=mc_v2["rot_std_rad"],
            mahalanobis_gate=float(mc_v2["mahalanobis_gate"]),
        )
        tau_v1 = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        tau_v2 = np.zeros(6, dtype=np.float64)

        def _add(m_key: str, T_est, T_gt, n_views: int, amb: bool = False):
            b = buckets[m_key]
            if amb:
                b["ambiguous_frames"] += 1
            if T_est is None or not np.all(np.isfinite(T_est)):
                return
            pe = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * 1000.0)
            re = rot_err_deg(T_est[:3, :3], T_gt[:3, :3])
            rpy = rpy_err_deg(T_est[:3, :3], T_gt[:3, :3])
            b["n_solved"] += 1
            if n_views >= 2:
                b["n_dual"] += 1
            else:
                b["n_mono"] += 1
            if (not amb) and re > 10.0:
                b["unamb_flips_gt10deg"] += 1
            b["pos_mm"].append(pe)
            b["rot_deg"].append(re)
            b["roll_deg"].append(float(rpy[0]))
            b["py_deg"].append(float(0.5 * (rpy[1] + rpy[2])))

        for f_i, fr in enumerate(frames):
            T_gt = np.array(fr["T_w_b"], dtype=np.float64)
            im1 = cv2.imread(str(ml_dir / "cam1" / f"frame_{f_i:03d}.png"))
            im2 = cv2.imread(str(ml_dir / "cam2" / f"frame_{f_i:03d}.png"))

            if has_at:
                im1_at = cv2.imread(str(at_dir / "cam1" / f"frame_{f_i:03d}.png"))
                im2_at = cv2.imread(str(at_dir / "cam2" / f"frame_{f_i:03d}.png"))
                r_leg = tag_legacy.estimate_pose(cams_at, [im1_at, im2_at], T_init_guess=prev_at_leg)
                if r_leg.get("success"):
                    prev_at_leg = r_leg["T_w_b"]
                    _add("A1_v1_apriltag_legacy", prev_at_leg, T_gt, 2, False)
                r_ref = tag_refine.estimate_pose(cams_at, [im1_at, im2_at], T_init_guess=prev_at_ref)
                if r_ref.get("success"):
                    amb_r = bool(r_ref.get("ambiguous", False))
                    if not amb_r:
                        prev_at_ref = r_ref["T_w_b"]
                    _add("A1_v2_apriltag_refine_all", r_ref["T_w_b"], T_gt, 2, amb_r)

            # A3: V1 Full-Image YOLO + Snell
            u1, v1, c1 = _predict_yolo_kpts(yolo_model, im1)
            u2, v2, c2 = _predict_yolo_kpts(yolo_model, im2)
            nv_y = int(np.sum(v1) >= 4) + int(np.sum(v2) >= 4)
            T_a3 = None
            if nv_y >= 2:
                try:
                    r3 = estimate_pose_multiview_refractive(cams, pts_b, [u1, u2], [v1, v2], [c1, c2], T_init_guess=prev_a3, robust_loss="soft_l1")
                    if r3.get("success"):
                        T_a3 = r3["T_w_b"]
                        prev_a3 = T_a3
                except Exception:
                    pass
            _add("A3_v1_yolo_snell", T_a3, T_gt, nv_y)

            # A5a: Cold-Start
            r5a = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=None, use_cad_contour_refinement=True, allow_prior_box=False, allow_monocular_fallback=False)
            _add("A5a_pure_vision_cold", r5a["T_w_b"] if r5a.get("success") else None, T_gt, r5a.get("num_active_views", 0))

            # A5b: Self-History
            r5b = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=prev_a5b, use_cad_contour_refinement=True, allow_prior_box=True)
            T_5b = r5b["T_w_b"] if r5b.get("success") else None
            if T_5b is not None and r5b.get("num_active_views", 0) >= 2:
                prev_a5b = T_5b
            _add("A5b_pure_vision_hist", T_5b, T_gt, r5b.get("num_active_views", 0))

            # A6 v1 (legacy hydro)
            r6_1 = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=fus_v1.prior_pose(), use_cad_contour_refinement=True, allow_prior_box=True)
            p6_1 = _to_vision_payload(r6_1, cams)
            T6_1, _ = fus_v1.step(dt, p6_1, tau_ctrl_body=tau_v1)
            _add("A6_v1_hydro_ekf", T6_1, T_gt, p6_1["num_active_views"])

            # A6 v2 (vision_first CV)
            r6_2 = tro_est.estimate_pose(cams, [im1, im2], T_init_guess=fus_v2.prior_pose(), use_cad_contour_refinement=True, allow_prior_box=True)
            p6_2 = _to_vision_payload(r6_2, cams)
            T6_2, _ = fus_v2.step(dt, p6_2, tau_ctrl_body=tau_v2)
            _add("A6_v2_cv_vision_first", T6_2, T_gt, p6_2["num_active_views"])

        per_seq_summary[seq_name] = {
            "family": fam,
            "methods": {
                m: {
                    "solved": buckets[m]["n_solved"],
                    "dual": buckets[m]["n_dual"],
                    "mono": buckets[m]["n_mono"],
                    "flips": buckets[m]["unamb_flips_gt10deg"],
                    "med_pos_mm": round(float(np.median(buckets[m]["pos_mm"])), 2) if buckets[m]["pos_mm"] else None,
                    "mean_pos_mm": round(float(np.mean(buckets[m]["pos_mm"])), 2) if buckets[m]["pos_mm"] else None,
                    "med_roll_deg": round(float(np.median(buckets[m]["roll_deg"])), 2) if buckets[m]["roll_deg"] else None,
                    "med_rot_deg": round(float(np.median(buckets[m]["rot_deg"])), 2) if buckets[m]["rot_deg"] else None,
                }
                for m in methods
            },
        }
        by_family.setdefault(fam, {m: [] for m in methods})
        for m in methods:
            all_seq_records[m].append(buckets[m])
            by_family[fam][m].append(buckets[m])

    combined_summary = {m: _summarize_group(all_seq_records[m]) for m in methods}
    family_summary = {fam: {m: _summarize_group(by_family[fam][m]) for m in methods} for fam in sorted(by_family)}

    payload = {
        "n_sequences": len(seq_dirs),
        "total_stereo_frames": sum(len(json.loads((d / "markerless" / "gt_poses_and_rig.json").read_text())["frames"]) for d in seq_dirs),
        "combined": combined_summary,
        "by_family": family_summary,
        "per_sequence": per_seq_summary,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = (proj / "docs" / "results") if args.publish else out_dir
    fig_dir = (proj / "docs" / "figures") if args.publish else out_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    (res_dir / "multi_traj_10seq_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (res_dir / "multi_traj_10seq_results.meta.json").write_text(
        json.dumps(collect_runtime_metadata({"script": "evaluate_multi_traj_benchmark", "n_sequences": len(seq_dirs)}), indent=2),
        encoding="utf-8",
    )

    _plot_summary_figure(combined_summary, fig_dir / "multi_traj_10seq_summary.png")

    print("\n================ 10 UNSEEN SEQUENCES (480 FRAMES) SUMMARY (with 95% Trajectory Bootstrap CI) ================")
    print(f"{'Method':28s} | {'Med Pos [95%CI] mm':22s} | {'Mean Pos mm':11s} | {'Med Roll [95%CI]':19s} | {'Med SO3':7s} | {'Solved':8s} | {'Flips'}")
    print("-" * 116)
    for m in methods:
        r = combined_summary[m]
        pm, rm = r["pos_median_mm"], r["roll_median_deg"]
        print(
            f"{m:28s} | {str(pm['val']):>5s} [{str(pm['ci95'][0]):>5s},{str(pm['ci95'][1]):>5s}]   | "
            f"{str(r['pos_mean_mm']['val']):>8s} mm | {str(rm['val']):>5s} [{str(rm['ci95'][0]):>5s},{str(rm['ci95'][1]):>5s}] | "
            f"{str(r['rot_median_deg']['val']):>6s}° | {r['solved_rate_pct']:5.1f}%   | {r['unamb_flips_gt10deg']}"
        )
    print(f"\n[PASS] Saved {res_dir / 'multi_traj_10seq_results.json'} & {fig_dir / 'multi_traj_10seq_summary.png'}")


if __name__ == "__main__":
    main()
