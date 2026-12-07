#!/usr/bin/env python3
"""
Offline Dual-Camera Recording 6D Pose Inference Pipeline (WP8.1, No Ground Truth Required).

Processes a dual-camera recording directory (`cam1/`, `cam2/`, and `sync_timestamps.jsonl` or `.json`),
runs AprilTag, Markerless T-RO, or both, optionally fuses with EKF (`PoseFusion`), writes `poses.csv`,
and exports periodic diagnostic overlays (+ optional MP4 video).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from auv_tank_pose import (
    SubmergedCamera,
    UnderwaterAprilTagEstimator,
    default_remus_apriltag_collar,
)
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.capture import load_timestamps_jsonl
from auv_tank_pose.config import load_config
from auv_tank_pose.fusion import PoseFusion, build_ekf_from_config, load_ekf_config


def load_rig_cameras(rig_path: Path) -> List[SubmergedCamera]:
    """Load calibrated dual SubmergedCamera list from either calibrated_rig.yaml or gt_poses_and_rig.json."""
    text = rig_path.read_text(encoding="utf-8")
    data = json.loads(text) if rig_path.suffix.lower() == ".json" else yaml.safe_load(text)
    cams = []
    for cd in data["cameras"]:
        cams.append(
            SubmergedCamera(
                K=np.asarray(cd["K"], dtype=np.float64),
                T_w_c=np.asarray(cd["T_w_c"], dtype=np.float64),
                port_type=cd.get("port_type", "flat_port"),
                port_distance_m=float(cd.get("port_distance_m", 0.008)),
                port_glass_thickness_m=float(cd.get("port_glass_thickness_m", 0.005)),
                port_normal_cam=cd.get("port_normal_cam"),
                n_air=float(cd.get("n_air", 1.0003)),
                n_glass=float(cd.get("n_glass", 1.5200)),
                n_water=float(cd.get("n_water", 1.3330)),
                dist_coeffs=np.asarray(cd.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
            )
        )
    return cams


def load_recording_index(rec_dir: Path, default_dt: float = 1.0 / 6.0) -> List[Dict[str, Any]]:
    """
    Build ordered frame list `(idx, t_s, cam1_path, cam2_path)` from `sync_timestamps.jsonl`
    (or `.json`, or matched sorted filenames in `cam1/` & `cam2/`).
    """
    c1_dir = rec_dir / "cam1"
    c2_dir = rec_dir / "cam2"
    map1 = {p.stem: p for ext in ("*.png", "*.jpg", "*.jpeg") for p in c1_dir.glob(ext)}
    map2 = {p.stem: p for ext in ("*.png", "*.jpg", "*.jpeg") for p in c2_dir.glob(ext)}
    common_stems = sorted(set(map1) & set(map2))
    if not common_stems:
        raise FileNotFoundError(f"No matched stereo image pairs found in {c1_dir} and {c2_dir}")

    jsonl_p = rec_dir / "sync_timestamps.jsonl"
    json_p = rec_dir / "sync_timestamps.json"
    ts_records: List[Dict[str, Any]] = []
    if jsonl_p.is_file():
        ts_records = load_timestamps_jsonl(jsonl_p)
    elif json_p.is_file():
        ts_records = json.loads(json_p.read_text(encoding="utf-8"))

    if ts_records:
        frames = []
        t0 = float(ts_records[0].get("t1_mono_s", ts_records[0].get("t", 0.0)))
        for k, r in enumerate(ts_records):
            idx = int(r.get("idx", k))
            t_raw = float(r.get("t1_mono_s", r.get("t", k * default_dt)))
            t_rel = t_raw - t0 if "t1_mono_s" in r else t_raw
            p1 = c1_dir / r["cam1_file"] if "cam1_file" in r else None
            p2 = c2_dir / r["cam2_file"] if "cam2_file" in r else None
            if p1 is None or not p1.is_file():
                for pat in (f"pair_{idx:04d}", f"frame_{idx:03d}", f"frame_{idx:04d}"):
                    if pat in map1 and pat in map2:
                        p1, p2 = map1[pat], map2[pat]
                        break
            if p1 is not None and p2 is not None and p1.is_file() and p2.is_file():
                frames.append({"idx": idx, "t": t_rel, "cam1": p1, "cam2": p2})
        if frames:
            return frames

    return [
        {"idx": i, "t": i * float(default_dt), "cam1": map1[stem], "cam2": map2[stem]}
        for i, stem in enumerate(common_stems)
    ]


def draw_pose_overlay(
    im1: np.ndarray,
    im2: np.ndarray,
    cams: List[SubmergedCamera],
    T_w_b: Optional[np.ndarray],
    label: str,
) -> np.ndarray:
    """Render side-by-side stereo overlay projecting 3D body axes (no GT needed)."""
    panels = []
    axes_b = np.array([[0, 0, 0], [0.28, 0, 0], [0, 0.16, 0], [0, 0, 0.16]], dtype=np.float64)
    for ci, (im, cam) in enumerate(zip((im1, im2), cams), start=1):
        out = im.copy()
        if T_w_b is not None and np.all(np.isfinite(T_w_b)):
            ax_w = axes_b @ T_w_b[:3, :3].T + T_w_b[:3, 3]
            uv, ok = cam.project_world_point(ax_w, return_valid=True)
            if np.all(ok):
                pts = np.round(uv).astype(int)
                o = tuple(pts[0])
                cv2.arrowedLine(out, o, tuple(pts[1]), (40, 60, 255), 3, tipLength=0.18)
                cv2.arrowedLine(out, o, tuple(pts[2]), (60, 240, 60), 3, tipLength=0.22)
                cv2.arrowedLine(out, o, tuple(pts[3]), (255, 160, 30), 3, tipLength=0.22)
        cv2.rectangle(out, (8, 8), (620, 44), (18, 22, 28), -1)
        cv2.putText(out, f"Cam{ci} | {label}", (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 248, 255), 2)
        panels.append(cv2.resize(out, (960, 540), interpolation=cv2.INTER_AREA))
    return np.hstack(panels)


def _pose_to_row(
    idx: int,
    t_s: float,
    method: str,
    T_w_b: Optional[np.ndarray],
    ambiguous: bool,
    reproj_rmse_px: float,
    n_tags: int,
    n_keypoints: int,
    source: str,
) -> Dict[str, Any]:
    if T_w_b is not None and np.all(np.isfinite(T_w_b)):
        q = Rotation.from_matrix(T_w_b[:3, :3]).as_quat()  # qx, qy, qz, qw
        x, y, z = T_w_b[:3, 3]
        ok = True
    else:
        q = [float("nan")] * 4
        x = y = z = float("nan")
        ok = False
    return {
        "idx": idx,
        "t": round(float(t_s), 6),
        "method": method,
        "success": ok,
        "ambiguous": bool(ambiguous),
        "x": x,
        "y": y,
        "z": z,
        "qx": q[0],
        "qy": q[1],
        "qz": q[2],
        "qw": q[3],
        "reproj_rmse_px": reproj_rmse_px,
        "n_tags": n_tags,
        "n_keypoints": n_keypoints,
        "source": source,
    }


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Offline Dual-Camera Recording 6D Pose Estimator (WP8.1)")
    parser.add_argument("--recording", type=str, required=True, help="Recording dir with cam1/, cam2/, sync_timestamps.jsonl")
    parser.add_argument("--rig", type=str, default=str(proj / "configs" / "calibrated_rig.yaml"))
    parser.add_argument("--config", type=str, default=str(proj / "configs" / "tank_and_cameras.yaml"))
    parser.add_argument("--method", choices=["apriltag", "markerless", "both"], default="both")
    parser.add_argument("--tag_source", choices=["opencv", "apriltag_official"], default="opencv")
    parser.add_argument("--apriltag_init_strategy", choices=["legacy", "refine_all"], default="refine_all")
    parser.add_argument("--tag_size_m", type=float, default=0.076)
    parser.add_argument("--fusion_policy", choices=["none", "legacy", "vision_first"], default="vision_first")
    parser.add_argument("--ekf_motion_model", choices=["hydro", "constant_velocity"], default="constant_velocity")
    parser.add_argument("--ekf_config", type=str, default=str(proj / "configs" / "ekf_tuned.yaml"))
    parser.add_argument("--tau_cruise", type=float, default=0.0)
    parser.add_argument("--ekf_init_speed", type=float, default=0.0)
    parser.add_argument("--markerless_cold_start", action="store_true", help="Run per-frame cold-start markerless (matches A5a)")
    parser.add_argument("--yolo_weights", type=str, default=str(proj / "weights" / "remus_yolo11n_pose_best.pt"))
    parser.add_argument("--roi_weights", type=str, default=str(proj / "weights" / "remus_tro_roi_dsnt_best.pt"))
    parser.add_argument("--cad_path", type=str, default=str(proj / "datasets" / "models" / "REMUS_metric_outer.obj"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--overlay_every", type=int, default=10, help="Save overlay PNG every N frames (0 disables)")
    parser.add_argument("--save_mp4", action="store_true", help="Write overlay.mp4 across all frames")
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "run_pose_on_recording"))
    args = parser.parse_args()

    rec_dir = Path(args.recording)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ov_dir = out_dir / "overlays"
    if args.overlay_every > 0:
        ov_dir.mkdir(parents=True, exist_ok=True)

    cams = load_rig_cameras(Path(args.rig))
    frames = load_recording_index(rec_dir)
    print(f"[WP8.1] Loaded {len(frames)} stereo frames from {rec_dir} | method={args.method} | fusion={args.fusion_policy}")

    tag_est = None
    if args.method in ("apriltag", "both"):
        tag_est = UnderwaterAprilTagEstimator(
            default_remus_apriltag_collar(tag_size_m=args.tag_size_m),
            tag_source=args.tag_source,
            init_strategy=args.apriltag_init_strategy,
        )

    tro_est = None
    if args.method in ("markerless", "both"):
        from auv_tank_pose import TROMarkerlessEstimator

        cfg = load_config(args.config)
        pts_b = np.array(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)
        tro_est = TROMarkerlessEstimator(
            args.yolo_weights, args.roi_weights, args.cad_path, pts_b, device=args.device
        )

    fusion_ml: Optional[PoseFusion] = None
    if tro_est is not None and args.fusion_policy != "none":
        ekf_cfg = load_ekf_config(args.ekf_config) if args.ekf_config and Path(args.ekf_config).is_file() else {}
        mc = ekf_cfg.get("measurement_noise", {}) if isinstance(ekf_cfg.get("measurement_noise"), dict) else {}
        max_coast_s = float(ekf_cfg.get("max_coast_s", 1.0))
        fusion_ml = PoseFusion(
            ekf_factory=lambda T0: build_ekf_from_config(
                T0,
                motion_model=args.ekf_motion_model,
                init_speed_m_s=args.ekf_init_speed,
                ekf_cfg=ekf_cfg,
                max_coast_s=max_coast_s,
            ),
            policy=args.fusion_policy,
            max_coast_s=max_coast_s,
            pos_std_m=float(mc.get("pos_std_m", 0.011)),
            rot_std_rad=mc.get("rot_std_rad", (0.045, 0.022, 0.022)),
            mahalanobis_gate=float(mc.get("mahalanobis_gate", 6.5)),
        )

    tau_ctrl = np.array([float(args.tau_cruise), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    prev_at: Optional[np.ndarray] = None
    prev_ml: Optional[np.ndarray] = None
    csv_rows: List[Dict[str, Any]] = []
    writer = None
    if args.save_mp4:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_dir / "overlay.mp4"), fourcc, 10.0, (1920, 540))

    prev_t: Optional[float] = None
    try:
        for k, fr in enumerate(frames):
            im1 = cv2.imread(str(fr["cam1"]))
            im2 = cv2.imread(str(fr["cam2"]))
            if im1 is None or im2 is None:
                continue
            dt = (fr["t"] - prev_t) if (prev_t is not None and fr["t"] > prev_t) else (1.0 / 6.0)
            prev_t = fr["t"]

            overlay_pose: Optional[np.ndarray] = None
            overlay_lbl = f"Frame {fr['idx']:04d}"

            if tag_est is not None:
                r_at = tag_est.estimate_pose(cams, [im1, im2], T_init_guess=prev_at)
                ok_at = bool(r_at.get("success", False))
                T_at = r_at.get("T_w_b") if ok_at else None
                is_amb = bool(r_at.get("ambiguous", False))
                if ok_at and (args.apriltag_init_strategy == "legacy" or not is_amb):
                    prev_at = T_at
                n_tags = int(r_at.get("num_tags_detections", 0))
                rmse_at = float(r_at.get("reproj_rmse_px", float("nan"))) if ok_at else float("nan")
                csv_rows.append(
                    _pose_to_row(
                        fr["idx"], fr["t"], "apriltag", T_at, is_amb, rmse_at, n_tags, 0,
                        "vision" if ok_at else "none",
                    )
                )
                if T_at is not None:
                    overlay_pose = T_at
                    overlay_lbl = f"F{fr['idx']:04d} AT(tags={n_tags},amb={is_amb})"

            if tro_est is not None:
                if args.markerless_cold_start:
                    r_ml = tro_est.estimate_pose(
                        cams, [im1, im2], T_init_guess=None,
                        use_cad_contour_refinement=True, allow_prior_box=False, allow_monocular_fallback=False,
                    )
                else:
                    prior = fusion_ml.prior_pose() if fusion_ml is not None else prev_ml
                    r_ml = tro_est.estimate_pose(
                        cams, [im1, im2], T_init_guess=prior,
                        use_cad_contour_refinement=True, allow_prior_box=True,
                    )

                ok_ml = bool(r_ml.get("success", False))
                na_ml = int(r_ml.get("num_active_views", 0)) if ok_ml else 0
                n_kpts = int(sum(int(np.sum(v)) for v in r_ml.get("viss", []))) if "viss" in r_ml else 0
                rmse_ml = float(r_ml.get("reproj_rmse_px", float("nan"))) if ok_ml else float("nan")

                if fusion_ml is not None:
                    payload = {"success": ok_ml, "num_active_views": na_ml, "T_w_b": r_ml.get("T_w_b") if ok_ml else None}
                    if ok_ml and na_ml == 1:
                        cs = int(r_ml["active_cam_idx"])
                        _, dw_s = cams[cs].pixel_to_water_ray_world(np.mean(r_ml["uvs"][cs][r_ml["viss"][cs]], axis=0)[None, :])
                        payload["cam_pos_w"] = cams[cs].T_w_c[:3, 3]
                        payload["obs_water_ray_dir_w"] = dw_s[0]
                    T_ml_out, src_ml = fusion_ml.step(dt, payload, tau_ctrl_body=tau_ctrl)
                else:
                    T_ml_out = r_ml.get("T_w_b") if ok_ml else None
                    src_ml = "vision" if ok_ml else "none"
                    if T_ml_out is not None and na_ml >= 2:
                        prev_ml = T_ml_out

                csv_rows.append(
                    _pose_to_row(fr["idx"], fr["t"], "markerless", T_ml_out, False, rmse_ml, 0, n_kpts, src_ml)
                )
                if T_ml_out is not None:
                    overlay_pose = T_ml_out
                    overlay_lbl = f"F{fr['idx']:04d} ML({src_ml},kpts={n_kpts})"

            need_ov = (args.overlay_every > 0 and k % args.overlay_every == 0) or (writer is not None)
            if need_ov:
                ov = draw_pose_overlay(im1, im2, cams, overlay_pose, overlay_lbl)
                if args.overlay_every > 0 and k % args.overlay_every == 0:
                    cv2.imwrite(str(ov_dir / f"overlay_{fr['idx']:04d}.png"), ov)
                if writer is not None:
                    writer.write(ov)
    finally:
        if writer is not None:
            writer.release()

    cols = ["idx", "t", "method", "success", "ambiguous", "x", "y", "z", "qx", "qy", "qz", "qw", "reproj_rmse_px", "n_tags", "n_keypoints", "source"]
    csv_path = out_dir / "poses.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)

    (out_dir / "poses.meta.json").write_text(
        json.dumps(
            collect_runtime_metadata(
                {
                    "script": "run_pose_on_recording",
                    "recording": str(rec_dir),
                    "rig": str(args.rig),
                    "method": args.method,
                    "fusion_policy": args.fusion_policy,
                    "n_frames": len(frames),
                    "n_rows": len(csv_rows),
                }
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[PASS] Wrote {len(csv_rows)} rows to {csv_path}")


if __name__ == "__main__":
    main()
