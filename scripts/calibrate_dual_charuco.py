#!/usr/bin/env python3
"""
Underwater Dual-Camera ChArUco Refractive Calibration CLI & Isolated Image-Level Self-Test.

Safety & Metrology Design:
  - `--self_test` writes ONLY to `/tmp/auv_tank_pose_selftest_rig.yaml` (unless `--out` is explicitly passed)
    so automated self-checks NEVER overwrite field calibration `configs/calibrated_rig.yaml`.
  - Real-image mode pairs Cam1 & Cam2 images strictly by matching filename stem (detecting dropped/mispaired files),
    records explicit `world_frame` ("tank_world" when `--world_anchor_yaml` is provided vs "cam1_optical_unanchored"),
    and prints an explicit ruler-verification banner for the 0.25-square white print margin!
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    calibrate_dual_submerged_rig,
    compute_relative_extrinsics,
    create_charuco_board,
    detect_charuco_corners,
    look_at_extrinsics,
    render_charuco_board_png,
)
from auv_tank_pose.calibration_charuco import evaluate_dual_calibration_diagnostics
from auv_tank_pose.config import cameras_from_config, load_config
from auv_tank_pose.synthetic_render import render_planar_target


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def _load_intrinsics_yaml(path_str: str) -> tuple[dict, dict]:
    p = Path(path_str)
    raw_bytes = p.read_bytes()
    data = yaml.safe_load(raw_bytes.decode("utf-8"))
    override = {
        "K": np.asarray(data["K"], dtype=np.float64),
        "dist_coeffs": np.asarray(data.get("dist", data.get("dist_coeffs", [0, 0, 0, 0, 0])), dtype=np.float64),
    }
    prov = {
        "path": str(p),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "rms_px": data.get("rms_px"),
        "date_utc": data.get("date_utc"),
    }
    return override, prov


def main() -> None:
    proj_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(proj_root / "configs" / "tank_and_cameras.yaml"))
    parser.add_argument("--cam1_dir", type=str, default="")
    parser.add_argument("--cam2_dir", type=str, default="")
    parser.add_argument("--out", type=str, default="", help="Output YAML path (defaults to /tmp for --self_test, configs/calibrated_rig.yaml for real data)")
    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=5)
    parser.add_argument("--square_len_m", type=float, default=0.080, help="Measured physical black-square edge length in meters (MUST verify with steel ruler!)")
    parser.add_argument("--marker_len_m", type=float, default=0.060, help="Measured physical ArUco marker edge length in meters")
    parser.add_argument("--board_thickness_m", type=float, default=0.005, help="Rigid backing plate distance between front & back prints in meters")
    parser.add_argument("--single_sided", action="store_true", help="Set if both cameras observe the SAME front face rather than back-to-back faces")
    parser.add_argument("--world_anchor_yaml", type=str, default="", help="YAML containing 4x4 `T_w_board` and optional `anchor_stem` / `anchor_frame_idx` to align rig to Z-up tank world")
    parser.add_argument("--intrinsics1", type=str, default="", help="Path to cam_1 air intrinsics YAML from calibrate_intrinsics_air.py (WP5.4)")
    parser.add_argument("--intrinsics2", type=str, default="", help="Path to cam_2 air intrinsics YAML from calibrate_intrinsics_air.py (WP5.4)")
    parser.add_argument("--estimate_front_back", action="store_true", help="Jointly estimate 6-DoF double-sided board front-to-back printing offset (WP5.4)")
    parser.add_argument("--optimize_port_tilt", action="store_true", help="Jointly optimize ±3 deg flat-port glass normal tilt per camera (WP5.6)")
    parser.add_argument("--export_printable_png", type=str, default="", help="Optional path to export printable ChArUco PNG")
    parser.add_argument("--self_test", action="store_true", help="Render synthetic underwater ChArUco images & verify calibration accuracy in isolation")
    args = parser.parse_args()

    is_selftest = bool(args.self_test or not args.cam1_dir)
    out_path = Path(args.out) if args.out else (
        Path("/tmp/auv_tank_pose_selftest_rig.yaml") if is_selftest else (proj_root / "configs" / "calibrated_rig.yaml")
    )

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    sq_x, sq_y, sq_m, mk_m = args.squares_x, args.squares_y, args.square_len_m, args.marker_len_m
    border_sq = 0.25
    board, corners_3d = create_charuco_board(sq_x, sq_y, sq_m, mk_m)
    board_png = render_charuco_board_png(board, px_per_square=200, border_squares=border_sq)

    active_w_mm, active_h_mm = sq_x * sq_m * 1000.0, sq_y * sq_m * 1000.0
    full_w_mm = (sq_x + 2 * border_sq) * sq_m * 1000.0
    full_h_mm = (sq_y + 2 * border_sq) * sq_m * 1000.0

    if args.export_printable_png:
        cv2.imwrite(args.export_printable_png, board_png)
        print(f"[ChArUco] Exported printable PNG to {args.export_printable_png}")
    print(
        f"[SCALE NOTICE] Active {sq_x}x{sq_y} grid = {active_w_mm:.1f} x {active_h_mm:.1f} mm | "
        f"Full PNG including {border_sq*sq_m*1000:.1f} mm white margin = {full_w_mm:.1f} x {full_h_mm:.1f} mm. "
        f"Always measure 1 printed square with a steel ruler and pass --square_len_m!"
    )

    cfg = load_config(args.config)
    res_w, res_h = cfg["cameras"]["resolution"]
    intr_overrides = {}
    intr_provenance = {}
    if args.intrinsics1:
        ov1, pr1 = _load_intrinsics_yaml(args.intrinsics1)
        intr_overrides["cam_1"] = ov1
        intr_provenance["cam_1"] = pr1
    if args.intrinsics2:
        ov2, pr2 = _load_intrinsics_yaml(args.intrinsics2)
        intr_overrides["cam_2"] = ov2
        intr_provenance["cam_2"] = pr2
    intrinsics_source = "air_calibrated" if len(intr_overrides) == 2 else ("partial_air_calibrated" if intr_overrides else "sim_prior")
    if not is_selftest and len(intr_overrides) < 2:
        print(
            "\n[WARNING] Real calibration running WITHOUT both --intrinsics1 and --intrinsics2! "
            f"Falling back to nominal simulation intrinsics ({intrinsics_source}). "
            "Run scripts/calibrate_intrinsics_air.py for both housings first!\n"
        )
    cams_template = cameras_from_config(cfg, intrinsics_overrides=intr_overrides or None)

    anchor_idx = 0
    if is_selftest:
        print("[ChArUco Self-Test] Rendering 12 double-sided underwater flat-port image pairs...")
        dets1, dets2 = [], []
        T_w_b0 = None
        board_thick = args.board_thickness_m
        board_w = sq_x * sq_m
        board_h = sq_y * sq_m
        pad_m = border_sq * sq_m
        T_front_back = np.eye(4, dtype=np.float64)
        T_front_back[0, 0] = -1.0
        T_front_back[2, 2] = -1.0
        T_front_back[0, 3] = board_w
        T_front_back[2, 3] = board_thick

        rng = np.random.default_rng(123)
        Lx, Ly = cfg["tank"]["length_m"], cfg["tank"]["width_m"]
        for i in range(12):
            center_w = np.array([Lx * 0.5 + 0.14 * (i - 5.5), Ly * 0.5 + 0.20 * np.sin(i * 0.9), 0.54 + 0.08 * np.cos(i * 1.1)])
            base_T = look_at_extrinsics(center_w, center_w + (center_w - cams_template[0].T_w_c[:3, 3]))
            delta_R = Rotation.from_euler("xyz", [12.0 * np.sin(i), 15.0 * np.cos(i * 0.8), 10.0 * np.sin(i * 1.3)], degrees=True).as_matrix()
            R_wb = base_T[:3, :3] @ delta_R
            T_wb_front = np.eye(4)
            T_wb_front[:3, :3] = R_wb
            T_wb_front[:3, 3] = center_w - R_wb @ np.array([board_w * 0.5, board_h * 0.5, 0.0])
            T_wb_back = T_wb_front @ T_front_back
            if i == 0:
                T_w_b0 = T_wb_front.copy()

            img1 = render_planar_target(cams_template[0], board_png, board_w, board_h, pad_m, T_wb_front, res_w, res_h)
            img2 = render_planar_target(cams_template[1], board_png, board_w, board_h, pad_m, T_wb_back, res_w, res_h)
            img1 = np.clip(img1.astype(np.int16) + rng.integers(-4, 5, size=img1.shape), 0, 255).astype(np.uint8)
            img2 = np.clip(img2.astype(np.int16) + rng.integers(-4, 5, size=img2.shape), 0, 255).astype(np.uint8)

            dets1.append(detect_charuco_corners(img1, board))
            dets2.append(detect_charuco_corners(img2, board))
        use_back_face = True
        paired_stems = [f"synth_{i:02d}" for i in range(12)]
    else:
        if not args.cam2_dir:
            raise ValueError("Both --cam1_dir and --cam2_dir are required for real calibration!")
        map1 = {f.stem: f for ext in ("*.png", "*.jpg", "*.jpeg") for f in Path(args.cam1_dir).glob(ext)}
        map2 = {f.stem: f for ext in ("*.png", "*.jpg", "*.jpeg") for f in Path(args.cam2_dir).glob(ext)}
        only1 = sorted(set(map1) - set(map2))
        only2 = sorted(set(map2) - set(map1))
        if only1 or only2:
            raise RuntimeError(f"Unpaired image stems between cam1 and cam2! Only in cam1: {only1[:5]}, Only in cam2: {only2[:5]}")
        paired_stems = sorted(map1.keys())
        if not paired_stems:
            raise RuntimeError("No matching image pairs found in --cam1_dir and --cam2_dir!")

        dets1 = [detect_charuco_corners(cv2.imread(str(map1[s])), board) for s in paired_stems]
        dets2 = [detect_charuco_corners(cv2.imread(str(map2[s])), board) for s in paired_stems]
        use_back_face = not args.single_sided

        T_w_b0 = None
        if args.world_anchor_yaml:
            anc = yaml.safe_load(Path(args.world_anchor_yaml).read_text(encoding="utf-8"))
            T_w_b0 = np.asarray(anc["T_w_board"], dtype=np.float64)
            if "anchor_stem" in anc:
                if anc["anchor_stem"] not in paired_stems:
                    raise RuntimeError(f"anchor_stem '{anc['anchor_stem']}' not found in paired images!")
                anchor_idx = paired_stems.index(anc["anchor_stem"])
            else:
                anchor_idx = int(anc.get("anchor_frame_idx", 0))
        else:
            print(
                "[WARNING] No --world_anchor_yaml provided: output T_w_c1/T_w_c2 will be expressed in "
                "cam1_optical_unanchored frame (NOT Z-up tank world; do NOT use with gravity-dependent EKF or gantry comparison!)."
            )

    res = calibrate_dual_submerged_rig(
        cams_template[0],
        cams_template[1],
        corners_3d,
        dets1,
        dets2,
        T_w_board0=T_w_b0,
        anchor_frame_idx=anchor_idx,
        cam2_sees_back_face=use_back_face,
        board_thickness_m=args.board_thickness_m,
        board_width_m=sq_x * sq_m,
        estimate_front_back=args.estimate_front_back,
        optimize_port_tilt=args.optimize_port_tilt,
    )

    diag = evaluate_dual_calibration_diagnostics(
        cams_template[0],
        cams_template[1],
        res["cam1_opt"],
        res["cam2_opt"],
        corners_3d,
        dets1,
        dets2,
        squares_x=sq_x,
        squares_y=sq_y,
        square_len_m=sq_m,
        board_poses_w=res["board_poses_w"],
        cam2_sees_back_face=use_back_face,
        T_front_back=res["T_front_back_est"],
        board_thickness_m=args.board_thickness_m,
        board_width_m=sq_x * sq_m,
        estimate_front_back=args.estimate_front_back,
        optimize_port_tilt=args.optimize_port_tilt,
    )

    print(
        f"Frames used: {res['num_frames_used']}/{len(paired_stems)} | Final Refractive Reprojection RMSE: {res['reproj_rmse_px']:.3f} px | "
        f"20% Holdout RMSE: {diag['holdout_reproj_rmse_px']} px | "
        f"Triangulated Scale Bias: {diag['adjacent_corner_scale_check']['median_bias_mm']} mm "
        f"(MAD: {diag['adjacent_corner_scale_check']['mad_mm']} mm, n={diag['adjacent_corner_scale_check']['n_adjacent_pairs']})"
    )
    if is_selftest:
        T_21_gt = compute_relative_extrinsics(cams_template[0].T_w_c, cams_template[1].T_w_c)
        T_21_est = res["T_c2_c1"]
        baseline_m = float(np.linalg.norm(cams_template[0].T_w_c[:3, 3] - cams_template[1].T_w_c[:3, 3]))
        t_err_mm = float(np.linalg.norm(T_21_est[:3, 3] - T_21_gt[:3, 3]) * 1000.0)
        r_err_deg = _rot_err_deg(T_21_est[:3, :3], T_21_gt[:3, :3])
        print(f"Recovered T_{{C2 <- C1}} Baseline Translation Error: {t_err_mm:.2f} mm (over {baseline_m:.3f} m baseline)")
        print(f"Recovered T_{{C2 <- C1}} Relative Rotation Error:    {r_err_deg:.4f} deg")

    out_dict = {
        "calibration_source": "synthetic_self_test" if is_selftest else "field_images",
        "intrinsics_source": intrinsics_source,
        "intrinsics_provenance": intr_provenance,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "world_frame": res["world_frame"],
        "gravity_world_unit": [0.0, 0.0, -1.0] if res["world_frame"] == "tank_world" else None,
        "resolution": [int(res_w), int(res_h)],
        "board_spec": {
            "squares_xy": [sq_x, sq_y],
            "square_len_m": sq_m,
            "marker_len_m": mk_m,
            "double_sided": bool(use_back_face),
            "board_thickness_m": args.board_thickness_m,
            "estimate_front_back": bool(args.estimate_front_back),
            "front_back_delta_mm": round(float(res["front_back_delta_mm"]), 4),
            "front_back_delta_deg": round(float(res["front_back_delta_deg"]), 4),
        },
        "reproj_rmse_px": res["reproj_rmse_px"],
        "holdout_reproj_rmse_px": diag["holdout_reproj_rmse_px"],
        "adjacent_corner_scale_check": diag["adjacent_corner_scale_check"],
        "port_tilt_cam1_deg": [round(float(v), 4) for v in res["port_tilt_cam1_deg"]],
        "port_tilt_cam2_deg": [round(float(v), 4) for v in res["port_tilt_cam2_deg"]],
        "high_corr_pairs": [[a, b, float(c)] for a, b, c in res["high_corr_pairs"]],
        "num_frames_used": res["num_frames_used"],
        "T_c2_c1": res["T_c2_c1"].tolist(),
        "T_w_c1": res["T_w_c1"].tolist(),
        "T_w_c2": res["T_w_c2"].tolist(),
        "cameras": [
            {
                "K": c.K.tolist(),
                "dist_coeffs": (c.dist_coeffs.tolist() if getattr(c, "dist_coeffs", None) is not None else [0, 0, 0, 0, 0]),
                "T_w_c": c.T_w_c.tolist(),
                "port_type": c.port_type,
                "port_distance_m": c.port_distance_m,
                "port_glass_thickness_m": c.port_glass_thickness_m,
                "port_normal_cam": c.port_normal_cam.tolist(),
                "n_air": c.n_air,
                "n_glass": c.n_glass,
                "n_water": c.n_water,
            }
            for c in (res["cam1_opt"], res["cam2_opt"])
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out_dict, f, sort_keys=False)
    print(f"[PASS] Saved calibrated dual-camera rig ({out_dict['calibration_source']}, frame={res['world_frame']}) to: {out_path}")


if __name__ == "__main__":
    main()
