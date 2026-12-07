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
from pathlib import Path
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    SubmergedCamera,
    calibrate_dual_submerged_rig,
    compute_relative_extrinsics,
    create_charuco_board,
    detect_charuco_corners,
    look_at_extrinsics,
    render_charuco_board_png,
)


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def _warp_board_into_flatport_image(
    cam: SubmergedCamera,
    board_img: np.ndarray,
    board_w_m: float,
    board_h_m: float,
    pad_m: float,
    T_w_b: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Render a physical underwater planar target into a flat-port camera image via dense Snell projection."""
    canvas = np.full((img_h, img_w, 3), (58, 44, 24), dtype=np.uint8)
    bh, bw = board_img.shape[:2]
    x_min, x_max = -pad_m, board_w_m + pad_m
    y_min, y_max = -pad_m, board_h_m + pad_m

    quad_3d_b = np.array([[x_min, y_min, 0], [x_max, y_min, 0], [x_max, y_max, 0], [x_min, y_max, 0]], dtype=np.float64)
    quad_3d_w = quad_3d_b @ T_w_b[:3, :3].T + T_w_b[:3, 3]

    pts_c = (quad_3d_w - cam.T_w_c[:3, 3]) @ cam.T_w_c[:3, :3]
    if np.any(pts_c[:, 2] <= 0.2):
        return canvas

    gx, gy = 8, 6
    xs = np.linspace(x_min, x_max, gx + 1)
    ys = np.linspace(y_min, y_max, gy + 1)
    us_tex = np.linspace(0, bw - 1, gx + 1)
    vs_tex = np.linspace(0, bh - 1, gy + 1)

    grid_x, grid_y = np.meshgrid(xs, ys)
    pts_b = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)], axis=-1)
    pts_w = pts_b @ T_w_b[:3, :3].T + T_w_b[:3, 3]
    uv_img = cam.project_world_point(pts_w)
    if not np.all(np.isfinite(uv_img)):
        return canvas
    uv_img = uv_img.reshape(gy + 1, gx + 1, 2)

    for iy in range(gy):
        for ix in range(gx):
            src_q = np.array(
                [[us_tex[ix], vs_tex[iy]], [us_tex[ix + 1], vs_tex[iy]], [us_tex[ix + 1], vs_tex[iy + 1]], [us_tex[ix], vs_tex[iy + 1]]],
                dtype=np.float32,
            )
            dst_q = np.array(
                [uv_img[iy, ix], uv_img[iy, ix + 1], uv_img[iy + 1, ix + 1], uv_img[iy + 1, ix]],
                dtype=np.float32,
            )
            H_mat = cv2.getPerspectiveTransform(src_q, dst_q)
            warped = cv2.warpPerspective(board_img, H_mat, (img_w, img_h))
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.round(dst_q).astype(np.int32), 255)
            canvas[mask > 0] = warped[mask > 0]
    return canvas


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

    media = cfg["media"]
    res_w, res_h = cfg["cameras"]["resolution"]
    cams_template = []
    for key in ("cam_1", "cam_2"):
        cc = cfg["cameras"][key]
        K = np.array([[cc["fx"], 0.0, cc["cx"]], [0.0, cc["fy"], cc["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.asarray(cc.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
        T_w_c = look_at_extrinsics(cc["position_world_m"], cc["look_at_world_m"])
        cams_template.append(
            SubmergedCamera(
                K=K,
                T_w_c=T_w_c,
                port_type=cc["port_type"],
                port_distance_m=cc["port_distance_m"],
                port_glass_thickness_m=cc["port_glass_thickness_m"],
                n_air=media["n_air"],
                n_glass=media["n_glass"],
                n_water=media["n_water"],
                dist_coeffs=dist,
            )
        )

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

            img1 = _warp_board_into_flatport_image(cams_template[0], board_png, board_w, board_h, pad_m, T_wb_front, res_w, res_h)
            img2 = _warp_board_into_flatport_image(cams_template[1], board_png, board_w, board_h, pad_m, T_wb_back, res_w, res_h)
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
    )

    print(f"Frames used: {res['num_frames_used']}/{len(paired_stems)} | Final Refractive Reprojection RMSE: {res['reproj_rmse_px']:.3f} px")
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
        },
        "reproj_rmse_px": res["reproj_rmse_px"],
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
