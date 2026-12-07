#!/usr/bin/env python3
"""
In-Air Flat-Port Camera Intrinsics & Lens Distortion Calibration CLI + Synthetic Self-Test (WP5.3).

Calibrates camera intrinsics `(fx, fy, cx, cy)` and distortion coefficients through the camera's
flat-port glass housing in air (Air -> Glass -> Air Snell refraction) to avoid the 1/Z flat-port
parallax bias caused by naive pinhole calibration.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import List
import cv2
import yaml

from auv_tank_pose import create_charuco_board
from auv_tank_pose.intrinsics_calibration import (
    calibrate_intrinsics_in_air,
    collect_charuco_points,
    generate_air_selftest_views,
)


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="In-Air Flat-Port Camera Intrinsics Calibration (WP5.3)")
    parser.add_argument("--images", type=str, default="", help="Directory of in-air ChArUco images")
    parser.add_argument("--camera", type=str, default="cam_1")
    parser.add_argument("--model", choices=["k5", "rational"], default="k5")
    port_grp = parser.add_mutually_exclusive_group()
    port_grp.add_argument("--flat_port", dest="use_flat_port", action="store_true", default=True)
    port_grp.add_argument("--no_flat_port", dest="use_flat_port", action="store_false")
    parser.add_argument("--glass_thickness_m", type=float, default=0.005)
    parser.add_argument("--n_glass", type=float, default=1.52)
    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=5)
    parser.add_argument("--square_len_m", type=float, default=0.080)
    parser.add_argument("--marker_len_m", type=float, default=0.060)
    parser.add_argument("--fix_aspect_ratio", action="store_true")
    parser.add_argument("--out", type=str, default="", help="Output YAML path (defaults to /tmp in --self_test)")
    parser.add_argument("--self_test", action="store_true", help="Run 25-view synthetic air flat-port self-test")
    args = parser.parse_args()

    board, _ = create_charuco_board(args.squares_x, args.squares_y, args.square_len_m, args.marker_len_m)
    flat_port = {"glass_thickness_m": args.glass_thickness_m, "n_glass": args.n_glass} if args.use_flat_port else None

    file_manifest: List[dict] = []
    K_gt = dist_gt = None
    if args.self_test or not args.images:
        is_selftest = True
        print("[WP5.3 Self-Test] Rendering 25 synthetic in-air flat-port ChArUco views (grid=32x24)...")
        images, K_gt, dist_gt = generate_air_selftest_views(
            board,
            sq_x=args.squares_x,
            sq_y=args.squares_y,
            sq_m=args.square_len_m,
            glass_thickness_m=args.glass_thickness_m,
            n_glass=args.n_glass,
        )
        out_path = Path(args.out) if args.out else Path(f"/tmp/auv_tank_pose_intrinsics_{args.camera}_selftest.yaml")
        for idx, im in enumerate(images):
            file_manifest.append({"file": f"synthetic_{idx:02d}.png", "sha256": hashlib.sha256(im.tobytes()).hexdigest()})
    else:
        is_selftest = False
        img_dir = Path(args.images)
        img_paths = sorted(p for ext in ("*.png", "*.jpg", "*.jpeg") for p in img_dir.glob(ext))
        if not img_paths:
            raise FileNotFoundError(f"No images found in {img_dir}")
        images = []
        for p in img_paths:
            im = cv2.imread(str(p))
            if im is not None:
                images.append(im)
                file_manifest.append({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        out_path = Path(args.out) if args.out else (proj / "configs" / f"intrinsics_{args.camera}.yaml")

    H, W = images[0].shape[:2]
    collected = collect_charuco_points(images, board, min_corners=8)
    print(f"[WP5.3] Collected {len(collected)}/{len(images)} usable ChArUco views at {W}x{H}")
    obj_list = [c[0] for c in collected]
    img_list = [c[1] for c in collected]

    res = calibrate_intrinsics_in_air(
        obj_list,
        img_list,
        image_size=(W, H),
        model=args.model,
        flat_port=flat_port,
        fix_aspect_ratio=args.fix_aspect_ratio,
    )

    K_est, d_est = res["K"], res["dist"]
    print(
        f"[WP5.3] Step 1 (pinhole) RMS = {res['step1']['rms_px']:.4f} px | "
        f"fx={res['step1']['K'][0,0]:.2f}, fy={res['step1']['K'][1,1]:.2f}"
    )
    if res["step2"] is not None:
        print(
            f"[WP5.3] Step 2 (flat-port) RMS = {res['step2']['rms_px']:.4f} px | "
            f"fx={K_est[0,0]:.2f}, fy={K_est[1,1]:.2f}, cx={K_est[0,2]:.2f}, cy={K_est[1,2]:.2f}"
        )
    print(
        f"[WP5.3] Coverage (16x9) = {res['coverage_16x9']*100:.1f}% | "
        f"Distance range = {res['distance_range_m']} m | Dropped views = {res['dropped_view_indices']}"
    )

    if is_selftest and K_gt is not None and dist_gt is not None:
        fx_err_pct = abs(K_est[0, 0] - K_gt[0, 0]) / K_gt[0, 0] * 100.0
        fy_err_pct = abs(K_est[1, 1] - K_gt[1, 1]) / K_gt[1, 1] * 100.0
        cx_err = abs(K_est[0, 2] - K_gt[0, 2])
        cy_err = abs(K_est[1, 2] - K_gt[1, 2])
        s1_fx_err = abs(res["step1"]["K"][0, 0] - K_gt[0, 0])
        s2_fx_err = abs(K_est[0, 0] - K_gt[0, 0])
        print(
            f"[WP5.3 Self-Test] fx err = {fx_err_pct:.4f}% (Step1 bias {s1_fx_err:.2f} px -> Step2 bias {s2_fx_err:.2f} px) | "
            f"fy err = {fy_err_pct:.4f}% | cx err = {cx_err:.3f} px | cy err = {cy_err:.3f} px | RMS = {res['rms_px']:.4f} px"
        )

    manifest_hash = hashlib.sha256(
        "\n".join(f"{m['file']}:{m['sha256']}" for m in file_manifest).encode("utf-8")
    ).hexdigest()

    out_payload = {
        "camera": args.camera,
        "calibration_source": "synthetic_self_test" if is_selftest else "field_air_images",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "opencv_version": cv2.__version__,
        "image_size": res["image_size"],
        "model": args.model,
        "flat_port": flat_port,
        "K": K_est.tolist(),
        "dist": d_est.tolist(),
        "rms_px": round(float(res["rms_px"]), 5),
        "n_views": int(res["n_views_used"]),
        "dropped_view_indices": res["dropped_view_indices"],
        "coverage": res["coverage_16x9"],
        "distance_range_m": res["distance_range_m"],
        "monotonic_ok": bool(res["monotonic_ok"]),
        "step1_pinhole": {
            "K": res["step1"]["K"].tolist(),
            "dist": res["step1"]["dist"].tolist(),
            "rms_px": round(float(res["step1"]["rms_px"]), 5),
        },
        "residual_vs_distance": res["residual_vs_distance"],
        "input_manifest_sha256": manifest_hash,
        "input_files_count": len(file_manifest),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(out_payload, sort_keys=False), encoding="utf-8")
    print(f"[PASS] Saved air intrinsics YAML to {out_path}")


if __name__ == "__main__":
    main()
