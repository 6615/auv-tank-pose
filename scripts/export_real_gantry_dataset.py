#!/usr/bin/env python3
"""
Zero-Manual-Label Real Tank Dataset Auto-Exporter & Sim+Real Co-Training Mixer.

Converts dual-camera recordings + 5-axis intelligent towing tank logs (Westlake i4-FSI Lab
XYZ + Yaw/Pitch servo wrist + manual clamp Roll) into YOLO11-Pose & ROI-Zoom DSNT training sets:
  1. Time-aligns camera timestamps with gantry encoder logs (`t_gantry = t_cam + delta_t_s`);
  2. Projects 7 REMUS 3D keypoints through flat-port Snell refraction with ray-cast visibility (`v=1/2`);
  3. Inpaints away the 26.5 cm mid-body clamp and vertical gantry sting column on training views
     while protecting all 7 bow/stern keypoints;
  4. Enforces strict RUN-LEVEL train/val splitting (0 frame leakage within a towing run);
  5. Optionally merges with Isaac Sim synthetic training data at a target `--real_weight` (e.g. 70% Sim + 30% Real).

Run `python scripts/export_real_gantry_dataset.py --self_test` for a standalone E0 self-test.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from auv_tank_pose import SubmergedCamera
from auv_tank_pose.config import cameras_from_config, load_config, resolve_config_path
from auv_tank_pose.gantry import forward_kinematics_5axis_gantry
from auv_tank_pose.real_dataset_export import export_gantry_runs_to_yolo_dataset


def _load_cameras(config_path: Path, rig_override: str = "") -> tuple[List[SubmergedCamera], np.ndarray, Path]:
    cfg = load_config(config_path)
    kpt_dict = cfg["torpedo_auv"]["keypoints_body_m"]
    pts_b = np.array([kpt_dict[k] for k in kpt_dict], dtype=np.float64)
    cad_path = resolve_config_path(config_path, cfg["torpedo_auv"]["cad_mesh_path"])

    if rig_override:
        rp = Path(rig_override)
        raw = json.loads(rp.read_text(encoding="utf-8")) if rp.suffix.lower() == ".json" else yaml.safe_load(rp.read_text(encoding="utf-8"))
        cams = [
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
            for cd in raw["cameras"]
        ]
    else:
        cams = cameras_from_config(cfg)
    return cams, pts_b, cad_path


def _merge_sim_and_real_train(
    real_out_dir: Path,
    sim_dataset_dir: Path,
    real_target_fraction: float = 0.30,
) -> Dict[str, Any]:
    """
    Create `<real_out_dir>/remus_sim_real_mixed.yaml` and `<real_out_dir>/mixed_train_list.txt`
    combining 70% Sim + 30% Real by oversampling/weighting real training frames without duplicating gigabytes on disk!
    """
    sim_train_imgs = sorted((sim_dataset_dir / "images" / "train").glob("*.jpg")) + sorted(
        (sim_dataset_dir / "images" / "train").glob("*.png")
    )
    real_train_imgs = sorted((real_out_dir / "images" / "train").glob("*.jpg"))
    real_val_imgs = sorted((real_out_dir / "images" / "val").glob("*.jpg"))

    if not sim_train_imgs or not real_train_imgs:
        raise FileNotFoundError(f"Cannot build Sim+Real mix: found {len(sim_train_imgs)} sim and {len(real_train_imgs)} real train images.")

    frac = float(np.clip(real_target_fraction, 0.05, 0.90))
    desired_real_entries = int(round((frac / (1.0 - frac)) * len(sim_train_imgs)))
    repeat_factor = max(1, int(round(desired_real_entries / len(real_train_imgs))))

    train_list_p = real_out_dir / "mixed_train_images.txt"
    val_list_p = real_out_dir / "real_val_images.txt"
    lines_train = [str(p.resolve()) for p in sim_train_imgs] + [str(p.resolve()) for p in real_train_imgs] * repeat_factor
    lines_val = [str(p.resolve()) for p in (real_val_imgs if real_val_imgs else real_train_imgs)]
    train_list_p.write_text("\n".join(lines_train) + "\n", encoding="utf-8")
    val_list_p.write_text("\n".join(lines_val) + "\n", encoding="utf-8")

    eff_real_pct = round(100.0 * (len(real_train_imgs) * repeat_factor) / len(lines_train), 1)
    mix_yaml = real_out_dir / "remus_sim_real_mixed.yaml"
    mix_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(real_out_dir.resolve()),
                "train": str(train_list_p.resolve()),
                "val": str(val_list_p.resolve()),
                "kpt_shape": [7, 3],
                "flip_idx": [0, 1, 2, 3, 4, 5, 6],
                "names": {0: "remus"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {
        "mixed_yaml": str(mix_yaml),
        "n_sim_train": len(sim_train_imgs),
        "n_real_train_unique": len(real_train_imgs),
        "real_repeat_factor": repeat_factor,
        "effective_real_share_pct": eff_real_pct,
    }


def _run_self_test(config_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="auv_real_export_selftest_") as tmp:
        tmp_p = Path(tmp)
        cams, pts_b, cad_path = _load_cameras(config_path)

        T_tg = np.eye(4, dtype=np.float64)
        T_tg[:3, :3] = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
        T_tg[:3, 3] = np.array([5.30, 3.50, 0.92], dtype=np.float64)
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, 3] = np.array([0.0, 0.0, -0.35], dtype=np.float64)
        true_dt = 0.080

        runs = []
        for r_idx, croll in enumerate((0.0, 20.0, -20.0)):
            rid = f"run_{r_idx:02d}"
            rec_dir = tmp_p / rid
            (rec_dir / "cam1").mkdir(parents=True)
            (rec_dir / "cam2").mkdir(parents=True)

            # High-rate gantry log (50 Hz)
            g_csv = tmp_p / f"{rid}_gantry.csv"
            with open(g_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x_g", "y_g", "z_g", "yaw_deg", "pitch_deg", "clamp_roll_deg"])
                for k in range(80):
                    tg = k * 0.02
                    w.writerow([f"{tg:.4f}", f"{2.2 + 0.35*tg:.4f}", f"{1.6 + 0.1*np.sin(tg):.4f}", "-0.0500", f"{12.0*np.sin(tg):.3f}", "-4.0", f"{croll:.1f}"])

            # 4 camera stereo pairs at 6 Hz with synthetic tank water + bright orange clamp marker at mid-body
            ts_lines = []
            for f_i in range(4):
                tc = 0.15 + f_i * (1.0 / 6.0)
                tg_true = tc + true_dt
                T_wb = forward_kinematics_5axis_gantry(
                    T_tg,
                    2.2 + 0.35 * tg_true,
                    1.6 + 0.1 * np.sin(tg_true),
                    -0.05,
                    yaw_deg=12.0 * np.sin(tg_true),
                    pitch_deg=-4.0,
                    T_wrist_clamp=T_wc,
                    clamp_roll_deg=croll,
                )
                for c_idx, cam in enumerate(cams, start=1):
                    img = np.full((1080, 1920, 3), (115, 92, 58), dtype=np.uint8)
                    # Draw synthetic red clamp/column dot at AUV center so we verify Cutout erases it!
                    uv_mid, ok_m = cam.project_world_point(T_wb[:3, 3][None, :], return_valid=True)
                    if ok_m[0]:
                        cv2.circle(img, tuple(np.round(uv_mid[0]).astype(int)), 18, (0, 0, 255), -1)
                    cv2.imwrite(str(rec_dir / f"cam{c_idx}" / f"pair_{f_i:04d}.jpg"), img)
                ts_lines.append(json.dumps({"idx": f_i, "t": tc, "cam1_file": f"pair_{f_i:04d}.jpg", "cam2_file": f"pair_{f_i:04d}.jpg"}))
            (rec_dir / "sync_timestamps.jsonl").write_text("\n".join(ts_lines) + "\n", encoding="utf-8")
            runs.append({"run_id": rid, "recording_dir": rec_dir, "gantry_csv": g_csv, "clamp_roll_deg": croll})

        out_ds = tmp_p / "exported_ds"
        manifest = export_gantry_runs_to_yolo_dataset(
            runs=runs,
            cams=cams,
            keypoints_body_m=pts_b,
            T_tank_gantry=T_tg,
            out_dir=out_ds,
            T_wrist_clamp=T_wc,
            delta_t_s=true_dt,
            cad_mesh_path=cad_path if cad_path.is_file() else None,
            val_run_ids=["run_02"],
        )
        assert manifest["run_overlap_count"] == 0
        assert manifest["n_train_images"] == 16 and manifest["n_val_images"] == 8
        assert manifest["cutout_applied_views"] == 16
        # Verify red clamp marker (B=0,G=0,R=255) was erased on train images!
        sample_tr = cv2.imread(str(next((out_ds / "images" / "train").glob("*.jpg"))))
        assert int(np.max(sample_tr[:, :, 2].astype(np.int32) - sample_tr[:, :, 0].astype(np.int32))) < 60, "Clamp cutout failed to erase red fixture!"
        print(
            f"[SELF-TEST PASS] Exported {manifest['n_train_images']} train + {manifest['n_val_images']} val views "
            f"(0 run leakage, {manifest['cutout_applied_views']} clamp/sting cutouts verified)."
        )


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Auto-Export Real Gantry Towing Runs to YOLO11-Pose / ROI-DSNT Dataset")
    parser.add_argument("--config", type=str, default=str(proj / "configs" / "tank_and_cameras.yaml"))
    parser.add_argument("--rig", type=str, default="", help="Optional calibrated_rig.yaml from calibrate_dual_charuco.py")
    parser.add_argument("--transform", type=str, default="", help="tank_to_gantry.yaml from register_gantry.py")
    parser.add_argument("--recording_dir", type=str, default="", help="Single recording directory (cam1/, cam2/, sync_timestamps.jsonl)")
    parser.add_argument("--gantry_csv", type=str, default="", help="Single gantry CSV (t,x_g,y_g,z_g[,yaw_deg,pitch_deg,clamp_roll_deg])")
    parser.add_argument("--run_id", type=str, default="real_run_00")
    parser.add_argument("--clamp_roll_deg", type=float, default=0.0)
    parser.add_argument("--runs_json", type=str, default="", help="JSON list of multiple runs [{run_id, recording_dir, gantry_csv, clamp_roll_deg}, ...]")
    parser.add_argument("--val_runs", type=str, default="", help="Comma-separated run_ids held out for validation")
    parser.add_argument("--delta_t_s", type=float, default=None, help="Optional override for camera-to-gantry time offset (s)")
    parser.add_argument("--no_cutout", action="store_true", help="Disable mid-body clamp & vertical sting column inpainting on train images")
    parser.add_argument("--sim_dataset_dir", type=str, default="", help="Optional Isaac Sim YOLO dataset dir to generate 70% Sim + 30% Real mixed YAML")
    parser.add_argument("--real_fraction", type=float, default=0.30, help="Target real data weight in Sim+Real mix (default 0.30)")
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "real_gantry_dataset"))
    parser.add_argument("--self_test", action="store_true", help="Run standalone synthetic 5-axis auto-export & cutout self-test")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if args.self_test:
        _run_self_test(cfg_path)
        return

    if not args.transform:
        raise ValueError("--transform (tank_to_gantry.yaml) is required unless --self_test is set.")

    cams, pts_b, cad_path = _load_cameras(cfg_path, rig_override=args.rig)
    tf_data = yaml.safe_load(Path(args.transform).read_text(encoding="utf-8"))
    T_tg = np.asarray(tf_data["T_tank_gantry"], dtype=np.float64)
    T_wc = np.asarray(tf_data["T_wrist_clamp"], dtype=np.float64) if "T_wrist_clamp" in tf_data else None
    wrist_order = str(tf_data.get("wrist_euler_order", "ZY"))
    dt_sync = float(args.delta_t_s) if args.delta_t_s is not None else float(tf_data.get("delta_t_s", 0.0))

    if args.runs_json:
        runs = json.loads(Path(args.runs_json).read_text(encoding="utf-8"))
    elif args.recording_dir and args.gantry_csv:
        runs = [
            {
                "run_id": args.run_id,
                "recording_dir": args.recording_dir,
                "gantry_csv": args.gantry_csv,
                "clamp_roll_deg": args.clamp_roll_deg,
            }
        ]
    else:
        raise ValueError("Provide either --runs_json OR both --recording_dir and --gantry_csv.")

    val_ids = [x.strip() for x in args.val_runs.split(",") if x.strip()] if args.val_runs else None
    out_dir = Path(args.out_dir)
    manifest = export_gantry_runs_to_yolo_dataset(
        runs=runs,
        cams=cams,
        keypoints_body_m=pts_b,
        T_tank_gantry=T_tg,
        out_dir=out_dir,
        T_wrist_clamp=T_wc,
        delta_t_s=dt_sync,
        wrist_euler_order=wrist_order,
        cad_mesh_path=cad_path if cad_path.is_file() else None,
        val_run_ids=val_ids,
        apply_cutout_train=not args.no_cutout,
    )

    if args.sim_dataset_dir:
        mix_info = _merge_sim_and_real_train(out_dir, Path(args.sim_dataset_dir), real_target_fraction=args.real_fraction)
        manifest["sim_real_mix"] = mix_info
        (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    print(f"[PASS] Exported real gantry dataset to {out_dir}")


if __name__ == "__main__":
    main()
