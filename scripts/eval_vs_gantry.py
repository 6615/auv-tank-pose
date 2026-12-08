#!/usr/bin/env python3
"""
Evaluate Markerless & AprilTag Poses Against 3-Axis or 5-Axis Gantry Truth (WP8.2+).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import yaml

from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.gantry import evaluate_poses_vs_gantry


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate Vision/AprilTag Poses vs 3-Axis or 5-Axis Gantry Truth (WP8.2+)")
    parser.add_argument("--poses_csv", type=str, required=True, help="poses.csv from run_pose_on_recording.py")
    parser.add_argument("--gantry_csv", type=str, required=True, help="Gantry readings CSV with (idx or t),x_g,y_g,z_g[,yaw_deg,pitch_deg,clamp_roll_deg]")
    parser.add_argument("--transform", type=str, required=True, help="YAML from register_gantry.py containing T_tank_gantry (and optional T_wrist_clamp)")
    parser.add_argument("--inclinometer_roll_deg", type=float, default=None, help="Fixed-sting inclinometer roll truth (deg, 3-axis mode)")
    parser.add_argument("--inclinometer_pitch_deg", type=float, default=None, help="Fixed-sting inclinometer pitch truth (deg, 3-axis mode)")
    parser.add_argument("--clamp_roll_deg", type=float, default=0.0, help="Default manual clamp roll indexing angle (deg, 5-axis mode)")
    parser.add_argument("--delta_t_s", type=float, default=None, help="Optional override for t_gantry = t_cam + delta_t_s")
    parser.add_argument("--max_time_diff_s", type=float, default=0.10)
    parser.add_argument("--out", type=str, default=str(proj / "outputs" / "eval_vs_gantry" / "gantry_eval.json"))
    args = parser.parse_args()

    tf_data = yaml.safe_load(Path(args.transform).read_text(encoding="utf-8"))
    if not tf_data.get("tank_to_gantry_transform_calibrated", False):
        print("[WARNING] Input transform has tank_to_gantry_transform_calibrated=False (failed calibration gate)!")
    T_tg = np.asarray(tf_data["T_tank_gantry"], dtype=np.float64)
    T_wc = np.asarray(tf_data["T_wrist_clamp"], dtype=np.float64) if "T_wrist_clamp" in tf_data else None
    wrist_order = str(tf_data.get("wrist_euler_order", "ZY"))
    dt_sync = float(args.delta_t_s) if args.delta_t_s is not None else float(tf_data.get("delta_t_s", 0.0))

    with open(args.poses_csv, "r", encoding="utf-8", newline="") as f:
        pose_rows = list(csv.DictReader(f))
    with open(args.gantry_csv, "r", encoding="utf-8", newline="") as f:
        gantry_rows = list(csv.DictReader(f))

    summary = evaluate_poses_vs_gantry(
        pose_rows,
        gantry_rows,
        T_tg,
        inclinometer_roll_deg=args.inclinometer_roll_deg,
        inclinometer_pitch_deg=args.inclinometer_pitch_deg,
        max_time_diff_s=args.max_time_diff_s,
        T_wrist_clamp=T_wc,
        default_clamp_roll_deg=args.clamp_roll_deg,
        delta_t_s=dt_sync,
        wrist_euler_order=wrist_order,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(collect_runtime_metadata({"script": "eval_vs_gantry", "delta_t_s": dt_sync}), indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"[PASS] Saved gantry evaluation report to {out_path}")


if __name__ == "__main__":
    main()
