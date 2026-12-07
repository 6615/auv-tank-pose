#!/usr/bin/env python3
"""
Gantry-to-Tank Rigid Registration CLI (Kabsch SVD + Scale Diagnostic, WP8.2).

Accepts either:
  1) A single CSV (`--stations_csv`) containing `station,x_g,y_g,z_g,x_t,y_t,z_t`, OR
  2) `--gantry_csv` (`station,x_g,y_g,z_g`) + `--poses_csv` (from `run_pose_on_recording.py`,
     containing a `station` column), automatically taking the median of unambiguous AprilTag poses
     at each static station!

Pass gate: >= 8 non-coplanar stations spanning the workspace with RMS <= 3.0 mm -> sets
`tank_to_gantry_transform_calibrated: true`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import numpy as np
import yaml

from auv_tank_pose.gantry import register_gantry_kabsch


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Register Gantry Coordinates to Tank World Frame (WP8.2)")
    parser.add_argument("--stations_csv", type=str, default="", help="CSV with columns station,x_g,y_g,z_g,x_t,y_t,z_t")
    parser.add_argument("--gantry_csv", type=str, default="", help="CSV with columns station,x_g,y_g,z_g")
    parser.add_argument("--poses_csv", type=str, default="", help="poses.csv with station column (uses unambiguous AprilTag medians)")
    parser.add_argument("--no_scale_check", action="store_true", help="Disable optional Umeyama encoder scale check")
    parser.add_argument("--max_rms_mm", type=float, default=3.0)
    parser.add_argument("--out", type=str, default=str(proj / "outputs" / "register_gantry" / "tank_to_gantry.yaml"))
    args = parser.parse_args()

    station_names: List[str] = []
    gantry_pts: List[List[float]] = []
    tank_pts: List[List[float]] = []

    if args.stations_csv:
        for row in _read_csv(Path(args.stations_csv)):
            station_names.append(row.get("station", str(len(station_names))))
            gantry_pts.append([float(row["x_g"]), float(row["y_g"]), float(row["z_g"])])
            tank_pts.append([float(row["x_t"]), float(row["y_t"]), float(row["z_t"])])
    elif args.gantry_csv and args.poses_csv:
        g_map = {r["station"]: [float(r["x_g"]), float(r["y_g"]), float(r["z_g"])] for r in _read_csv(Path(args.gantry_csv))}
        by_st: Dict[str, List[List[float]]] = {}
        for r in _read_csv(Path(args.poses_csv)):
            if str(r.get("method", "apriltag")) != "apriltag":
                continue
            if str(r.get("success", "")).lower() not in ("true", "1"):
                continue
            if str(r.get("ambiguous", "")).lower() in ("true", "1"):
                continue
            st = r.get("station", "")
            if st in g_map:
                by_st.setdefault(st, []).append([float(r["x"]), float(r["y"]), float(r["z"])])
        for st, pts in sorted(by_st.items()):
            station_names.append(st)
            gantry_pts.append(g_map[st])
            tank_pts.append(np.median(np.asarray(pts, dtype=np.float64), axis=0).tolist())
    else:
        raise ValueError("Provide either --stations_csv OR both --gantry_csv and --poses_csv.")

    res = register_gantry_kabsch(
        np.asarray(gantry_pts, dtype=np.float64),
        np.asarray(tank_pts, dtype=np.float64),
        check_scale=not args.no_scale_check,
        max_rms_mm=args.max_rms_mm,
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tank_to_gantry_transform_calibrated": res["tank_to_gantry_transform_calibrated"],
        "T_tank_gantry": res["T_tank_gantry"].tolist(),
        "n_stations": res["n_stations"],
        "is_non_coplanar": res["is_non_coplanar"],
        "smallest_singular_value_m": res["smallest_singular_value_m"],
        "rms_mm": res["rms_mm"],
        "max_residual_mm": res["max_residual_mm"],
        "estimated_scale": res["estimated_scale"],
        "similarity_rms_mm": res["similarity_rms_mm"],
        "stations": [
            {"station": name, "residual_mm": err}
            for name, err in zip(station_names, res["per_station_residual_mm"])
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    status = "PASS" if res["tank_to_gantry_transform_calibrated"] else "WARN/FAIL_GATE"
    print(
        f"[{status}] Registered {res['n_stations']} stations | RMS = {res['rms_mm']:.3f} mm "
        f"(max = {res['max_residual_mm']:.3f} mm, non_coplanar={res['is_non_coplanar']}, "
        f"scale={res['estimated_scale']}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
