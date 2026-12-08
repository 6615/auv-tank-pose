#!/usr/bin/env python3
"""
Gantry-to-Tank Rigid & 5-Axis Wrist Hand-Eye Registration CLI (WP8.2 + Westlake i4-FSI 5-Axis Extension).

Supports two modes (`--mode auto|3axis|5axis`):
  - `3axis`: Kabsch SVD rigid registration `T_tank_gantry` from `(x_g, y_g, z_g)` <-> `(x_t, y_t, z_t)`
  - `5axis`: Joint 12-DoF hand-eye calibration solving BOTH `T_tank_gantry` and `T_wrist_clamp`
             (2-axis Yaw/Pitch underwater servo wrist + 6-axis F/T sensor + 26.5 cm mid-body clamp lever arm)
             plus optional sub-millisecond camera-to-gantry transport delay `delta_t_s`!
  - `--self_test_5axis`: Standalone synthetic 18-station 5-axis hand-eye + 95 ms RTSP time-sync self-test.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from auv_tank_pose.gantry import (
    calibrate_5axis_gantry_hand_eye,
    estimate_gantry_time_offset,
    forward_kinematics_5axis_gantry,
    register_gantry_kabsch,
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _row_to_pose(r: Dict[str, str]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if all(k in r for k in ("x_t", "y_t", "z_t")):
        T[:3, 3] = [float(r["x_t"]), float(r["y_t"]), float(r["z_t"])]
    else:
        T[:3, 3] = [float(r["x"]), float(r["y"]), float(r["z"])]

    if all(k in r and str(r[k]).strip() != "" for k in ("qx", "qy", "qz", "qw")):
        q = np.array([float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])], dtype=np.float64)
        T[:3, :3] = Rotation.from_quat(q).as_matrix()
    elif all(k in r and str(r[k]).strip() != "" for k in ("roll_t", "pitch_t", "yaw_t")):
        T[:3, :3] = Rotation.from_euler("xyz", [float(r["roll_t"]), float(r["pitch_t"]), float(r["yaw_t"])], degrees=True).as_matrix()
    return T


def _median_se3(poses: List[np.ndarray]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.median(np.array([P[:3, 3] for P in poses]), axis=0)
    quats = np.array([Rotation.from_matrix(P[:3, :3]).as_quat() for P in poses], dtype=np.float64)
    # Align quaternion hemisphere to first sample before averaging
    for i in range(1, len(quats)):
        if float(np.dot(quats[0], quats[i])) < 0.0:
            quats[i] = -quats[i]
    q_mean = np.median(quats, axis=0)
    q_mean /= max(float(np.linalg.norm(q_mean)), 1e-12)
    T[:3, :3] = Rotation.from_quat(q_mean).as_matrix()
    return T


def _run_self_test_5axis(out_path: Path) -> None:
    rng = np.random.default_rng(20261208)
    T_tg_gt = np.eye(4, dtype=np.float64)
    T_tg_gt[:3, :3] = Rotation.from_euler("xyz", [1.2, -1.6, 179.1], degrees=True).as_matrix()
    T_tg_gt[:3, 3] = np.array([5.35, 3.55, 0.92], dtype=np.float64)

    T_wc_gt = np.eye(4, dtype=np.float64)
    T_wc_gt[:3, :3] = Rotation.from_euler("xyz", [0.4, -2.5, 1.8], degrees=True).as_matrix()
    T_wc_gt[:3, 3] = np.array([0.045, -0.012, -0.340], dtype=np.float64)  # 34 cm vertical wrist+F/T+clamp lever arm

    pts_g, yaws, pitches, rolls, T_obs = [], [], [], [], []
    for i in range(18):
        xg = float(rng.uniform(0.6, 4.6))
        yg = float(rng.uniform(0.5, 3.0))
        zg = float(rng.uniform(-0.65, -0.15))
        yw = float(rng.uniform(-35.0, 35.0))
        pt = float(rng.uniform(-18.0, 18.0))
        rl = float((i % 3 - 1) * 15.0)
        T_clean = forward_kinematics_5axis_gantry(T_tg_gt, xg, yg, zg, yaw_deg=yw, pitch_deg=pt, T_wrist_clamp=T_wc_gt, clamp_roll_deg=rl)
        T_noisy = T_clean.copy()
        T_noisy[:3, 3] += rng.normal(0.0, 0.0008, size=3)
        T_noisy[:3, :3] = T_noisy[:3, :3] @ Rotation.from_rotvec(np.radians(rng.normal(0.0, 0.12, size=3))).as_matrix()
        pts_g.append([xg, yg, zg])
        yaws.append(yw)
        pitches.append(pt)
        rolls.append(rl)
        T_obs.append(T_noisy)

    res = calibrate_5axis_gantry_hand_eye(pts_g, yaws, pitches, T_obs, clamp_roll_deg=rolls)
    assert res["five_axis_hand_eye_calibrated"] is True, f"Self-test failed gate: {res}"
    lever_err_mm = float(np.linalg.norm(res["T_wrist_clamp"][:3, 3] - T_wc_gt[:3, 3]) * 1000.0)
    assert lever_err_mm < 2.0, f"Expected wrist lever-arm error < 2.0 mm, got {lever_err_mm:.3f} mm"

    # Also test sub-frame RTSP transport delay recovery (true lag = +0.095 s)
    true_dt = 0.095
    t_g = np.linspace(0.0, 6.0, 241)
    g_rows = []
    for t in t_g:
        xg = 1.0 + 1.4 * (0.5 - 0.5 * np.cos(np.pi * np.clip(t / 4.5, 0.0, 1.0)))
        yg = 1.6 + 0.35 * np.sin(1.2 * t)
        zg = -0.40
        yw = 18.0 * np.sin(1.1 * t)
        pt = -8.0 * np.cos(0.9 * t)
        g_rows.append({"t": float(t), "x_g": float(xg), "y_g": float(yg), "z_g": float(zg), "yaw_deg": float(yw), "pitch_deg": float(pt)})

    t_cam = np.linspace(0.3, 5.2, 36)
    cam_pts = []
    for tc in t_cam:
        tg_true = tc + true_dt
        xg = 1.0 + 1.4 * (0.5 - 0.5 * np.cos(np.pi * np.clip(tg_true / 4.5, 0.0, 1.0)))
        yg = 1.6 + 0.35 * np.sin(1.2 * tg_true)
        zg = -0.40
        yw = 18.0 * np.sin(1.1 * tg_true)
        pt = -8.0 * np.cos(0.9 * tg_true)
        Tw = forward_kinematics_5axis_gantry(T_tg_gt, xg, yg, zg, yaw_deg=yw, pitch_deg=pt, T_wrist_clamp=T_wc_gt)
        cam_pts.append(Tw[:3, 3] + rng.normal(0.0, 0.0015, size=3))

    sync = estimate_gantry_time_offset(t_cam, np.asarray(cam_pts), g_rows, res["T_tank_gantry"], T_wrist_clamp=res["T_wrist_clamp"])
    dt_err_ms = abs(sync["delta_t_s"] - true_dt) * 1000.0
    assert dt_err_ms < 3.0, f"Expected time-sync error < 3.0 ms, got {dt_err_ms:.3f} ms"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "self_test": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tank_to_gantry_transform_calibrated": True,
        "five_axis_hand_eye_calibrated": True,
        "wrist_euler_order": res["wrist_euler_order"],
        "T_tank_gantry": res["T_tank_gantry"].tolist(),
        "T_wrist_clamp": res["T_wrist_clamp"].tolist(),
        "lever_arm_error_mm": round(lever_err_mm, 3),
        "rms_mm": res["rms_mm"],
        "rot_rms_deg": res["rot_rms_deg"],
        "delta_t_s": sync["delta_t_s"],
        "delta_t_err_ms": round(dt_err_ms, 3),
    }
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(
        f"[SELF-TEST PASS] 5-Axis Hand-Eye RMS={res['rms_mm']:.3f} mm / {res['rot_rms_deg']:.3f} deg | "
        f"Lever-arm err={lever_err_mm:.3f} mm | Time-sync dt={sync['delta_t_ms']:.2f} ms (err={dt_err_ms:.2f} ms)"
    )


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Register 3-Axis or 5-Axis Gantry Coordinates to Tank World Frame")
    parser.add_argument("--mode", choices=["auto", "3axis", "5axis"], default="auto")
    parser.add_argument("--wrist_euler_order", choices=["ZY", "YZ"], default="ZY")
    parser.add_argument("--stations_csv", type=str, default="", help="CSV with station,x_g,y_g,z_g[,yaw_deg,pitch_deg,clamp_roll_deg],x_t,y_t,z_t[,qx,qy,qz,qw]")
    parser.add_argument("--gantry_csv", type=str, default="", help="CSV with station,x_g,y_g,z_g[,yaw_deg,pitch_deg,clamp_roll_deg]")
    parser.add_argument("--poses_csv", type=str, default="", help="poses.csv with station column (uses unambiguous AprilTag medians)")
    parser.add_argument("--sync_gantry_csv", type=str, default="", help="Optional dynamic gantry CSV (t,x_g,y_g,z_g,...) to calibrate RTSP delta_t_s")
    parser.add_argument("--sync_poses_csv", type=str, default="", help="Optional dynamic poses.csv (t,x,y,z,...) paired with --sync_gantry_csv")
    parser.add_argument("--no_scale_check", action="store_true", help="Disable optional Umeyama encoder scale check (3-axis)")
    parser.add_argument("--max_rms_mm", type=float, default=3.0)
    parser.add_argument("--max_rot_rms_deg", type=float, default=0.50)
    parser.add_argument("--self_test_5axis", action="store_true", help="Run synthetic 5-axis wrist hand-eye & time-sync self-test")
    parser.add_argument("--out", type=str, default=str(proj / "outputs" / "register_gantry" / "tank_to_gantry.yaml"))
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.self_test_5axis:
        _run_self_test_5axis(out_path)
        return

    station_names: List[str] = []
    gantry_pts: List[List[float]] = []
    yaws: List[float] = []
    pitches: List[float] = []
    rolls: List[float] = []
    T_tank_obs: List[np.ndarray] = []
    has_wrist_cols = False
    has_rot_obs = False

    if args.stations_csv:
        rows = _read_csv(Path(args.stations_csv))
        if rows:
            has_wrist_cols = any(k in rows[0] for k in ("yaw_deg", "pitch_deg"))
            has_rot_obs = all(k in rows[0] for k in ("qx", "qy", "qz", "qw")) or all(k in rows[0] for k in ("roll_t", "pitch_t", "yaw_t"))
        for row in rows:
            station_names.append(row.get("station", str(len(station_names))))
            gantry_pts.append([float(row["x_g"]), float(row["y_g"]), float(row["z_g"])])
            yaws.append(float(row.get("yaw_deg", 0.0) or 0.0))
            pitches.append(float(row.get("pitch_deg", 0.0) or 0.0))
            rolls.append(float(row.get("clamp_roll_deg", 0.0) or 0.0))
            T_tank_obs.append(_row_to_pose(row))
    elif args.gantry_csv and args.poses_csv:
        g_rows = _read_csv(Path(args.gantry_csv))
        if g_rows:
            has_wrist_cols = any(k in g_rows[0] for k in ("yaw_deg", "pitch_deg"))
        g_map = {r["station"]: r for r in g_rows}
        by_st: Dict[str, List[np.ndarray]] = {}
        p_rows = _read_csv(Path(args.poses_csv))
        if p_rows:
            has_rot_obs = all(k in p_rows[0] for k in ("qx", "qy", "qz", "qw"))
        for r in p_rows:
            if str(r.get("method", "apriltag")) != "apriltag":
                continue
            if str(r.get("success", "")).lower() not in ("true", "1"):
                continue
            if str(r.get("ambiguous", "")).lower() in ("true", "1"):
                continue
            st = r.get("station", "")
            if st in g_map:
                by_st.setdefault(st, []).append(_row_to_pose(r))
        for st, pose_list in sorted(by_st.items()):
            gr = g_map[st]
            station_names.append(st)
            gantry_pts.append([float(gr["x_g"]), float(gr["y_g"]), float(gr["z_g"])])
            yaws.append(float(gr.get("yaw_deg", 0.0) or 0.0))
            pitches.append(float(gr.get("pitch_deg", 0.0) or 0.0))
            rolls.append(float(gr.get("clamp_roll_deg", 0.0) or 0.0))
            T_tank_obs.append(_median_se3(pose_list))
    else:
        raise ValueError("Provide either --stations_csv OR both --gantry_csv and --poses_csv (or --self_test_5axis).")

    use_5axis = (args.mode == "5axis") or (args.mode == "auto" and has_wrist_cols and has_rot_obs)
    payload: Dict[str, Any] = {"timestamp_utc": datetime.now(timezone.utc).isoformat()}

    if use_5axis:
        res = calibrate_5axis_gantry_hand_eye(
            np.asarray(gantry_pts, dtype=np.float64),
            yaws,
            pitches,
            T_tank_obs,
            clamp_roll_deg=rolls,
            wrist_euler_order=args.wrist_euler_order,
            max_pos_rms_mm=args.max_rms_mm,
            max_rot_rms_deg=args.max_rot_rms_deg,
        )
        T_tg_out = res["T_tank_gantry"]
        T_wc_out = res["T_wrist_clamp"]
        payload.update(
            {
                "mode": "5axis_hand_eye",
                "wrist_euler_order": res["wrist_euler_order"],
                "tank_to_gantry_transform_calibrated": res["tank_to_gantry_transform_calibrated"],
                "five_axis_hand_eye_calibrated": res["five_axis_hand_eye_calibrated"],
                "T_tank_gantry": T_tg_out.tolist(),
                "T_wrist_clamp": T_wc_out.tolist(),
                "lever_arm_wrist_to_body_m": res["lever_arm_wrist_to_body_m"],
                "n_stations": res["n_stations"],
                "is_non_coplanar": res["is_non_coplanar"],
                "wrist_lever_arm_observable": res["wrist_lever_arm_observable"],
                "yaw_span_deg": res["yaw_span_deg"],
                "pitch_span_deg": res["pitch_span_deg"],
                "rms_mm": res["rms_mm"],
                "max_residual_mm": res["max_residual_mm"],
                "rot_rms_deg": res["rot_rms_deg"],
                "max_rot_residual_deg": res["max_rot_residual_deg"],
                "stations": [
                    {"station": name, "residual_mm": rm, "rot_residual_deg": rdeg}
                    for name, rm, rdeg in zip(station_names, res["per_station_residual_mm"], res["per_station_rot_residual_deg"])
                ],
            }
        )
    else:
        tank_pts = [T[:3, 3].tolist() for T in T_tank_obs]
        res = register_gantry_kabsch(
            np.asarray(gantry_pts, dtype=np.float64),
            np.asarray(tank_pts, dtype=np.float64),
            check_scale=not args.no_scale_check,
            max_rms_mm=args.max_rms_mm,
        )
        T_tg_out = res["T_tank_gantry"]
        T_wc_out = None
        payload.update(
            {
                "mode": "3axis_kabsch",
                "tank_to_gantry_transform_calibrated": res["tank_to_gantry_transform_calibrated"],
                "T_tank_gantry": T_tg_out.tolist(),
                "n_stations": res["n_stations"],
                "is_non_coplanar": res["is_non_coplanar"],
                "smallest_singular_value_m": res["smallest_singular_value_m"],
                "rms_mm": res["rms_mm"],
                "max_residual_mm": res["max_residual_mm"],
                "estimated_scale": res["estimated_scale"],
                "similarity_rms_mm": res["similarity_rms_mm"],
                "stations": [{"station": name, "residual_mm": rm} for name, rm in zip(station_names, res["per_station_residual_mm"])],
            }
        )

    if args.sync_gantry_csv and args.sync_poses_csv:
        sg_rows = _read_csv(Path(args.sync_gantry_csv))
        sp_rows = [
            r
            for r in _read_csv(Path(args.sync_poses_csv))
            if str(r.get("success", "")).lower() in ("true", "1") and "t" in r and str(r["t"]).strip() != ""
        ]
        cam_t = [float(r["t"]) for r in sp_rows]
        cam_p = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in sp_rows], dtype=np.float64)
        sync_res = estimate_gantry_time_offset(
            cam_t,
            cam_p,
            sg_rows,
            T_tg_out,
            T_wrist_clamp=T_wc_out,
            wrist_euler_order=args.wrist_euler_order,
        )
        payload["delta_t_s"] = sync_res["delta_t_s"]
        payload["time_sync"] = sync_res

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    status = "PASS" if payload["tank_to_gantry_transform_calibrated"] else "FAIL_GATE"
    print(f"[{status}] Gantry registration ({payload['mode']}): N={payload['n_stations']} | RMS={payload['rms_mm']:.3f} mm -> {out_path}")


if __name__ == "__main__":
    main()
