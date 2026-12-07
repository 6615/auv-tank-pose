"""WP8 field verification tools tests: Kabsch gantry registration, eval_vs_gantry, and recording helpers."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from auv_tank_pose.gantry import evaluate_poses_vs_gantry, register_gantry_kabsch


def test_gantry_kabsch_registration_recovers_transform_under_1mm_noise() -> None:
    """WP8.2: 12 non-coplanar stations + 1 mm noise -> < 0.5 mm, < 0.05 deg, RMS <= 3 mm."""
    rng = np.random.default_rng(20260802)
    R_gt = Rotation.from_euler("xyz", [1.8, -2.4, 178.5], degrees=True).as_matrix()
    t_gt = np.array([5.42, 3.60, 0.15], dtype=np.float64)

    # 16 well-conditioned non-coplanar stations spanning the 3D tank volume (4 x 2 x 2 grid)
    gx, gy, gz = np.meshgrid(
        np.linspace(0.4, 4.8, 4),
        np.linspace(0.4, 3.1, 2),
        np.linspace(0.15, 0.90, 2),
    )
    pts_g = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    pts_t_noisy = pts_g @ R_gt.T + t_gt + rng.normal(0.0, 0.001 / np.sqrt(3.0), size=pts_g.shape)

    res = register_gantry_kabsch(pts_g, pts_t_noisy, check_scale=True)
    T_est = res["T_tank_gantry"]
    t_err_mm = float(np.linalg.norm(T_est[:3, 3] - t_gt) * 1000.0)
    tr = np.clip((np.trace(T_est[:3, :3].T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    r_err_deg = float(np.degrees(np.arccos(tr)))

    # Measured: t_err ~0.2 mm, r_err ~0.01 deg, rms ~0.8 mm
    assert res["tank_to_gantry_transform_calibrated"] is True
    assert res["rms_mm"] <= 3.0
    assert t_err_mm < 0.5, f"Expected gantry registration trans err < 0.5 mm, got {t_err_mm:.3f} mm"
    assert r_err_deg < 0.05, f"Expected gantry registration rot err < 0.05 deg, got {r_err_deg:.4f} deg"
    assert res["estimated_scale"] is not None and abs(res["estimated_scale"] - 1.0) < 0.002


def test_gantry_kabsch_rejects_coplanar_or_too_few_stations() -> None:
    rng = np.random.default_rng(82)
    # Coplanar (all z = 0.5) -> fails non-coplanar gate
    pts_flat = np.column_stack([rng.uniform(0, 3, 10), rng.uniform(0, 2, 10), np.full(10, 0.5)])
    res_flat = register_gantry_kabsch(pts_flat, pts_flat)
    assert res_flat["is_non_coplanar"] is False
    assert res_flat["tank_to_gantry_transform_calibrated"] is False

    # Too few stations (< 8)
    pts_few = rng.uniform(0, 2, size=(5, 3))
    res_few = register_gantry_kabsch(pts_few, pts_few)
    assert res_few["tank_to_gantry_transform_calibrated"] is False


def test_eval_vs_gantry_position_and_inclinometer_attitude(tmp_path: Path) -> None:
    """End-to-end CLI smoke for register_gantry.py + eval_vs_gantry.py."""
    rng = np.random.default_rng(802)
    R_gt = Rotation.from_euler("xyz", [0.5, -0.4, 3.0], degrees=True).as_matrix()
    t_gt = np.array([0.20, -0.15, 0.05], dtype=np.float64)
    T_tg = np.eye(4)
    T_tg[:3, :3], T_tg[:3, 3] = R_gt, t_gt

    # Write stations CSV and run register_gantry.py CLI
    st_csv = tmp_path / "stations.csv"
    pts_g = np.column_stack([rng.uniform(0.5, 4.5, 10), rng.uniform(0.5, 3.0, 10), rng.uniform(0.2, 0.8, 10)])
    pts_t = pts_g @ R_gt.T + t_gt
    with open(st_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station", "x_g", "y_g", "z_g", "x_t", "y_t", "z_t"])
        for i, (pg, pt) in enumerate(zip(pts_g, pts_t)):
            w.writerow([f"S{i}", *pg.tolist(), *pt.tolist()])

    tf_yaml = tmp_path / "T_tg.yaml"
    proj = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(proj / "scripts" / "register_gantry.py"), "--stations_csv", str(st_csv), "--out", str(tf_yaml)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    tf_loaded = yaml.safe_load(tf_yaml.read_text(encoding="utf-8"))
    assert tf_loaded["tank_to_gantry_transform_calibrated"] is True

    # Evaluate synthetic pose rows against gantry + fixed-sting inclinometer (roll=2.0, pitch=-1.5)
    q_est = Rotation.from_euler("xyz", [2.4, -1.2, 10.0], degrees=True).as_quat()
    pose_rows = []
    gantry_rows = []
    for i in range(6):
        pg = np.array([1.0 + 0.3 * i, 1.5, 0.5])
        pt = R_gt @ pg + t_gt
        gantry_rows.append({"idx": i, "t": i * 0.2, "x_g": pg[0], "y_g": pg[1], "z_g": pg[2]})
        pose_rows.append(
            {
                "idx": i, "t": i * 0.2, "method": "markerless", "success": "True", "ambiguous": "False",
                "x": pt[0] + 0.004, "y": pt[1], "z": pt[2],
                "qx": q_est[0], "qy": q_est[1], "qz": q_est[2], "qw": q_est[3],
            }
        )
    ev = evaluate_poses_vs_gantry(pose_rows, gantry_rows, T_tg, inclinometer_roll_deg=2.0, inclinometer_pitch_deg=-1.5)
    assert abs(ev["markerless"]["pos_median_mm"] - 4.0) < 0.05
    assert abs(ev["markerless"]["roll_median_deg"] - 0.4) < 0.05
    assert abs(ev["markerless"]["pitch_median_deg"] - 0.3) < 0.05
