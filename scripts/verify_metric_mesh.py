#!/usr/bin/env python3
"""
Verify `REMUS_metric_outer.obj` Geometry & Keypoint Surface Snapping Against Config (WP3.5).

Checks:
  - Hull length = 0.778428 m (± 0.5 mm)
  - Hull main-cylinder diameter = 0.11457 m (± 1.0 mm)
  - Enclosed volume = 6.736042 L (± 0.05 L)
  - Max distance from all 7 configured body keypoints to mesh surface < 0.05 mm
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import trimesh

from auv_tank_pose.config import load_config, resolve_config_path


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Verify REMUS metric mesh dimensions and keypoint residual (WP3)")
    parser.add_argument("--config", type=str, default=str(proj / "configs" / "tank_and_cameras.yaml"))
    parser.add_argument("--mesh", type=str, default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    mesh_path = Path(args.mesh) if args.mesh else resolve_config_path(args.config, cfg["torpedo_auv"]["cad_mesh_path"])
    mesh = trimesh.load_mesh(str(mesh_path))

    extents = mesh.extents  # [X length, Y fin span, Z height]
    length_m = float(extents[0])
    # Measure main cylinder diameter over central section |x| <= 0.15 m
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    mid = verts[np.abs(verts[:, 0]) <= 0.15]
    diam_m = float(2.0 * np.median(np.hypot(mid[:, 1], mid[:, 2]))) if len(mid) else float("nan")
    vol_l = float(abs(mesh.volume) * 1000.0)

    kpts = np.asarray(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)
    _, dists, _ = trimesh.proximity.closest_point(mesh, kpts)
    max_kpt_mm = float(np.max(dists) * 1000.0)

    exp_len = float(cfg["torpedo_auv"]["hull_length_m"])
    exp_diam = float(cfg["torpedo_auv"]["hull_diameter_m"])
    exp_vol = float(cfg["torpedo_auv"]["outer_displaced_volume_l"])

    print(f"Mesh: {mesh_path}")
    print(f"  Length:   {length_m:.6f} m (config {exp_len:.6f} m, diff {(length_m - exp_len)*1000:+.3f} mm)")
    print(f"  Diameter: {diam_m:.6f} m (config {exp_diam:.6f} m, diff {(diam_m - exp_diam)*1000:+.3f} mm)")
    print(f"  Volume:   {vol_l:.6f} L (config {exp_vol:.6f} L, diff {vol_l - exp_vol:+.4f} L)")
    print(f"  Max 7-kpt surface distance: {max_kpt_mm:.6f} mm (limit < 0.05 mm)")

    assert abs(length_m - exp_len) < 0.0005, f"Length mismatch: {length_m} vs {exp_len}"
    assert abs(diam_m - exp_diam) < 0.001, f"Diameter mismatch: {diam_m} vs {exp_diam}"
    assert abs(vol_l - exp_vol) < 0.05, f"Volume mismatch: {vol_l} vs {exp_vol}"
    assert max_kpt_mm < 0.05, f"Keypoint surface residual {max_kpt_mm:.6f} mm >= 0.05 mm"
    print("[PASS] Metric mesh geometry and keypoint snapping match config.")


if __name__ == "__main__":
    main()
