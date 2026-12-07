#!/usr/bin/env python3
"""
Optical, Underwater FOV, Stereo Parallax Conditioning & Theoretical Geometric Sensitivity Analyzer
for FOUNDER FD-UAC-01 (1920x1080, 2.8mm nominal prior, 316L Flat-Port) in the 5.28x3.52x1.28m Tank.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    SubmergedCamera,
    estimate_pose_multiview_refractive,
)
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.config import cameras_from_config, load_config


def compute_fduac01_fov(cam: SubmergedCamera, W: int = 1920, H: int = 1080) -> dict:
    uv_edges = np.array([
        [0.0, H / 2.0],
        [W - 1.0, H / 2.0],
        [W / 2.0, 0.0],
        [W / 2.0, H - 1.0],
        [0.0, 0.0],
        [W - 1.0, H - 1.0],
    ], dtype=np.float64)

    _, dirs_air = cam.pixel_to_water_ray_cam(uv_edges, force_pinhole=True)
    _, dirs_wat = cam.pixel_to_water_ray_cam(uv_edges, force_pinhole=False)

    def angle_deg(d1, d2):
        return float(np.degrees(np.arccos(np.clip(np.dot(d1, d2), -1.0, 1.0))))

    return {
        "hfov_air_deg": angle_deg(dirs_air[0], dirs_air[1]),
        "vfov_air_deg": angle_deg(dirs_air[2], dirs_air[3]),
        "dfov_air_deg": angle_deg(dirs_air[4], dirs_air[5]),
        "hfov_water_deg": angle_deg(dirs_wat[0], dirs_wat[1]),
        "vfov_water_deg": angle_deg(dirs_wat[2], dirs_wat[3]),
        "dfov_water_deg": angle_deg(dirs_wat[4], dirs_wat[5]),
    }


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(proj / "configs" / "tank_and_cameras.yaml"))
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "analyze_fduac01_coverage"))
    parser.add_argument("--publish", action="store_true", help="Publish figures to docs/figures/ and JSON to docs/results/")
    parser.add_argument("--results_suffix", type=str, default="", help="Optional suffix appended before file extension (e.g. _v2)")
    parser.add_argument("--min_parallax_deg", type=float, default=2.0, help="Min ray intersection angle (deg) for well-conditioned stereo")
    args = parser.parse_args()

    if args.publish:
        fig_dir = proj / "docs" / "figures"
        res_dir = proj / "docs" / "results"
    else:
        fig_dir = Path(args.out_dir)
        res_dir = Path(args.out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    suf = args.results_suffix

    cfg = load_config(args.config)

    Lx = float(cfg["tank"]["length_m"])
    Ly = float(cfg["tank"]["width_m"])
    Wz = float(cfg["tank"]["water_depth_m"])
    Hz = float(cfg["tank"]["height_m"])
    W, H = [int(v) for v in cfg["cameras"]["resolution"]]
    med = cfg["media"]

    cams = cameras_from_config(cfg)

    fov_info = compute_fduac01_fov(cams[0], W, H)
    c1_p = cams[0].T_w_c[:3, 3]
    c2_p = cams[1].T_w_c[:3, 3]
    baseline_m = float(np.linalg.norm(c1_p - c2_p))
    mid_z = 0.5 * (c1_p[2] + c2_p[2])

    def in_fov_and_rays(cam: SubmergedCamera, pts_w: np.ndarray):
        uv, ok = cam.project_world_point(pts_w, force_pinhole=False, return_valid=True)
        in_b = ok & (uv[:, 0] >= 20) & (uv[:, 0] <= W - 20) & (uv[:, 1] >= 20) & (uv[:, 1] <= H - 20)
        dirs = np.zeros_like(pts_w)
        if np.any(in_b):
            _, dw = cam.pixel_to_water_ray_world(uv[in_b], force_pinhole=False)
            dirs[in_b] = dw
        return in_b, dirs

    def classify_grid(pts_w: np.ndarray):
        # 0 = blind, 1 = single-cam or <min_parallax_deg collinear stereo, 2 = well-conditioned dual-cam stereo!
        m1, d1 = in_fov_and_rays(cams[0], pts_w)
        m2, d2 = in_fov_and_rays(cams[1], pts_w)
        both = m1 & m2
        parallax_deg = np.zeros(len(pts_w), dtype=np.float64)
        if np.any(both):
            # Ray intersection angle: sin(theta) = ||d1 x d2||, angle in [0, 90] deg between lines (or [0,180] acute supplement)
            cross_norm = np.linalg.norm(np.cross(d1[both], d2[both]), axis=1)
            parallax_deg[both] = np.degrees(np.arcsin(np.clip(cross_norm, 0.0, 1.0)))
        well_cond_both = both & (parallax_deg >= args.min_parallax_deg)
        any_vis = m1 | m2
        code = np.where(well_cond_both, 2, np.where(any_vis, 1, 0))
        min_par = float(np.min(parallax_deg[both])) if np.any(both) else 0.0
        return code, well_cond_both, both, any_vis, min_par

    nx, ny = 132, 88
    xs = np.linspace(0.05, Lx - 0.05, nx)
    ys = np.linspace(0.05, Ly - 0.05, ny)
    XX2, YY2 = np.meshgrid(xs, ys)
    pts_mid = np.column_stack([XX2.ravel(), YY2.ravel(), np.full(XX2.size, mid_z)])
    cov_mid_flat, wc_mid, raw_both_mid, any_mid, min_par_mid = classify_grid(pts_mid)
    cov_mid = cov_mid_flat.reshape(ny, nx)

    x_lo, x_hi = 0.85, Lx - 0.85
    y_lo, y_hi = 0.55, Ly - 0.55
    XX3, YY3, ZZ3 = np.meshgrid(
        np.linspace(x_lo, x_hi, 44),
        np.linspace(y_lo, y_hi, 32),
        np.linspace(0.20, Wz - 0.16, 9),
    )
    pts_work = np.column_stack([XX3.ravel(), YY3.ravel(), ZZ3.ravel()])
    _, wc_work, raw_both_work, any_work, min_par_work = classify_grid(pts_work)

    work_dual_well_cond_pct = float(np.mean(wc_work) * 100.0)
    work_dual_inframe_pct = float(np.mean(raw_both_work) * 100.0)
    work_any_pct = float(np.mean(any_work) * 100.0)
    tank_dual_mid_pct = float(np.mean(wc_mid) * 100.0)
    tank_any_mid_pct = float(np.mean(any_mid) * 100.0)

    pts_b = np.array(list(cfg["torpedo_auv"]["keypoints_body_m"].values()), dtype=np.float64)
    check_pts = {
        f"Near_Cam1 (1.38, 2.08, {mid_z:.2f})": np.array([1.38, 2.08, mid_z]),
        f"Tank_Center ({Lx*0.5:.2f}, {Ly*0.5:.2f}, {mid_z:.2f})": np.array([Lx * 0.5, Ly * 0.5, mid_z]),
        f"Near_Cam2 (3.76, 1.54, {mid_z:.2f})": np.array([3.76, 1.54, mid_z]),
    }
    scale_stats = {}
    f_eff = med["n_water"] * cams[0].K[0, 0]
    for label, pw in check_pts.items():
        d1 = float(np.linalg.norm(pw - c1_p))
        d2 = float(np.linalg.norm(pw - c2_p))
        scale_stats[label] = {
            "dist_cam1_m": round(d1, 2),
            "dist_cam2_m": round(d2, 2),
            "remus_px_cam1": int(round(0.778428 * f_eff / d1)),
            "remus_px_cam2": int(round(0.778428 * f_eff / d2)),
            "tag76mm_px_cam1": round(0.076 * f_eff / d1, 1),
            "tag76mm_px_cam2": round(0.076 * f_eff / d2, 1),
        }

    # Theoretical geometric Cramér-Rao sensitivity check (explicitly NOT an image detector evaluation!)
    rng = np.random.default_rng(2026)
    pos_err_035, rot_err_035, pos_err_165, py_err_165, roll_err_165, pos_err_pin = [], [], [], [], [], []
    for i in range(48):
        s = i / 47.0
        p = np.array([1.38 + 2.38 * s, 2.08 - 0.54 * s + 0.22 * np.sin(2.0 * np.pi * s), 0.56 - 0.10 * np.sin(np.pi * s)])
        R = Rotation.from_euler("xyz", [20.0 * np.sin(2 * np.pi * s), 7.0 * np.cos(2 * np.pi * s), -12.0], degrees=True).as_matrix()
        pw_kpts = pts_b @ R.T + p
        uvs_035, uvs_165, viss = [], [], []
        for c in cams:
            uv_clean = c.project_world_point(pw_kpts, force_pinhole=False)
            uvs_035.append(uv_clean + rng.normal(0.0, 0.35, size=uv_clean.shape))
            uvs_165.append(uv_clean + rng.normal(0.0, 1.65, size=uv_clean.shape))
            viss.append(np.ones(len(pts_b), dtype=bool))
        r035 = estimate_pose_multiview_refractive(cams, pts_b, uvs_035, viss)
        r165 = estimate_pose_multiview_refractive(cams, pts_b, uvs_165, viss)
        rpin = estimate_pose_multiview_refractive(cams, pts_b, uvs_165, viss, force_pinhole=True)

        pos_err_035.append(np.linalg.norm(r035["T_w_b"][:3, 3] - p) * 1000.0)
        rot_err_035.append(float(np.degrees(np.arccos(np.clip((np.trace(r035["T_w_b"][:3, :3].T @ R) - 1) * 0.5, -1, 1)))))
        pos_err_165.append(np.linalg.norm(r165["T_w_b"][:3, 3] - p) * 1000.0)
        e_ml = np.abs((Rotation.from_matrix(r165["T_w_b"][:3, :3]).as_euler("xyz", degrees=True) - Rotation.from_matrix(R).as_euler("xyz", degrees=True) + 180) % 360 - 180)
        py_err_165.append(float(0.5 * (e_ml[1] + e_ml[2])))
        roll_err_165.append(float(e_ml[0]))
        pos_err_pin.append(np.linalg.norm(rpin["T_w_b"][:3, 3] - p) * 1000.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.32, 1.0]})
    cmap = matplotlib.colors.ListedColormap(["#fee2e2", "#fef3c7", "#bbf7d0"])
    ax1.pcolormesh(xs, ys, cov_mid, cmap=cmap, shading="auto", vmin=0, vmax=2, alpha=0.88)
    ax1.plot([0, Lx, Lx, 0, 0], [0, 0, Ly, Ly, 0], "k-", lw=2.2)
    ax1.plot([x_lo, x_hi, x_hi, x_lo, x_lo], [y_lo, y_lo, y_hi, y_hi, y_lo], color="#1d4ed8", ls="--", lw=1.8, label=f"Core Zone ({work_dual_well_cond_pct:.1f}% Well-Cond Stereo)")

    s_lin = np.linspace(0, 1, 50)
    tx = 1.38 + 2.38 * s_lin
    ty = 2.08 - 0.54 * s_lin + 0.22 * np.sin(2 * np.pi * s_lin)
    ax1.plot(tx, ty, color="#111827", lw=2.4, label="48-Frame Test Trajectory")

    for c, col, lbl in zip(cams, ["#2563eb", "#7c3aed"], [f"Cam1 ({c1_p[0]:.2f},{c1_p[1]:.2f},Z={c1_p[2]:.2f}m)", f"Cam2 ({c2_p[0]:.2f},{c2_p[1]:.2f},Z={c2_p[2]:.2f}m)"]):
        cp = c.T_w_c[:3, 3]
        ax1.scatter([cp[0]], [cp[1]], c=col, s=95, marker="s", zorder=6, label=lbl)
        _, d_edges = c.pixel_to_water_ray_cam(np.array([[0.0, H / 2], [W - 1.0, H / 2]]), force_pinhole=False)
        for de in d_edges:
            dw = c.T_w_c[:3, :3] @ de
            ax1.plot([cp[0], cp[0] + 6.0 * dw[0]], [cp[1], cp[1] + 6.0 * dw[1]], color=col, ls=":", lw=1.6)

    ax1.set_xlim(-0.15, Lx + 0.15); ax1.set_ylim(-0.15, Ly + 0.15); ax1.set_aspect("equal")
    ax1.set_xlabel("Tank Inner Glass X (m)"); ax1.set_ylabel("Tank Inner Glass Y (m)")
    ax1.set_title(
        f"Top-Down FOV & Parallax (Z={mid_z:.2f}m) | Nominal Water HFOV={fov_info['hfov_water_deg']:.1f}°\n"
        f"Green = Dual-Cam & Parallax >= {args.min_parallax_deg:.0f}° ({tank_dual_mid_pct:.1f}% Tank, Min Angle={min_par_work:.1f}°)",
        fontsize=9.3, fontweight="bold",
    )
    ax1.legend(loc="lower right", fontsize=7.6); ax1.grid(True, alpha=0.25)

    nx_s, nz_s = 132, 64
    xs_s = np.linspace(0.05, Lx - 0.05, nx_s)
    zs_s = np.linspace(0.02, Wz - 0.02, nz_s)
    XXs, ZZs = np.meshgrid(xs_s, zs_s)
    YYs = c1_p[1] + ((c2_p[1] - c1_p[1]) / max(c2_p[0] - c1_p[0], 1e-4)) * (XXs - c1_p[0])
    pts_diag = np.column_stack([XXs.ravel(), YYs.ravel(), ZZs.ravel()])
    cov_side_flat, _, _, _, _ = classify_grid(pts_diag)
    cov_side = cov_side_flat.reshape(nz_s, nx_s)

    ax2.pcolormesh(xs_s, zs_s, cov_side, cmap=cmap, shading="auto", vmin=0, vmax=2, alpha=0.88)
    ax2.axhline(Wz, color="#0284c7", lw=2.2, ls="-", label=f"Nominal Water Surface Z = {Wz:.2f} m")
    ax2.axhline(Hz, color="#64748b", lw=1.6, ls="--", label=f"Glass Wall Rim Z = {Hz:.2f} m")
    ax2.scatter([c1_p[0], c2_p[0]], [c1_p[2], c2_p[2]], c=["#2563eb", "#7c3aed"], s=95, marker="s", zorder=6)
    ax2.plot(tx, 0.56 - 0.10 * np.sin(np.pi * s_lin), "k-", lw=2.2, label="Test Trajectory (X, Z) Projection")
    ax2.set_xlim(0, Lx); ax2.set_ylim(0, Hz + 0.06)
    ax2.set_xlabel("X along Diagonal Vertical Plane (m)"); ax2.set_ylabel("Height Z (m)")
    ax2.set_title(
        f"Staggered Diagonal Section (Z1={c1_p[2]:.2f}m, Z2={c2_p[2]:.2f}m) | VFOV={fov_info['vfov_water_deg']:.1f}°\n"
        f"Yellow Band = <{args.min_parallax_deg:.0f}° Near-Collinear Line (Tilted by 26cm Z-Stagger)",
        fontsize=9.3, fontweight="bold",
    )
    ax2.legend(loc="lower center", fontsize=7.8); ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / f"fduac01_tank_coverage{suf}.png", dpi=150)

    report = {
        "camera_model": "FOUNDER FD-UAC-01 (Nominal Uncalibrated Prior)",
        "tank_inner_glass_xyz_m": [Lx, Ly, Hz],
        "water_depth_m": Wz,
        "resolution": [W, H],
        "baseline_m": round(baseline_m, 3),
        "fov_from_nominal_K_and_IOR": {k: round(v, 2) for k, v in fov_info.items()},
        "coverage_with_parallax_conditioning": {
            "min_parallax_threshold_deg": args.min_parallax_deg,
            "min_observed_dual_parallax_in_core_deg": round(min_par_work, 2),
            "full_tank_midplane_well_conditioned_dual_pct": round(tank_dual_mid_pct, 1),
            "full_tank_midplane_any_cam_pct": round(tank_any_mid_pct, 1),
            "core_workspace_3d_well_conditioned_dual_pct": round(work_dual_well_cond_pct, 1),
            "core_workspace_3d_inframe_dual_pct": round(work_dual_inframe_pct, 1),
            "core_workspace_3d_any_cam_pct": round(work_any_pct, 1),
        },
        "pixel_scales": scale_stats,
        "theoretical_geometric_noise_bound_not_image_detector": {
            "methodology_note": "Ideal all-7-keypoints-visible 3D projection perturbed by i.i.d. Gaussian pixel noise (no image rendering, occlusion, or detector).",
            "sigma_0p35px_snell_mean_pos_mm": round(float(np.mean(pos_err_035)), 2),
            "sigma_0p35px_snell_mean_rot_deg": round(float(np.mean(rot_err_035)), 2),
            "sigma_1p65px_snell_mean_pos_mm": round(float(np.mean(pos_err_165)), 2),
            "sigma_1p65px_snell_pitch_yaw_deg": round(float(np.mean(py_err_165)), 2),
            "sigma_1p65px_snell_roll_deg": round(float(np.mean(roll_err_165)), 2),
            "sigma_1p65px_naive_pinhole_pos_mm": round(float(np.mean(pos_err_pin)), 2),
        },
    }
    res_json = res_dir / f"fduac01_analysis{suf}.json"
    res_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    meta_json = res_dir / f"fduac01_analysis{suf}.meta.json"
    meta_json.write_text(json.dumps(collect_runtime_metadata({"script": "analyze_fduac01_coverage"}), indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
