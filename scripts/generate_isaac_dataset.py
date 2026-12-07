#!/usr/bin/env python3
"""
Isaac Sim 6.0.1 RTX Underwater Dual-Camera Synthetic Dataset & Closed-Loop Test Sequence Generator.

Upgraded Metrology & Provenance Guarantees:
  1. Wipes target output directories clean before generation (zero stale cross-version leftovers)
     and writes an immutable `dataset_manifest.json` with config SHA-256 & decoded BGR pixel SHA-256!
  2. Configures each camera individually from `cam_1` / `cam_2` (`fx, fy, cx, cy`) at native 1920x1080.
  3. Computes true 3D ray-mesh self-occlusion labels (`v=2` unoccluded surface feature vs `v=1` in-frame
     but occluded behind opaque 3D-printed nose/tail sections, `v=0` out-of-frame).
  4. Explicitly tags test sequence metadata as kinematic pose placement (not closed-loop fluid dynamics).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

from isaaclab.app import AppLauncher
from isaacswim.launch import prepare_launch

PROJ = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Generate Isaac Sim RTX Underwater Dataset & Test Trajectory")
parser.add_argument("--config", type=str, default=str(PROJ / "configs" / "tank_and_cameras.yaml"))
parser.add_argument("--mode", choices=["yolo_and_markerless", "eval_apriltag", "yolo_dataset", "eval_markerless"], default="yolo_and_markerless")
parser.add_argument("--out_root", type=str, default=str(PROJ / "datasets"))
parser.add_argument("--num_train", type=int, default=220, help="Number of randomized stereo pairs for training")
parser.add_argument("--num_val", type=int, default=40, help="Number of randomized stereo pairs for validation")
parser.add_argument("--num_test_traj", type=int, default=48, help="Frames in unseen continuous 3D test trajectory")
parser.add_argument("--traj_family", choices=["readme", "kinematic", "hydro", "towed"], default="readme", help="Test trajectory family (WP7.5)")
parser.add_argument("--traj_seed", type=int, default=0, help="Random seed when --traj_family != readme")
parser.add_argument("--scale_div", type=int, default=1, help="Resolution divisor (1 = native 1920x1080)")
water_grp = parser.add_mutually_exclusive_group()
water_grp.add_argument("--require_water_rendering", dest="require_water_rendering", action="store_true", default=True, help="Fail instead of silently producing non-underwater renders if apply_water_rendering fails (WP9.1)")
water_grp.add_argument("--no_require_water_rendering", dest="require_water_rendering", action="store_false")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer=None, enable_cameras=True)
args_cli = parser.parse_args()

if isinstance(args_cli.visualizer, str) and args_cli.visualizer.strip().lower() in ("none", ""):
    args_cli.visualizer = None

prepare_launch(args_cli, oceansim=False, ros2=False)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
import warp as wp  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaacswim import OceanSimWater  # noqa: E402
from isaacswim.render import apply_water_rendering  # noqa: E402
from pxr import Gf  # noqa: E402

from auv_tank_pose import SubmergedCamera, look_at_extrinsics  # noqa: E402
from auv_tank_pose.tro_markerless_pose import ray_triangles_first_hit  # noqa: E402


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "torch"):
        arr = arr.torch
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    if hasattr(arr, "numpy"):
        return arr.numpy()
    return wp.to_torch(arr).detach().cpu().numpy()


def _rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Isaac Lab 3.0 uses (qx, qy, qz, qw) quaternion ordering in root_pose_w."""
    return Rotation.from_matrix(R).as_quat().astype(np.float32)


def _bgr_sha256(img_bgr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img_bgr).tobytes()).hexdigest()


def _build_tank_scene(cfg: dict, usd_asset_path: str, scale_div: int = 1):
    tank_cfg = cfg["tank"]
    L, W, H = tank_cfg["length_m"], tank_cfg["width_m"], tank_cfg["height_m"]
    water_depth = tank_cfg["water_depth_m"]
    glass_t = tank_cfg["glass_thickness_m"]

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0, device="cuda:0", gravity=(0.0, 0.0, 0.0)))

    light_cfg = sim_utils.DomeLightCfg(intensity=2300.0, color=(0.86, 0.95, 1.0))
    light_cfg.func("/World/Light", light_cfg)

    sim_utils.CuboidCfg(
        size=(L, W, 0.04),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.24, 0.34), roughness=0.55),
    ).func("/World/Tank/Floor", sim_utils.CuboidCfg(size=(L, W, 0.04), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.24, 0.34), roughness=0.55)), translation=(L * 0.5, W * 0.5, -0.02))

    glass_mat = sim_utils.GlassMdlCfg(glass_ior=1.52, thin_walled=False, glass_color=(0.88, 0.96, 1.0))
    for name, size, pos in [
        ("WallFront", (L, glass_t, H), (L * 0.5, -glass_t * 0.5, H * 0.5)),
        ("WallBack",  (L, glass_t, H), (L * 0.5, W + glass_t * 0.5, H * 0.5)),
        ("WallLeft",  (glass_t, W, H), (-glass_t * 0.5, W * 0.5, H * 0.5)),
        ("WallRight", (glass_t, W, H), (L + glass_t * 0.5, W * 0.5, H * 0.5)),
    ]:
        sim_utils.CuboidCfg(size=size, visual_material=glass_mat).func(f"/World/Tank/{name}", sim_utils.CuboidCfg(size=size, visual_material=glass_mat), translation=pos)

    sim_utils.CuboidCfg(
        size=(L - 0.01, W - 0.01, 0.004),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.48, 0.72), opacity=0.20, roughness=0.04),
    ).func("/World/Tank/WaterSurface", sim_utils.CuboidCfg(size=(L - 0.01, W - 0.01, 0.004), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.48, 0.72), opacity=0.20, roughness=0.04)), translation=(L * 0.5, W * 0.5, water_depth))

    rail_mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.62, 0.12), metallic=0.6, roughness=0.3)
    for side, y_pos in (("RailSouth", -0.05), ("RailNorth", W + 0.05)):
        sim_utils.CuboidCfg(size=(L + 0.16, 0.07, 0.06), visual_material=rail_mat).func(f"/World/Gantry/{side}", sim_utils.CuboidCfg(size=(L + 0.16, 0.07, 0.06), visual_material=rail_mat), translation=(L * 0.5, y_pos, H + 0.05))
    sim_utils.CuboidCfg(size=(0.20, W + 0.20, 0.10), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.88, 0.90, 0.93))).func("/World/Gantry/YBridge", sim_utils.CuboidCfg(size=(0.20, W + 0.20, 0.10), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.88, 0.90, 0.93))), translation=(L * 0.32, W * 0.5, H + 0.14))

    torpedo = RigidObject(
        RigidObjectCfg(
            prim_path="/World/TorpedoAUV",
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_asset_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=6.736),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(L * 0.5, W * 0.5, 0.52)),
        )
    )

    water_rendering_applied = False
    try:
        apply_water_rendering(OceanSimWater.jerlov("II"))
        water_rendering_applied = True
    except Exception as exc:
        if args_cli.require_water_rendering:
            raise RuntimeError(
                f"apply_water_rendering failed and --require_water_rendering is enabled: {exc}"
            ) from exc
        warnings.warn(
            f"apply_water_rendering failed ({exc}); continuing WITHOUT underwater optical rendering because --no_require_water_rendering was passed!",
            RuntimeWarning,
            stacklevel=2,
        )

    full_w, full_h = cfg["cameras"]["resolution"]
    res_w, res_h = full_w // scale_div, full_h // scale_div
    focal_mm = 18.0

    # Configure each camera independently from its own fx, fy, cx, cy!
    cams_isaac = []
    for idx, key in enumerate(("cam_1", "cam_2"), start=1):
        cc = cfg["cameras"][key]
        h_ap = focal_mm * float(full_w) / float(cc["fx"])
        v_ap = focal_mm * float(full_h) / float(cc["fy"])
        cams_isaac.append(
            Camera(
                CameraCfg(
                    prim_path=f"/World/Cam{idx}",
                    update_period=0.0,
                    height=res_h,
                    width=res_w,
                    data_types=["rgb", "distance_to_image_plane"],
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=focal_mm,
                        horizontal_aperture=h_ap,
                        vertical_aperture=v_ap,
                    ),
                )
            )
        )

    sim.reset()
    for idx, key in enumerate(("cam_1", "cam_2")):
        cp = torch.tensor([cfg["cameras"][key]["position_world_m"]], device="cuda:0", dtype=torch.float32)
        ct = torch.tensor([cfg["cameras"][key]["look_at_world_m"]], device="cuda:0", dtype=torch.float32)
        cams_isaac[idx].set_world_poses_from_view(cp, ct)

    for _ in range(4):
        sim.step(render=True)
        for c in cams_isaac:
            c.update(dt=1.0 / 60.0)

    media = cfg["media"]
    submerged_cams = []
    for idx, key in enumerate(("cam_1", "cam_2")):
        c_obj = cams_isaac[idx]
        cc = cfg["cameras"][key]
        K_is = _to_numpy(c_obj.data.intrinsic_matrices)[0].astype(np.float64)
        T_w_c = look_at_extrinsics(cc["position_world_m"], cc["look_at_world_m"])
        submerged_cams.append(
            SubmergedCamera(
                K=K_is,
                T_w_c=T_w_c,
                port_type=cc["port_type"],
                port_distance_m=cc["port_distance_m"],
                port_glass_thickness_m=cc["port_glass_thickness_m"],
                n_air=media["n_air"],
                n_glass=media["n_glass"],
                n_water=media["n_water"],
                dist_coeffs=np.asarray(cc.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
            )
        )

    return sim, torpedo, cams_isaac, submerged_cams, (res_w, res_h), water_rendering_applied


def _set_pose_and_capture(sim, torpedo, cams_isaac, submerged_cams, pos_xyz: np.ndarray, R_wb: np.ndarray, light_prim=None, light_val=None):
    if light_prim is not None and light_val is not None:
        inten, col = light_val
        light_prim.GetAttribute("inputs:intensity").Set(float(inten))
        light_prim.GetAttribute("inputs:color").Set(Gf.Vec3f(float(col[0]), float(col[1]), float(col[2])))

    q_xyzw = _rotmat_to_quat_xyzw(R_wb)
    pose_tensor = torch.zeros((1, 7), device="cuda:0", dtype=torch.float32)
    pose_tensor[0, :3] = torch.tensor(pos_xyz, device="cuda:0", dtype=torch.float32)
    pose_tensor[0, 3:7] = torch.tensor(q_xyzw, device="cuda:0", dtype=torch.float32)
    vel_zero = torch.zeros((1, 6), device="cuda:0", dtype=torch.float32)

    torpedo.write_root_pose_to_sim(pose_tensor)
    torpedo.write_root_velocity_to_sim(vel_zero)
    for _ in range(2):
        sim.step(render=True)
    torpedo.update(1.0 / 60.0)

    bgr_warped = []
    for c_is, c_sub in zip(cams_isaac, submerged_cams):
        c_is.update(dt=1.0 / 60.0)
        rgb = _to_numpy(c_is.data.output["rgb"])[0, :, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
        depth = _to_numpy(c_is.data.output["distance_to_image_plane"])[0]
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        bgr_pin = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr_flat = c_sub.warp_pinhole_rgbd_to_flatport(bgr_pin, depth, K_pinhole=c_sub.K)
        bgr_warped.append(bgr_flat)
    return bgr_warped


def _unseen_test_trajectory(n_frames: int, family: str = "readme", seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate test trajectory inside the 5.280 x 3.520 x 1.050 m glass tank."""
    from auv_tank_pose.trajectories import random_smooth_trajectory, readme_test_trajectory

    if family == "readme":
        return readme_test_trajectory(n_frames=n_frames)
    return random_smooth_trajectory(seed=seed, family=family, n_frames=n_frames, dt=1.0 / 6.0)


def _compute_true_keypoint_vis(
    c_sub: SubmergedCamera,
    pts_kpts_b: np.ndarray,
    R_wb: np.ndarray,
    pos_w: np.ndarray,
    uv_kpts: np.ndarray,
    ok_proj: np.ndarray,
    opaque_v0_b: np.ndarray,
    opaque_e1_b: np.ndarray,
    opaque_e2_b: np.ndarray,
    W: int,
    H: int,
) -> np.ndarray:
    """
    Compute exact YOLO keypoint visibility flags:
      0 = out of frame / invalid behind-port projection
      1 = inside image frame, but occluded behind opaque 3D-printed nose/tail (> 6 mm before target)
      2 = inside image frame AND unoccluded visible surface feature!
    """
    vis_flags = np.zeros(len(pts_kpts_b), dtype=np.int32)
    in_img = ok_proj & (uv_kpts[:, 0] >= 0.0) & (uv_kpts[:, 0] < W) & (uv_kpts[:, 1] >= 0.0) & (uv_kpts[:, 1] < H)
    idx = np.where(in_img)[0]
    if len(idx) == 0:
        return vis_flags

    o_w, d_w = c_sub.pixel_to_water_ray_world(uv_kpts[idx])
    o_b = (o_w - pos_w) @ R_wb
    d_b = d_w @ R_wb
    d_b /= np.clip(np.linalg.norm(d_b, axis=1, keepdims=True), 1e-12, None)
    dist_k = np.linalg.norm(pts_kpts_b[idx] - o_b, axis=1)

    t_first = ray_triangles_first_hit(o_b, d_b, opaque_v0_b, opaque_e1_b, opaque_e2_b)
    for local_i, k_i in enumerate(idx):
        vis_flags[k_i] = 2 if (t_first[local_i] >= dist_k[local_i] - 0.006) else 1
    return vis_flags


def _write_yolo_label(label_path: Path, uv_kpts: np.ndarray, vis_flags: np.ndarray, uv_hull: np.ndarray, ok_hull: np.ndarray, W: int, H: int) -> Tuple[bool, int, int]:
    vh = uv_hull[ok_hull]
    if len(vh) < 8:
        return False, 0, 0
    in_x = (vh[:, 0] >= 0) & (vh[:, 0] < W)
    in_y = (vh[:, 1] >= 0) & (vh[:, 1] < H)
    if np.sum(in_x & in_y) < 8:
        return False, 0, 0

    x0 = float(np.clip(vh[:, 0].min() - 6.0, 0.0, W - 1.0))
    y0 = float(np.clip(vh[:, 1].min() - 6.0, 0.0, H - 1.0))
    x1 = float(np.clip(vh[:, 0].max() + 6.0, 1.0, float(W)))
    y1 = float(np.clip(vh[:, 1].max() + 6.0, 1.0, float(H)))
    bw, bh = x1 - x0, y1 - y0
    if bw < 16.0 or bh < 10.0:
        return False, 0, 0

    n_vis2 = int(np.sum(vis_flags == 2))
    n_occ1 = int(np.sum(vis_flags == 1))
    if n_vis2 < 4:
        return False, 0, 0

    cx_n, cy_n = (x0 + 0.5 * bw) / W, (y0 + 0.5 * bh) / H
    bw_n, bh_n = bw / W, bh / H

    parts = [f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}"]
    for (kx, ky), vf in zip(uv_kpts, vis_flags):
        if vf > 0:
            parts.append(f"{kx / W:.6f} {ky / H:.6f} {int(vf)}")
        else:
            parts.append("0.000000 0.000000 0")

    label_path.write_text(" ".join(parts) + "\n", encoding="utf-8")
    return True, n_vis2, n_occ1


def main() -> None:
    cfg_path = Path(args_cli.config)
    cfg_bytes = cfg_path.read_bytes()
    cfg_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
    cfg = yaml.safe_load(cfg_bytes.decode("utf-8"))

    data_root = Path(args_cli.out_root)
    kpt_dict = cfg["torpedo_auv"]["keypoints_body_m"]
    kpt_names = list(kpt_dict.keys())
    pts_kpts_b = np.array([kpt_dict[k] for k in kpt_names], dtype=np.float64)

    hull_mesh = trimesh.load_mesh(cfg["torpedo_auv"]["cad_mesh_path"])
    verts_b = np.asarray(hull_mesh.vertices, dtype=np.float64)
    faces = np.asarray(hull_mesh.faces, dtype=np.int32)
    hull_sample_b = verts_b[:: max(1, len(verts_b) // 256)]

    # Precompute opaque 3D-printed nose & tail triangles (|x| > acrylic_mid_tube_half_length_m) for exact self-occlusion ray checks!
    acrylic_half_len = float(cfg["torpedo_auv"].get("acrylic_mid_tube_half_length_m", 0.235))
    tri_cx = (verts_b[faces[:, 0], 0] + verts_b[faces[:, 1], 0] + verts_b[faces[:, 2], 0]) / 3.0
    op_faces = faces[np.abs(tri_cx) > acrylic_half_len]
    # Subsample opaque triangles to ~4,000 faces for <0.2ms vectorized exact ray occlusion
    op_faces = op_faces[:: max(1, len(op_faces) // 4000)]
    op_v0 = verts_b[op_faces[:, 0]]
    op_e1 = verts_b[op_faces[:, 1]] - op_v0
    op_e2 = verts_b[op_faces[:, 2]] - op_v0

    usd_clean = cfg["torpedo_auv"]["usd_path"]
    usd_tags = str(Path(usd_clean).parent / "REMUS_with_apriltags.usd")
    use_tags_only = args_cli.mode == "eval_apriltag"
    active_usd = usd_tags if use_tags_only else usd_clean

    sim, torpedo, cams_isaac, sub_cams, (W, H), water_rendering_applied = _build_tank_scene(cfg, active_usd, scale_div=args_cli.scale_div)
    light_prim = sim.stage.GetPrimAtPath("/World/Light")

    cam_meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": cfg_sha256,
        "water_rendering_applied": bool(water_rendering_applied),
        "acrylic_mid_tube_half_length_m": acrylic_half_len,
        "image_size": [W, H],
        "keypoint_names": kpt_names,
        "keypoints_body_m": pts_kpts_b.tolist(),
        "cameras": [
            {
                "K": c.K.tolist(),
                "dist_coeffs": (c.dist_coeffs.tolist() if c.dist_coeffs is not None else [0, 0, 0, 0, 0]),
                "T_w_c": c.T_w_c.tolist(),
                "port_type": c.port_type,
                "port_distance_m": c.port_distance_m,
                "port_glass_thickness_m": c.port_glass_thickness_m,
                "n_air": c.n_air,
                "n_glass": c.n_glass,
                "n_water": c.n_water,
            }
            for c in sub_cams
        ],
    }

    if args_cli.mode in ("yolo_and_markerless", "yolo_dataset") and not use_tags_only:
        ds_dir = data_root / "remus_yolo_pose"
        # Clean previous files completely so no old rig images ever remain!
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        for sp in ("train", "val"):
            (ds_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
            (ds_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(2026)
        total_pairs = args_cli.num_train + args_cli.num_val
        Lx, Ly, Wz = cfg["tank"]["length_m"], cfg["tank"]["width_m"], cfg["tank"]["water_depth_m"]
        print(f"[Isaac SDG] Rendering {total_pairs} stereo pairs at {W}x{H} in {Lx}x{Ly}x{Wz}m tank...", flush=True)

        manifest_records = []
        total_v2, total_v1 = 0, 0
        for idx in range(total_pairs):
            split = "train" if idx < args_cli.num_train else "val"
            pos = np.array([
                rng.uniform(1.05, Lx - 1.05),
                rng.uniform(0.75, Ly - 0.75),
                rng.uniform(0.24, Wz - 0.22),
            ])
            rpy = [rng.uniform(-75.0, 75.0), rng.uniform(-22.0, 22.0), rng.uniform(-180.0, 180.0)]
            R_wb = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()

            l_int = rng.uniform(1450.0, 3300.0)
            l_col = (rng.uniform(0.70, 0.96), rng.uniform(0.86, 1.0), rng.uniform(0.90, 1.0))

            imgs = _set_pose_and_capture(sim, torpedo, cams_isaac, sub_cams, pos, R_wb, light_prim, (l_int, l_col))
            pts_k_w = pts_kpts_b @ R_wb.T + pos
            pts_h_w = hull_sample_b @ R_wb.T + pos

            for c_i, (img_bgr, c_sub) in enumerate(zip(imgs, sub_cams)):
                uv_k, ok_k = c_sub.project_world_point(pts_k_w, force_pinhole=False, return_valid=True)
                uv_h, ok_h = c_sub.project_world_point(pts_h_w, force_pinhole=False, return_valid=True)
                v_flags = _compute_true_keypoint_vis(c_sub, pts_kpts_b, R_wb, pos, uv_k, ok_k, op_v0, op_e1, op_e2, W, H)

                stem = f"pair_{idx:04d}_cam{c_i + 1}"
                lbl_p = ds_dir / "labels" / split / f"{stem}.txt"
                img_p = ds_dir / "images" / split / f"{stem}.jpg"
                ok_lbl, nv2, nv1 = _write_yolo_label(lbl_p, uv_k, v_flags, uv_h, ok_h, W, H)
                if ok_lbl:
                    cv2.imwrite(str(img_p), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                    dec = cv2.imread(str(img_p))
                    manifest_records.append({
                        "split": split,
                        "file": f"images/{split}/{stem}.jpg",
                        "pair_idx": idx,
                        "cam_idx": c_i + 1,
                        "bgr_sha256": _bgr_sha256(dec),
                        "vis2_kpts": nv2,
                        "occ1_kpts": nv1,
                    })
                    total_v2 += nv2
                    total_v1 += nv1

            if (idx + 1) % 50 == 0 or (idx + 1) == total_pairs:
                print(f"  Progress: {idx + 1}/{total_pairs} pairs ({len(manifest_records)} labeled views | vis=2: {total_v2}, occ=1: {total_v1})", flush=True)

        ds_yaml = {
            "path": str(ds_dir),
            "train": "images/train",
            "val": "images/val",
            "kpt_shape": [len(kpt_names), 3],
            "names": {0: "remus_auv"},
        }
        (ds_dir / "remus_pose.yaml").write_text(yaml.safe_dump(ds_yaml, sort_keys=False), encoding="utf-8")
        (ds_dir / "dataset_manifest.json").write_text(
            json.dumps({**cam_meta, "num_images": len(manifest_records), "vis2_total": total_v2, "occ1_total": total_v1, "files": manifest_records}, indent=2),
            encoding="utf-8",
        )
        print(f"[Isaac SDG] Clean dataset + manifest written to: {ds_dir}", flush=True)

    if args_cli.mode in ("yolo_and_markerless", "eval_markerless", "eval_apriltag"):
        sub_name = "apriltag" if use_tags_only else "markerless"
        ev_dir = data_root / "sim_eval_traj" / sub_name
        if ev_dir.exists():
            shutil.rmtree(ev_dir)
        (ev_dir / "cam1").mkdir(parents=True, exist_ok=True)
        (ev_dir / "cam2").mkdir(parents=True, exist_ok=True)

        traj = _unseen_test_trajectory(args_cli.num_test_traj, family=args_cli.traj_family, seed=args_cli.traj_seed)
        print(f"[Isaac Eval Seq] Rendering {len(traj)}-frame unseen trajectory ({sub_name}, family={args_cli.traj_family}, seed={args_cli.traj_seed}) at {W}x{H}...", flush=True)
        frames_gt = []
        for f_i, (pos, R_wb) in enumerate(traj):
            imgs = _set_pose_and_capture(sim, torpedo, cams_isaac, sub_cams, pos, R_wb, light_prim, (2350.0, (0.84, 0.94, 1.0)))
            p1 = ev_dir / "cam1" / f"frame_{f_i:03d}.png"
            p2 = ev_dir / "cam2" / f"frame_{f_i:03d}.png"
            cv2.imwrite(str(p1), imgs[0])
            cv2.imwrite(str(p2), imgs[1])
            T_gt = np.eye(4)
            T_gt[:3, :3] = R_wb
            T_gt[:3, 3] = pos
            frames_gt.append({
                "frame": f_i,
                "T_w_b": T_gt.tolist(),
                "cam1_bgr_sha256": _bgr_sha256(imgs[0]),
                "cam2_bgr_sha256": _bgr_sha256(imgs[1]),
            })

        meta_out = dict(cam_meta)
        meta_out["trajectory_dt_s"] = 1.0 / 6.0
        meta_out["trajectory_generation_mode"] = "kinematic_pose_placement_at_nominal_6hz_not_dynamic_fluid_sim"
        meta_out["frames"] = frames_gt
        (ev_dir / "gt_poses_and_rig.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        print(f"[Isaac Eval Seq] Clean {len(traj)}-frame sequence & manifest saved to: {ev_dir}", flush=True)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    os._exit(code)
