#!/usr/bin/env python3
"""
Batch Multi-Trajectory Isaac Sim 6.0.1 RTX Renderer (WP7.5 Stage C).

Boots Isaac Sim ONCE per appearance (`markerless` or `apriltag`) and renders N diverse unseen
trajectories across `kinematic`, `hydro`, and `towed` families (strictly held-out seeds 30..33,
never touching tuning seeds 0..29) into `<out_root>/<family>_s<seed>/<variant>/`.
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
import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from isaaclab.app import AppLauncher
from isaacswim.launch import prepare_launch

PROJ = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Render 10+ Diverse Unseen Test Trajectories in a Single Isaac Sim Session")
parser.add_argument("--config", type=str, default=str(PROJ / "configs" / "tank_and_cameras.yaml"))
parser.add_argument("--variant", choices=["markerless", "apriltag"], default="markerless")
parser.add_argument("--out_root", type=str, default=str(PROJ / "datasets" / "sim_eval_multi_traj"))
parser.add_argument("--usd_path", type=str, default=None, help="Optional override for REMUS USD asset path")
parser.add_argument(
    "--specs",
    type=str,
    default="kinematic:30,kinematic:31,kinematic:32,kinematic:33,hydro:30,hydro:31,hydro:32,towed:30,towed:31,towed:32",
    help="Comma-separated list of family:seed specifications",
)
parser.add_argument("--n_frames", type=int, default=48)
parser.add_argument("--scale_div", type=int, default=1)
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

from auv_tank_pose import SubmergedCamera, look_at_extrinsics  # noqa: E402
from auv_tank_pose.trajectories import random_smooth_trajectory  # noqa: E402


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "torch"):
        arr = arr.torch
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    if hasattr(arr, "numpy"):
        return arr.numpy()
    return wp.to_torch(arr).detach().cpu().numpy()


def _bgr_sha256(img_bgr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(img_bgr).tobytes()).hexdigest()


def _build_scene(cfg: dict, usd_asset_path: str, scale_div: int = 1):
    tank_cfg = cfg["tank"]
    L, W, H = tank_cfg["length_m"], tank_cfg["width_m"], tank_cfg["height_m"]
    water_depth = tank_cfg["water_depth_m"]
    glass_t = tank_cfg["glass_thickness_m"]

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 60.0, device="cuda:0", gravity=(0.0, 0.0, 0.0)))
    light_cfg = sim_utils.DomeLightCfg(intensity=2350.0, color=(0.84, 0.94, 1.0))
    light_cfg.func("/World/Light", light_cfg)

    floor_cfg = sim_utils.CuboidCfg(
        size=(L, W, 0.04),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.24, 0.34), roughness=0.55),
    )
    floor_cfg.func("/World/Tank/Floor", floor_cfg, translation=(L * 0.5, W * 0.5, -0.02))

    glass_mat = sim_utils.GlassMdlCfg(glass_ior=1.52, thin_walled=False, glass_color=(0.88, 0.96, 1.0))
    for name, size, pos in [
        ("WallFront", (L, glass_t, H), (L * 0.5, -glass_t * 0.5, H * 0.5)),
        ("WallBack", (L, glass_t, H), (L * 0.5, W + glass_t * 0.5, H * 0.5)),
        ("WallLeft", (glass_t, W, H), (-glass_t * 0.5, W * 0.5, H * 0.5)),
        ("WallRight", (glass_t, W, H), (L + glass_t * 0.5, W * 0.5, H * 0.5)),
    ]:
        wc = sim_utils.CuboidCfg(size=size, visual_material=glass_mat)
        wc.func(f"/World/Tank/{name}", wc, translation=pos)

    surf_cfg = sim_utils.CuboidCfg(
        size=(L - 0.01, W - 0.01, 0.004),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.08, 0.48, 0.72), opacity=0.20, roughness=0.04),
    )
    surf_cfg.func("/World/Tank/WaterSurface", surf_cfg, translation=(L * 0.5, W * 0.5, water_depth))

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

    water_applied = False
    try:
        apply_water_rendering(OceanSimWater.jerlov("II"))
        water_applied = True
    except Exception as exc:
        warnings.warn(f"apply_water_rendering failed ({exc}); continuing with tank glass+surface render.", RuntimeWarning)

    full_w, full_h = cfg["cameras"]["resolution"]
    res_w, res_h = full_w // scale_div, full_h // scale_div
    focal_mm = 18.0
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
                    spawn=sim_utils.PinholeCameraCfg(focal_length=focal_mm, horizontal_aperture=h_ap, vertical_aperture=v_ap),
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
    sub_cams = []
    for idx, key in enumerate(("cam_1", "cam_2")):
        cc = cfg["cameras"][key]
        K_is = _to_numpy(cams_isaac[idx].data.intrinsic_matrices)[0].astype(np.float64)
        T_w_c = look_at_extrinsics(cc["position_world_m"], cc["look_at_world_m"])
        sub_cams.append(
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
    return sim, torpedo, cams_isaac, sub_cams, (res_w, res_h), water_applied


def _capture(sim, torpedo, cams_isaac, sub_cams, pos_xyz: np.ndarray, R_wb: np.ndarray):
    q_xyzw = Rotation.from_matrix(R_wb).as_quat().astype(np.float32)
    pose_t = torch.zeros((1, 7), device="cuda:0", dtype=torch.float32)
    pose_t[0, :3] = torch.tensor(pos_xyz, device="cuda:0", dtype=torch.float32)
    pose_t[0, 3:7] = torch.tensor(q_xyzw, device="cuda:0", dtype=torch.float32)
    torpedo.write_root_pose_to_sim(pose_t)
    torpedo.write_root_velocity_to_sim(torch.zeros((1, 6), device="cuda:0", dtype=torch.float32))
    for _ in range(2):
        sim.step(render=True)
    torpedo.update(1.0 / 60.0)

    out_imgs = []
    for c_is, c_sub in zip(cams_isaac, sub_cams):
        c_is.update(dt=1.0 / 60.0)
        rgb = _to_numpy(c_is.data.output["rgb"])[0, :, :, :3]
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * (255.0 if rgb.max() <= 1.05 else 1.0), 0, 255).astype(np.uint8)
        depth = _to_numpy(c_is.data.output["distance_to_image_plane"])[0]
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        bgr_pin = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        out_imgs.append(c_sub.warp_pinhole_rgbd_to_flatport(bgr_pin, depth, K_pinhole=c_sub.K))
    return out_imgs


def main() -> None:
    cfg_path = Path(args_cli.config)
    cfg_bytes = cfg_path.read_bytes()
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    cfg = yaml.safe_load(cfg_bytes.decode("utf-8"))

    kpt_dict = cfg["torpedo_auv"]["keypoints_body_m"]
    kpt_names = list(kpt_dict.keys())
    pts_kpts_b = np.array([kpt_dict[k] for k in kpt_names], dtype=np.float64)

    usd_clean = PROJ / "datasets" / "models" / "REMUS_metric.usd"
    usd_tags = PROJ / "datasets" / "models" / "REMUS_with_apriltags.usd"
    active_usd = str(args_cli.usd_path) if args_cli.usd_path else str(usd_tags if args_cli.variant == "apriltag" else usd_clean)

    sim, torpedo, cams_isaac, sub_cams, (W, H), water_applied = _build_scene(cfg, active_usd, scale_div=args_cli.scale_div)

    base_meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": cfg_sha,
        "water_rendering_applied": bool(water_applied),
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

    fam_off = {"kinematic": 0, "hydro": 10000, "towed": 20000}
    specs = []
    for item in args_cli.specs.split(","):
        fam, s_str = item.strip().split(":")
        specs.append((fam.strip(), int(s_str.strip())))

    out_root = Path(args_cli.out_root)
    for idx_sp, (fam, seed) in enumerate(specs, start=1):
        seq_name = f"{fam}_s{seed:02d}"
        ev_dir = out_root / seq_name / args_cli.variant
        if ev_dir.exists():
            shutil.rmtree(ev_dir)
        (ev_dir / "cam1").mkdir(parents=True, exist_ok=True)
        (ev_dir / "cam2").mkdir(parents=True, exist_ok=True)

        traj = random_smooth_trajectory(seed + fam_off[fam], fam, n_frames=args_cli.n_frames, dt=1.0 / 6.0)
        print(f"[Multi-Traj {idx_sp:02d}/{len(specs)}] Rendering {seq_name} ({args_cli.variant}, {len(traj)} frames at {W}x{H})...", flush=True)
        frames_gt = []
        for f_i, (pos, R_wb) in enumerate(traj):
            imgs = _capture(sim, torpedo, cams_isaac, sub_cams, pos, R_wb)
            cv2.imwrite(str(ev_dir / "cam1" / f"frame_{f_i:03d}.png"), imgs[0])
            cv2.imwrite(str(ev_dir / "cam2" / f"frame_{f_i:03d}.png"), imgs[1])
            T_gt = np.eye(4, dtype=np.float64)
            T_gt[:3, :3], T_gt[:3, 3] = R_wb, pos
            frames_gt.append(
                {
                    "frame": f_i,
                    "T_w_b": T_gt.tolist(),
                    "cam1_bgr_sha256": _bgr_sha256(imgs[0]),
                    "cam2_bgr_sha256": _bgr_sha256(imgs[1]),
                }
            )
        meta_out = {
            **base_meta,
            "trajectory_name": seq_name,
            "trajectory_family": fam,
            "trajectory_seed": seed,
            "trajectory_dt_s": 1.0 / 6.0,
            "frames": frames_gt,
        }
        (ev_dir / "gt_poses_and_rig.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        print(f"  -> Done {seq_name} ({args_cli.variant})", flush=True)

    print(f"[PASS] Rendered {len(specs)} trajectories ({args_cli.variant}) into {out_root}", flush=True)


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
