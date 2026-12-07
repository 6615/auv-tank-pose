"""Centralized YAML configuration loader, path resolver, and SubmergedCamera builder."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple
import numpy as np
import yaml

from .refractive_stereo import SubmergedCamera, look_at_extrinsics


def load_config(path: str | Path) -> Dict[str, object]:
    """Load YAML configuration and record its resolved file path under '_config_path'."""
    cfg_path = Path(path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping in config {cfg_path}, got {type(cfg).__name__}")
    cfg["_config_path"] = str(cfg_path)
    return cfg


def resolve_config_path(cfg_path: str | Path, value: str | Path) -> Path:
    """Resolve a path from config relative to repository root (parent of config's directory)."""
    p = Path(value)
    if p.is_absolute():
        return p
    repo_root = Path(cfg_path).resolve().parents[1]
    return (repo_root / p).resolve()


def cameras_from_config(
    cfg: Mapping[str, object],
    intrinsics_overrides: Optional[Mapping[str, Mapping[str, object]]] = None,
    camera_keys: Tuple[str, ...] = ("cam_1", "cam_2"),
) -> List[SubmergedCamera]:
    """
    Construct SubmergedCamera instances from tank_and_cameras.yaml with optional per-camera
    intrinsics overrides: {cam_key: {"K": 3x3, "dist_coeffs": 1D, "port_distance_m": ..., ...}}.
    """
    media = cfg["media"]
    cameras_cfg = cfg["cameras"]
    res = cameras_cfg.get("resolution")
    img_size = (int(res[0]), int(res[1])) if res is not None else None

    cams: List[SubmergedCamera] = []
    for key in camera_keys:
        cc = cameras_cfg[key]
        K = np.array(
            [[cc["fx"], 0.0, cc["cx"]], [0.0, cc["fy"], cc["cy"]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.asarray(cc.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        port_dist = float(cc["port_distance_m"])
        glass_t = float(cc["port_glass_thickness_m"])
        cam_img_size = img_size

        if intrinsics_overrides and key in intrinsics_overrides and intrinsics_overrides[key] is not None:
            ov = intrinsics_overrides[key]
            if "K" in ov:
                K = np.asarray(ov["K"], dtype=np.float64).reshape(3, 3)
            if "dist_coeffs" in ov:
                dist = np.asarray(ov["dist_coeffs"], dtype=np.float64).reshape(-1)
            elif "dist" in ov:
                dist = np.asarray(ov["dist"], dtype=np.float64).reshape(-1)
            if "port_distance_m" in ov:
                port_dist = float(ov["port_distance_m"])
            if "port_glass_thickness_m" in ov:
                glass_t = float(ov["port_glass_thickness_m"])
            elif "glass_thickness_m" in ov:
                glass_t = float(ov["glass_thickness_m"])
            if "image_size" in ov and ov["image_size"] is not None:
                cam_img_size = (int(ov["image_size"][0]), int(ov["image_size"][1]))

        T_w_c = look_at_extrinsics(cc["position_world_m"], cc["look_at_world_m"])
        cam_kwargs = dict(
            K=K,
            T_w_c=T_w_c,
            port_type=cc["port_type"],
            port_distance_m=port_dist,
            port_glass_thickness_m=glass_t,
            n_air=float(media["n_air"]),
            n_glass=float(media["n_glass"]),
            n_water=float(media["n_water"]),
            dist_coeffs=dist,
        )
        # image_size is accepted once WP5.2 adds it to SubmergedCamera
        if "image_size" in SubmergedCamera.__dataclass_fields__:
            cam_kwargs["image_size"] = cam_img_size
        cams.append(SubmergedCamera(**cam_kwargs))
    return cams
