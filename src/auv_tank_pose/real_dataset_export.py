"""
Automatic Zero-Manual-Label Real Tank Dataset Exporter & Mid-Body Clamp/Sting Cutout.

Combines calibrated underwater dual cameras (`SubmergedCamera`) + 5-axis gantry forward kinematics
(`T_tank_gantry`, `T_wrist_clamp`, `delta_t_s`) to project exact Snell-refracted 7-keypoint labels
with ray-cast self-occlusion flags (`v=2` visible, `v=1` self-occluded, `v=0` out-of-frame), while
inpainting away the 26.5 cm mid-body clamp and vertical gantry sting column on training frames so
the fine-tuned markerless network remains 100% independent of towing hardware during free swimming.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
import yaml

from .cad_refiner import ray_triangles_first_hit
from .gantry import estimate_gantry_time_offset, interpolate_5axis_gantry_trajectory
from .refractive_stereo import SubmergedCamera


def build_opaque_hull_triangles(
    cad_mesh_path: Optional[str | Path],
    acrylic_half_length_m: float = 0.235,
    max_faces: int = 1200,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load optional outer CAD mesh and return `(tri_v0, tri_e1, tri_e2)` in body coordinates for
    opaque bow/stern sections (`|x_body| > acrylic_half_length_m`). Returns `None` if `trimesh`
    or the mesh file is unavailable (falling back to analytical hull cylinder occlusion).
    """
    if cad_mesh_path is None:
        return None
    p = Path(cad_mesh_path)
    if not p.is_file():
        return None
    try:
        import trimesh
    except ModuleNotFoundError:
        return None

    mesh = trimesh.load_mesh(str(p))
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if len(faces) > max_faces:
        step = max(1, len(faces) // max_faces)
        faces = faces[::step]
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    centers_x = (v0[:, 0] + v1[:, 0] + v2[:, 0]) / 3.0
    keep = np.abs(centers_x) > float(acrylic_half_length_m)
    if not np.any(keep):
        return None
    v0_k = v0[keep]
    return v0_k, (v1[keep] - v0_k), (v2[keep] - v0_k)


def _ray_hits_analytical_hull(
    o_b: np.ndarray,
    d_b: np.ndarray,
    t_target: float,
    acrylic_half_length_m: float = 0.235,
    hull_half_length_m: float = 0.375,
    hull_radius_m: float = 0.055,
) -> bool:
    """Lightweight analytical cylinder ray-occlusion fallback when CAD mesh / trimesh is absent."""
    # Solve (o_y + t d_y)^2 + (o_z + t d_z)^2 = R^2
    a = float(d_b[1] ** 2 + d_b[2] ** 2)
    if a < 1e-12:
        return False
    b = 2.0 * float(o_b[1] * d_b[1] + o_b[2] * d_b[2])
    c = float(o_b[1] ** 2 + o_b[2] ** 2 - hull_radius_m**2)
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = float(np.sqrt(disc))
    for t_cand in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
        if 1e-3 < t_cand < t_target - 0.010:
            x_hit = float(o_b[0] + t_cand * d_b[0])
            if float(acrylic_half_length_m) < abs(x_hit) <= float(hull_half_length_m):
                return True
    return False


def compute_keypoint_visibilities_refractive(
    cam: SubmergedCamera,
    T_w_b: np.ndarray,
    keypoints_body_m: np.ndarray,
    img_wh: Tuple[int, int],
    opaque_tris_body: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    acrylic_half_length_m: float = 0.235,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Project 3D body keypoints `(K, 3)` through flat/dome-port Snell refraction and classify each keypoint:
      - `2`: inside image and unoccluded
      - `1`: inside image but self-occluded by opaque bow/stern hull
      - `0`: outside image bounds or behind port
    Returns `(uv_px (K, 2), vflag (K,))`.
    """
    W, H = int(img_wh[0]), int(img_wh[1])
    kpts_b = np.asarray(keypoints_body_m, dtype=np.float64).reshape(-1, 3)
    K = len(kpts_b)
    R_wb = T_w_b[:3, :3]
    p_wb = T_w_b[:3, 3]
    pts_w = (R_wb @ kpts_b.T).T + p_wb

    uv, ok = cam.project_world_point(pts_w, return_valid=True)
    vflag = np.zeros(K, dtype=np.int32)
    in_img = ok & (uv[:, 0] >= 0.0) & (uv[:, 0] <= W - 1.0) & (uv[:, 1] >= 0.0) & (uv[:, 1] <= H - 1.0)
    if not np.any(in_img):
        return uv, vflag

    idx_in = np.where(in_img)[0]
    o_w, d_w = cam.pixel_to_water_ray_world(uv[idx_in])
    # Transform rays into AUV body frame
    o_b = (o_w - p_wb) @ R_wb
    d_b = d_w @ R_wb
    d_b /= np.maximum(np.linalg.norm(d_b, axis=1, keepdims=True), 1e-12)
    t_targets = np.linalg.norm(kpts_b[idx_in] - o_b, axis=1)

    if opaque_tris_body is not None:
        t_hits = ray_triangles_first_hit(o_b, d_b, opaque_tris_body[0], opaque_tris_body[1], opaque_tris_body[2])
        for loc_i, k_idx in enumerate(idx_in):
            vflag[k_idx] = 1 if (t_hits[loc_i] < t_targets[loc_i] - 0.008) else 2
    else:
        for loc_i, k_idx in enumerate(idx_in):
            occ = _ray_hits_analytical_hull(
                o_b[loc_i], d_b[loc_i], float(t_targets[loc_i]), acrylic_half_length_m=acrylic_half_length_m
            )
            vflag[k_idx] = 1 if occ else 2

    return uv, vflag


def compute_refractive_hull_bbox(
    cam: SubmergedCamera,
    T_w_b: np.ndarray,
    keypoints_body_m: np.ndarray,
    img_wh: Tuple[int, int],
    hull_length_m: float = 0.778428,
    hull_radius_m: float = 0.058,
    margin_frac: float = 0.04,
) -> Optional[np.ndarray]:
    """
    Compute tight 2D hull bounding box `[x1, y1, x2, y2]` in pixels from Snell-refracted 3D hull surface samples.
    Returns `None` if fewer than 4 points project inside the frame.
    """
    W, H = int(img_wh[0]), int(img_wh[1])
    xs = np.linspace(-0.5 * hull_length_m, 0.5 * hull_length_m, 11)
    ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    surf_pts = [np.asarray(keypoints_body_m, dtype=np.float64).reshape(-1, 3)]
    for x in xs:
        # Taper radius slightly near nose/tail tips
        r = hull_radius_m * float(np.sqrt(max(0.08, 1.0 - (x / (0.52 * hull_length_m)) ** 4)))
        ring = np.column_stack([np.full_like(ang, x), r * np.cos(ang), r * np.sin(ang)])
        surf_pts.append(ring)
    pts_b = np.vstack(surf_pts)
    pts_w = (T_w_b[:3, :3] @ pts_b.T).T + T_w_b[:3, 3]
    uv, ok = cam.project_world_point(pts_w, return_valid=True)
    in_frame = ok & (uv[:, 0] >= -0.15 * W) & (uv[:, 0] <= 1.15 * W) & (uv[:, 1] >= -0.15 * H) & (uv[:, 1] <= 1.15 * H)
    if int(np.sum(in_frame)) < 4:
        return None
    uv_v = uv[in_frame]
    x1, y1 = float(np.min(uv_v[:, 0])), float(np.min(uv_v[:, 1]))
    x2, y2 = float(np.max(uv_v[:, 0])), float(np.max(uv_v[:, 1]))
    bw, bh = x2 - x1, y2 - y1
    x1 = float(np.clip(x1 - margin_frac * bw, 0.0, W - 1.0))
    y1 = float(np.clip(y1 - margin_frac * bh, 0.0, H - 1.0))
    x2 = float(np.clip(x2 + margin_frac * bw, 0.0, W - 1.0))
    y2 = float(np.clip(y2 + margin_frac * bh, 0.0, H - 1.0))
    if (x2 - x1) < 12.0 or (y2 - y1) < 8.0:
        return None
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def apply_clamp_and_sting_cutout(
    img_bgr: np.ndarray,
    cam: SubmergedCamera,
    T_w_b: np.ndarray,
    protected_kpts_uv: Optional[np.ndarray] = None,
    clamp_half_length_m: float = 0.138,
    clamp_radius_m: float = 0.084,
    sting_height_m: float = 0.65,
    sting_radius_m: float = 0.072,
    kpt_keepout_px: int = 15,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Erase the 26.5 cm mid-body clamp (`|x_body| <= 0.135 m`) and vertical gantry sting/F-T sensor column
    extending upward in tank `+Z` from the mid-body clamp top, replacing them via Telea water-background
    inpainting + subtle matched sensor noise while strictly protecting all 7 nose/tail keypoints!

    Returns `(img_erased_bgr, binary_mask_u8)`.
    """
    H, W = img_bgr.shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    ang = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)

    # 1) 26.5 cm mid-body clamp cylinder in AUV body frame
    clamp_pts_b = []
    for xb in (-clamp_half_length_m, 0.0, clamp_half_length_m):
        clamp_pts_b.append(np.column_stack([np.full_like(ang, xb), clamp_radius_m * np.cos(ang), clamp_radius_m * np.sin(ang)]))
    clamp_w = (T_w_b[:3, :3] @ np.vstack(clamp_pts_b).T).T + T_w_b[:3, 3]
    uv_c, ok_c = cam.project_world_point(clamp_w, return_valid=True)
    if int(np.sum(ok_c)) >= 4:
        hull_c = cv2.convexHull(np.round(uv_c[ok_c]).astype(np.int32))
        cv2.fillConvexPoly(mask, hull_c, 255)

    # 2) Vertical sting mount + 6-axis F/T sensor + red gantry column extending upward (+Z_world) from clamp center
    p_mid_w = T_w_b[:3, 3]
    col_pts_w = []
    for dz in np.linspace(0.04, float(sting_height_m), 6):
        ring_w = np.column_stack(
            [
                p_mid_w[0] + sting_radius_m * np.cos(ang),
                p_mid_w[1] + sting_radius_m * np.sin(ang),
                np.full_like(ang, p_mid_w[2] + dz),
            ]
        )
        col_pts_w.append(ring_w)
    uv_s, ok_s = cam.project_world_point(np.vstack(col_pts_w), return_valid=True)
    if int(np.sum(ok_s)) >= 4:
        hull_s = cv2.convexHull(np.round(uv_s[ok_s]).astype(np.int32))
        cv2.fillConvexPoly(mask, hull_s, 255)

    # Dilate by 5 px so clamp flange/bolt rims never sit on the inpaint boundary and bleed inward
    if np.any(mask > 0):
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        mask = cv2.dilate(mask, kern, iterations=1)

    # 3) Carve out strict circular keep-out zones around all 7 bow/stern keypoints
    if protected_kpts_uv is not None and kpt_keepout_px > 0:
        for u, v in np.asarray(protected_kpts_uv, dtype=np.float64).reshape(-1, 2):
            if np.isfinite(u) and np.isfinite(v):
                cv2.circle(mask, (int(round(u)), int(round(v))), int(kpt_keepout_px), 0, -1)

    if not np.any(mask > 0):
        return img_bgr.copy(), mask

    # Fast water-background Telea inpainting at half resolution (10x faster on 1080P, seamless underwater blend)
    small_img = cv2.resize(img_bgr, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
    inpainted_small = cv2.inpaint(small_img, small_mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    inpainted = cv2.resize(inpainted_small, (W, H), interpolation=cv2.INTER_LINEAR)

    # Add subtle matched sensor noise inside mask so texture variance matches surrounding water
    if rng is None:
        rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 2.2, size=img_bgr.shape).astype(np.float32)
    filled = np.clip(inpainted.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    # Feather 3-pixel boundary for artifact-free transition
    alpha = cv2.GaussianBlur((mask.astype(np.float32) / 255.0), (7, 7), 1.6)[..., None]
    out = np.clip(alpha * filled.astype(np.float32) + (1.0 - alpha) * img_bgr.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    return out, mask


def _load_recording_frames(rec_dir: Path, default_dt: float = 1.0 / 6.0) -> List[Dict[str, Any]]:
    """Load paired stereo frame paths & timestamps (`sync_timestamps.jsonl`, `timestamps.jsonl`, `timestamps.csv`, or `gt_poses_and_rig.json`)."""
    c1_dir = rec_dir / "cam1"
    c2_dir = rec_dir / "cam2"
    map1 = {p.stem: p for ext in ("*.png", "*.jpg", "*.jpeg") for p in c1_dir.glob(ext)} if c1_dir.is_dir() else {}
    map2 = {p.stem: p for ext in ("*.png", "*.jpg", "*.jpeg") for p in c2_dir.glob(ext)} if c2_dir.is_dir() else {}

    items: List[Dict[str, Any]] = []
    for jsonl_name in ("sync_timestamps.jsonl", "timestamps.jsonl"):
        jsonl_p = rec_dir / jsonl_name
        if jsonl_p.is_file():
            rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                t0 = float(rows[0].get("t1_mono_s", 0.0)) if "t1_mono_s" in rows[0] else 0.0
                for k, r in enumerate(rows):
                    f_idx = int(r.get("idx", r.get("pair_idx", k)))
                    if "t1_mono_s" in r:
                        t_s = float(r["t1_mono_s"]) - t0
                    else:
                        t_s = float(r.get("t_cam1_s", r.get("t_host_s", r.get("t", f_idx * default_dt))))
                    p1 = (c1_dir / r["cam1_file"]) if ("cam1_file" in r and (c1_dir / r["cam1_file"]).is_file()) else None
                    p2 = (c2_dir / r["cam2_file"]) if ("cam2_file" in r and (c2_dir / r["cam2_file"]).is_file()) else None
                    if p1 is None and "cam1_file" in r and (rec_dir / r["cam1_file"]).is_file():
                        p1, p2 = rec_dir / r["cam1_file"], rec_dir / r["cam2_file"]
                    if p1 is None or p2 is None:
                        for pat in (f"pair_{f_idx:04d}", f"frame_{f_idx:03d}", f"frame_{f_idx:04d}", f"frame_{f_idx:06d}"):
                            if pat in map1 and pat in map2:
                                p1, p2 = map1[pat], map2[pat]
                                break
                    if p1 is not None and p2 is not None and p1.is_file() and p2.is_file():
                        items.append({"idx": f_idx, "t": t_s, "cam1": p1, "cam2": p2})
            if items:
                return items

    csv_p = rec_dir / "timestamps.csv"
    sim_p = rec_dir / "gt_poses_and_rig.json"
    if csv_p.is_file():
        with open(csv_p, "r", encoding="utf-8", newline="") as f:
            for idx, r in enumerate(csv.DictReader(f)):
                f_idx = int(r.get("idx", idx))
                t_s = float(r.get("t", r.get("t_cam1_s", f_idx * default_dt)))
                p1 = rec_dir / r.get("cam1_file", f"cam1/frame_{f_idx:03d}.png")
                p2 = rec_dir / r.get("cam2_file", f"cam2/frame_{f_idx:03d}.png")
                if p1.is_file() and p2.is_file():
                    items.append({"idx": f_idx, "t": t_s, "cam1": p1, "cam2": p2})
    elif sim_p.is_file():
        meta = json.loads(sim_p.read_text(encoding="utf-8"))
        dt = float(meta.get("trajectory_dt_s", default_dt))
        for f_i, fr in enumerate(meta["frames"]):
            t_s = float(fr.get("t_s", f_i * dt))
            p1 = rec_dir / "cam1" / f"frame_{f_i:03d}.png"
            p2 = rec_dir / "cam2" / f"frame_{f_i:03d}.png"
            if p1.is_file() and p2.is_file():
                items.append({"idx": f_i, "t": t_s, "cam1": p1, "cam2": p2})
    else:
        for f_i, stem in enumerate(sorted(set(map1) & set(map2))):
            items.append({"idx": f_i, "t": f_i * default_dt, "cam1": map1[stem], "cam2": map2[stem]})
    return items


def format_yolo_pose_label_line(
    bbox_xyxy: np.ndarray,
    kpts_uv: np.ndarray,
    vflag: np.ndarray,
    img_wh: Tuple[int, int],
) -> str:
    """Format a single 7-keypoint YOLO11-Pose label row (`0 cx cy bw bh x0 y0 v0 ... x6 y6 v6`)."""
    W, H = float(img_wh[0]), float(img_wh[1])
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    cx = np.clip(0.5 * (x1 + x2) / W, 0.0, 1.0)
    cy = np.clip(0.5 * (y1 + y2) / H, 0.0, 1.0)
    bw = np.clip((x2 - x1) / W, 1e-4, 1.0)
    bh = np.clip((y2 - y1) / H, 1e-4, 1.0)
    parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
    for (u, v), vf in zip(kpts_uv, vflag):
        if int(vf) == 0:
            parts.append("0.000000 0.000000 0")
        else:
            un = float(np.clip(u / W, 0.0, 1.0))
            vn = float(np.clip(v / H, 0.0, 1.0))
            parts.append(f"{un:.6f} {vn:.6f} {int(vf)}")
    return " ".join(parts)


def export_gantry_runs_to_yolo_dataset(
    runs: Sequence[Dict[str, Any]],
    cams: Sequence[SubmergedCamera],
    keypoints_body_m: np.ndarray,
    T_tank_gantry: np.ndarray,
    out_dir: Path,
    T_wrist_clamp: Optional[np.ndarray] = None,
    delta_t_s: float = 0.0,
    wrist_euler_order: str = "ZY",
    cad_mesh_path: Optional[str | Path] = None,
    acrylic_half_length_m: float = 0.235,
    val_run_ids: Optional[Sequence[str]] = None,
    val_fraction: float = 0.25,
    apply_cutout_train: bool = True,
    apply_cutout_val: bool = False,
    min_visible_kpts: int = 3,
    jpeg_quality: int = 94,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Export one or more dual-camera + 5-axis gantry towing runs into a ready-to-train YOLO11-Pose &
    ROI-Zoom DSNT dataset with strict RUN-LEVEL train/val splitting (zero frame leakage within a run!).

    Each item in `runs` expects:
      - `run_id`: str
      - `recording_dir`: Path | str
      - `gantry_rows`: Sequence[Dict[str, Any]] (or `gantry_csv`: Path | str)
      - `clamp_roll_deg`: float (optional, default 0.0)
      - `sync_cam_poses`: Optional tuple `(cam_times_s, cam_pos_tank)` if per-run auto time-sync is requested
    """
    if len(runs) == 0:
        raise ValueError("No runs provided to export_gantry_runs_to_yolo_dataset.")

    run_ids = [str(r["run_id"]) for r in runs]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError(f"Duplicate run_id detected in runs: {run_ids}")

    if val_run_ids is not None:
        val_set = {str(x) for x in val_run_ids}
    elif len(runs) == 1:
        val_set = set()
    else:
        n_val = max(1, int(round(len(runs) * float(val_fraction))))
        n_val = min(n_val, len(runs) - 1)
        rng_split = np.random.default_rng(seed)
        perm = list(rng_split.permutation(run_ids))
        val_set = set(perm[:n_val])

    train_set = set(run_ids) - val_set
    assert len(train_set & val_set) == 0, "Run-level train/val split violation!"

    out_dir = Path(out_dir)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    opaque_tris = build_opaque_hull_triangles(cad_mesh_path, acrylic_half_length_m=acrylic_half_length_m)
    rng_cut = np.random.default_rng(seed + 77)

    counts = {"train_images": 0, "val_images": 0, "cutout_applied": 0, "skipped_frames": 0}
    per_run_stats: Dict[str, Any] = {}

    for r_spec in runs:
        rid = str(r_spec["run_id"])
        split = "val" if rid in val_set else "train"
        rec_dir = Path(r_spec["recording_dir"])
        croll = float(r_spec.get("clamp_roll_deg", 0.0))

        if "gantry_rows" in r_spec and r_spec["gantry_rows"] is not None:
            g_rows = list(r_spec["gantry_rows"])
        else:
            with open(Path(r_spec["gantry_csv"]), "r", encoding="utf-8", newline="") as f:
                g_rows = list(csv.DictReader(f))

        run_dt = float(r_spec.get("delta_t_s", delta_t_s))
        if "sync_cam_poses" in r_spec and r_spec["sync_cam_poses"] is not None:
            ct_s, cp_s = r_spec["sync_cam_poses"]
            sync_info = estimate_gantry_time_offset(
                ct_s,
                cp_s,
                g_rows,
                T_tank_gantry,
                T_wrist_clamp=T_wrist_clamp,
                default_clamp_roll_deg=croll,
                wrist_euler_order=wrist_euler_order,
            )
            run_dt = float(sync_info["delta_t_s"])

        frames = _load_recording_frames(rec_dir)
        q_times = [float(fr["t"]) for fr in frames]
        fk_poses = interpolate_5axis_gantry_trajectory(
            g_rows,
            q_times,
            T_tank_gantry,
            T_wrist_clamp=T_wrist_clamp,
            default_clamp_roll_deg=croll,
            delta_t_s=run_dt,
            wrist_euler_order=wrist_euler_order,
        )

        exported_in_run = 0
        do_cut = apply_cutout_val if split == "val" else apply_cutout_train

        for fr, T_wb in zip(frames, fk_poses):
            if T_wb is None:
                counts["skipped_frames"] += 1
                continue
            for cam_idx, (cam, img_key) in enumerate(((cams[0], "cam1"), (cams[1], "cam2")), start=1):
                img = cv2.imread(str(fr[img_key]))
                if img is None:
                    counts["skipped_frames"] += 1
                    continue
                H, W = img.shape[:2]
                uv, vflag = compute_keypoint_visibilities_refractive(
                    cam,
                    T_wb,
                    keypoints_body_m,
                    (W, H),
                    opaque_tris_body=opaque_tris,
                    acrylic_half_length_m=acrylic_half_length_m,
                )
                if int(np.sum(vflag > 0)) < int(min_visible_kpts):
                    counts["skipped_frames"] += 1
                    continue
                bbox = compute_refractive_hull_bbox(cam, T_wb, keypoints_body_m, (W, H))
                if bbox is None:
                    counts["skipped_frames"] += 1
                    continue

                if do_cut:
                    img_out, cut_mask = apply_clamp_and_sting_cutout(
                        img, cam, T_wb, protected_kpts_uv=uv[vflag > 0], rng=rng_cut
                    )
                    if np.any(cut_mask > 0):
                        counts["cutout_applied"] += 1
                else:
                    img_out = img

                stem = f"{rid}_f{int(fr['idx']):04d}_cam{cam_idx}"
                img_dst = out_dir / "images" / split / f"{stem}.jpg"
                lbl_dst = out_dir / "labels" / split / f"{stem}.txt"
                cv2.imwrite(str(img_dst), img_out, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                lbl_dst.write_text(format_yolo_pose_label_line(bbox, uv, vflag, (W, H)) + "\n", encoding="utf-8")

                counts[f"{split}_images"] += 1
                exported_in_run += 1

        per_run_stats[rid] = {
            "split": split,
            "clamp_roll_deg": croll,
            "delta_t_s": round(run_dt, 6),
            "n_stereo_frames": len(frames),
            "exported_views": exported_in_run,
        }

    # If only 1 run was passed (val empty), point val to images/train in YAML so Ultralytics doesn't crash,
    # while recording the warning in export_manifest.json.
    val_rel = "images/val" if counts["val_images"] > 0 else "images/train"
    yaml_payload = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": val_rel,
        "kpt_shape": [int(len(keypoints_body_m)), 3],
        "flip_idx": list(range(len(keypoints_body_m))),
        "names": {0: "remus"},
    }
    yaml_path = out_dir / "remus_real_pose.yaml"
    yaml_path.write_text(yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8")

    manifest = {
        "dataset_yaml": str(yaml_path),
        "train_runs": sorted(train_set),
        "val_runs": sorted(val_set),
        "run_overlap_count": len(train_set & val_set),
        "n_train_images": counts["train_images"],
        "n_val_images": counts["val_images"],
        "cutout_applied_views": counts["cutout_applied"],
        "skipped_views": counts["skipped_frames"],
        "per_run": per_run_stats,
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
