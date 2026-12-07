"""Gantry-to-tank rigid registration (Kabsch) and field evaluation utilities (WP8.2)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from scipy.spatial.transform import Rotation


def register_gantry_kabsch(
    gantry_xyz: np.ndarray,
    tank_xyz: np.ndarray,
    check_scale: bool = True,
    max_rms_mm: float = 3.0,
    min_stations: int = 8,
    min_planarity_sv_m: float = 0.05,
) -> Dict[str, Any]:
    """
    Solve rigid `T_tank_gantry` (`p_tank ≈ R @ p_gantry + t`, scale = 1.0, det(R) = +1) via Kabsch SVD,
    with optional Umeyama similarity scale check for encoder calibration verification (WP8.2).
    """
    pg = np.asarray(gantry_xyz, dtype=np.float64).reshape(-1, 3)
    pt = np.asarray(tank_xyz, dtype=np.float64).reshape(-1, 3)
    if len(pg) != len(pt) or len(pg) < 3:
        raise ValueError(f"Need >=3 matched 3D stations, got {len(pg)} gantry vs {len(pt)} tank.")

    cg = np.mean(pg, axis=0)
    ct = np.mean(pt, axis=0)
    Xg = pg - cg
    Xt = pt - ct

    # Planarity check via singular values of centered gantry coordinates
    sv = np.linalg.svd(Xg, compute_uv=False)
    is_non_coplanar = bool(len(sv) == 3 and float(sv[2]) >= float(min_planarity_sv_m))

    # Kabsch rigid rotation R maximizing tr(R @ H) where H = Xg^T @ Xt
    H = Xg.T @ Xt
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    R = Vt.T @ D @ U.T
    t = ct - R @ cg

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t

    pred = pg @ R.T + t
    res_vec = pred - pt
    res_mm = np.linalg.norm(res_vec, axis=1) * 1000.0
    rms_mm = float(np.sqrt(np.mean(res_mm**2)))
    max_err_mm = float(np.max(res_mm))

    scale_est = None
    scale_rms_mm = None
    if check_scale:
        var_g = float(np.sum(Xg**2))
        if var_g > 1e-12:
            # Umeyama optimal similarity scale s = sum(S * diag(D)) / sum(||Xg||^2)
            s_opt = float(np.sum(S * np.diag(D)) / var_g)
            t_s = ct - s_opt * (R @ cg)
            pred_s = s_opt * (pg @ R.T) + t_s
            scale_est = round(s_opt, 6)
            scale_rms_mm = round(float(np.sqrt(np.mean(np.sum((pred_s - pt) ** 2, axis=1))) * 1000.0), 4)

    passed_gate = bool(len(pg) >= int(min_stations) and is_non_coplanar and rms_mm <= float(max_rms_mm))
    return {
        "T_tank_gantry": T,
        "R_tank_gantry": R,
        "t_tank_gantry": t,
        "n_stations": len(pg),
        "is_non_coplanar": is_non_coplanar,
        "smallest_singular_value_m": round(float(sv[2]) if len(sv) == 3 else 0.0, 5),
        "per_station_residual_mm": [round(float(v), 4) for v in res_mm],
        "rms_mm": round(rms_mm, 4),
        "max_residual_mm": round(max_err_mm, 4),
        "estimated_scale": scale_est,
        "similarity_rms_mm": scale_rms_mm,
        "tank_to_gantry_transform_calibrated": passed_gate,
    }


def evaluate_poses_vs_gantry(
    pose_rows: Sequence[Dict[str, Any]],
    gantry_rows: Sequence[Dict[str, Any]],
    T_tank_gantry: np.ndarray,
    inclinometer_roll_deg: Optional[float] = None,
    inclinometer_pitch_deg: Optional[float] = None,
    max_time_diff_s: float = 0.10,
) -> Dict[str, Any]:
    """
    Compare estimated poses (from `poses.csv`) against gantry positions transformed by `T_tank_gantry`
    and optional fixed-sting inclinometer (roll, pitch) attitude truth (WP8.2).
    """
    T_tg = np.asarray(T_tank_gantry, dtype=np.float64)
    g_by_idx: Dict[int, np.ndarray] = {}
    g_times: List[float] = []
    g_pts_tank: List[np.ndarray] = []

    for gr in gantry_rows:
        p_g = np.array([float(gr["x_g"]), float(gr["y_g"]), float(gr["z_g"])], dtype=np.float64)
        p_t = T_tg[:3, :3] @ p_g + T_tg[:3, 3]
        if "idx" in gr and str(gr["idx"]).strip() != "":
            g_by_idx[int(gr["idx"])] = p_t
        if "t" in gr and str(gr["t"]).strip() != "":
            g_times.append(float(gr["t"]))
            g_pts_tank.append(p_t)

    g_times_arr = np.asarray(g_times, dtype=np.float64) if g_times else None
    per_method: Dict[str, Dict[str, List[float]]] = {}

    for pr in pose_rows:
        if str(pr.get("success", "")).lower() not in ("true", "1"):
            continue
        method = str(pr.get("method", "unknown"))
        p_gt_tank = None
        if "idx" in pr and int(pr["idx"]) in g_by_idx:
            p_gt_tank = g_by_idx[int(pr["idx"])]
        elif g_times_arr is not None and len(g_times_arr) > 0 and "t" in pr:
            t_val = float(pr["t"])
            k = int(np.argmin(np.abs(g_times_arr - t_val)))
            if abs(g_times_arr[k] - t_val) <= float(max_time_diff_s):
                p_gt_tank = g_pts_tank[k]
        if p_gt_tank is None:
            continue

        p_est = np.array([float(pr["x"]), float(pr["y"]), float(pr["z"])], dtype=np.float64)
        if not np.all(np.isfinite(p_est)):
            continue
        pos_mm = float(np.linalg.norm(p_est - p_gt_tank) * 1000.0)
        b = per_method.setdefault(method, {"pos_mm": [], "roll_err_deg": [], "pitch_err_deg": []})
        b["pos_mm"].append(pos_mm)

        if inclinometer_roll_deg is not None or inclinometer_pitch_deg is not None:
            q = np.array([float(pr["qx"]), float(pr["qy"]), float(pr["qz"]), float(pr["qw"])], dtype=np.float64)
            if np.all(np.isfinite(q)) and np.linalg.norm(q) > 1e-6:
                rpy = Rotation.from_quat(q).as_euler("xyz", degrees=True)
                if inclinometer_roll_deg is not None:
                    b["roll_err_deg"].append(float(abs((rpy[0] - inclinometer_roll_deg + 180.0) % 360.0 - 180.0)))
                if inclinometer_pitch_deg is not None:
                    b["pitch_err_deg"].append(float(abs((rpy[1] - inclinometer_pitch_deg + 180.0) % 360.0 - 180.0)))

    summary: Dict[str, Any] = {}
    for m, d in per_method.items():
        pa = np.asarray(d["pos_mm"], dtype=np.float64)
        entry: Dict[str, Any] = {
            "n_matched": len(pa),
            "pos_mean_mm": round(float(np.mean(pa)), 3),
            "pos_median_mm": round(float(np.median(pa)), 3),
            "pos_p95_mm": round(float(np.percentile(pa, 95)), 3),
            "pos_max_mm": round(float(np.max(pa)), 3),
        }
        if d["roll_err_deg"]:
            ra = np.asarray(d["roll_err_deg"], dtype=np.float64)
            entry["roll_median_deg"] = round(float(np.median(ra)), 3)
            entry["roll_p95_deg"] = round(float(np.percentile(ra, 95)), 3)
        if d["pitch_err_deg"]:
            pta = np.asarray(d["pitch_err_deg"], dtype=np.float64)
            entry["pitch_median_deg"] = round(float(np.median(pta)), 3)
            entry["pitch_p95_deg"] = round(float(np.percentile(pta, 95)), 3)
        summary[m] = entry
    return summary
