"""Gantry-to-tank rigid registration (3-axis Kabsch & 5-axis wrist hand-eye), time sync, and 6-DoF evaluation (WP8.2+)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation, Slerp


def _project_so3(M: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(M)
    d = float(np.linalg.det(U @ Vt))
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    return U @ D @ Vt


def _rot_err_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def wrist_rotation_matrix(
    yaw_deg: float,
    pitch_deg: float,
    wrist_euler_order: str = "ZY",
) -> np.ndarray:
    """
    Compute 2-axis underwater servo wrist rotation matrix `R_gantry_wrist`.
      - `"ZY"` (default, matching Westlake i4-FSI vertical yaw shaft -> lower pitch clevis): `Rz(yaw) @ Ry(pitch)`
      - `"YZ"`: `Ry(pitch) @ Rz(yaw)`
    """
    order = wrist_euler_order.upper()
    if order == "ZY":
        return Rotation.from_euler("ZY", [float(yaw_deg), float(pitch_deg)], degrees=True).as_matrix()
    if order == "YZ":
        return Rotation.from_euler("YZ", [float(pitch_deg), float(yaw_deg)], degrees=True).as_matrix()
    raise ValueError(f"Unsupported wrist_euler_order='{wrist_euler_order}'; expected 'ZY' or 'YZ'.")


def forward_kinematics_5axis_gantry(
    T_tank_gantry: np.ndarray,
    x_g: float,
    y_g: float,
    z_g: float,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    T_wrist_clamp: Optional[np.ndarray] = None,
    clamp_roll_deg: float = 0.0,
    wrist_euler_order: str = "ZY",
) -> np.ndarray:
    """
    Full 5-axis gantry + 2-axis servo wrist + manual mid-body clamp roll forward kinematics:
      T_{tank <- body} = T_{tank <- gantry} * Trans(x_g, y_g, z_g) * R_wrist(yaw, pitch) * T_{wrist <- clamp} * Rx(clamp_roll)
    """
    T_tg = np.asarray(T_tank_gantry, dtype=np.float64)
    T_gw = np.eye(4, dtype=np.float64)
    T_gw[:3, :3] = wrist_rotation_matrix(yaw_deg, pitch_deg, wrist_euler_order=wrist_euler_order)
    T_gw[:3, 3] = np.array([float(x_g), float(y_g), float(z_g)], dtype=np.float64)

    T_wc = np.eye(4, dtype=np.float64) if T_wrist_clamp is None else np.asarray(T_wrist_clamp, dtype=np.float64)
    T_cb = np.eye(4, dtype=np.float64)
    if abs(float(clamp_roll_deg)) > 1e-12:
        T_cb[:3, :3] = Rotation.from_euler("x", float(clamp_roll_deg), degrees=True).as_matrix()
    return T_tg @ T_gw @ T_wc @ T_cb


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


def calibrate_5axis_gantry_hand_eye(
    gantry_xyz: np.ndarray,
    yaw_deg: Sequence[float],
    pitch_deg: Sequence[float],
    T_tank_body_obs: Sequence[np.ndarray],
    clamp_roll_deg: Optional[Sequence[float]] = None,
    wrist_euler_order: str = "ZY",
    max_pos_rms_mm: float = 3.0,
    max_rot_rms_deg: float = 0.50,
    min_stations: int = 10,
    min_planarity_sv_m: float = 0.05,
    min_wrist_span_deg: float = 8.0,
) -> Dict[str, Any]:
    """
    Jointly calibrate `T_tank_gantry` (base frame) and `T_wrist_clamp` (2-axis wrist + F/T sensor lever arm
    to AUV body origin) for a 5-axis intelligent towing tank gantry (`XYZ + Yaw/Pitch + manual clamp Roll`).

    Uses a 6-step alternating closed-form initializer (Kabsch + linear lever-arm least squares + SO(3) SVD)
    followed by joint 12-DoF Lie-algebra nonlinear least-squares refinement (`soft_l1`).
    """
    pg = np.asarray(gantry_xyz, dtype=np.float64).reshape(-1, 3)
    N = len(pg)
    yaws = np.asarray(yaw_deg, dtype=np.float64).reshape(N)
    pitches = np.asarray(pitch_deg, dtype=np.float64).reshape(N)
    rolls = np.zeros(N, dtype=np.float64) if clamp_roll_deg is None else np.asarray(clamp_roll_deg, dtype=np.float64).reshape(N)
    if len(T_tank_body_obs) != N or N < 6:
        raise ValueError(f"Need >=6 matched 6-DoF stations for 5-axis hand-eye calibration, got {N}.")

    pt = np.zeros((N, 3), dtype=np.float64)
    A_rot = np.zeros((N, 3, 3), dtype=np.float64)
    Rw_list = np.zeros((N, 3, 3), dtype=np.float64)
    for i in range(N):
        Ti = np.asarray(T_tank_body_obs[i], dtype=np.float64)
        pt[i] = Ti[:3, 3]
        Rx_inv = Rotation.from_euler("x", -float(rolls[i]), degrees=True).as_matrix()
        A_rot[i] = Ti[:3, :3] @ Rx_inv
        Rw_list[i] = wrist_rotation_matrix(float(yaws[i]), float(pitches[i]), wrist_euler_order=wrist_euler_order)

    # Check spatial non-coplanarity & wrist angular excitation
    sv_xyz = np.linalg.svd(pg - np.mean(pg, axis=0), compute_uv=False)
    is_non_coplanar = bool(len(sv_xyz) == 3 and float(sv_xyz[2]) >= float(min_planarity_sv_m))
    yaw_span = float(np.ptp(yaws))
    pitch_span = float(np.ptp(pitches))
    wrist_observable = bool(yaw_span >= float(min_wrist_span_deg) and pitch_span >= float(min_wrist_span_deg))

    # Stage 1: Alternating closed-form initialization
    R_tg = register_gantry_kabsch(pg, pt, check_scale=False)["R_tank_gantry"]
    t_tg = np.zeros(3, dtype=np.float64)
    t_wc = np.zeros(3, dtype=np.float64)
    R_wc = np.eye(3, dtype=np.float64)

    for _ in range(6):
        # Solve linear system [I_3, R_tg @ Rw_i] [t_tg; t_wc] = pt_i - R_tg @ pg_i
        M_lin = np.zeros((3 * N, 6), dtype=np.float64)
        b_lin = np.zeros(3 * N, dtype=np.float64)
        for i in range(N):
            M_lin[3 * i : 3 * i + 3, :3] = np.eye(3)
            M_lin[3 * i : 3 * i + 3, 3:] = R_tg @ Rw_list[i]
            b_lin[3 * i : 3 * i + 3] = pt[i] - R_tg @ pg[i]
        if yaw_span >= 3.0 or pitch_span >= 3.0:
            # Tiny Tikhonov damping on lever arm handles partial-axis excitation gracefully
            reg = np.diag([0.0, 0.0, 0.0, 1e-6, 1e-6, 1e-6])
            sol = np.linalg.solve(M_lin.T @ M_lin + reg, M_lin.T @ b_lin)
            t_tg, t_wc = sol[:3], sol[3:]
        else:
            t_wc = np.zeros(3, dtype=np.float64)
            t_tg = np.mean(pt - pg @ R_tg.T, axis=0)

        # Update R_wc via SO(3) projection of sum_i (Rw_i^T R_tg^T A_i)
        acc_wc = np.zeros((3, 3), dtype=np.float64)
        for i in range(N):
            acc_wc += Rw_list[i].T @ R_tg.T @ A_rot[i]
        R_wc = _project_so3(acc_wc)

        # Update R_tg using lever-arm-compensated wrist positions & orientation predictions
        pt_wrist = np.array([pt[i] - R_tg @ (Rw_list[i] @ t_wc) for i in range(N)])
        Xg = pg - np.mean(pg, axis=0)
        Xt = pt_wrist - np.mean(pt_wrist, axis=0)
        H = Xg.T @ Xt
        for i in range(N):
            B_pred = Rw_list[i] @ R_wc
            H += 0.25 * (B_pred @ A_rot[i].T)
        R_tg = _project_so3(H.T)

    # Stage 2: Joint 12-DoF Lie-algebra nonlinear least squares (6 or 12 params depending on wrist observability)
    R_tg0, t_tg0, R_wc0, t_wc0 = R_tg.copy(), t_tg.copy(), R_wc.copy(), t_wc.copy()
    rot_weight_m_per_rad = 0.25  # 1 deg (~0.0175 rad) <-> ~4.4 mm balanced metrology weight

    def _unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dR_tg = Rotation.from_rotvec(x[0:3]).as_matrix()
        dt_tg = x[3:6]
        dR_wc = Rotation.from_rotvec(x[6:9]).as_matrix()
        dt_wc = x[9:12] if wrist_observable else np.zeros(3, dtype=np.float64)
        T_tg_cur = np.eye(4, dtype=np.float64)
        T_tg_cur[:3, :3] = R_tg0 @ dR_tg
        T_tg_cur[:3, 3] = t_tg0 + dt_tg
        T_wc_cur = np.eye(4, dtype=np.float64)
        T_wc_cur[:3, :3] = R_wc0 @ dR_wc
        T_wc_cur[:3, 3] = t_wc0 + dt_wc
        return T_tg_cur, T_wc_cur

    def _residuals(x: np.ndarray) -> np.ndarray:
        T_tg_c, T_wc_c = _unpack(x)
        res = np.empty(6 * N, dtype=np.float64)
        for i in range(N):
            T_pred = forward_kinematics_5axis_gantry(
                T_tg_c,
                pg[i, 0],
                pg[i, 1],
                pg[i, 2],
                yaw_deg=yaws[i],
                pitch_deg=pitches[i],
                T_wrist_clamp=T_wc_c,
                clamp_roll_deg=rolls[i],
                wrist_euler_order=wrist_euler_order,
            )
            res[6 * i : 6 * i + 3] = T_pred[:3, 3] - pt[i]
            R_obs = A_rot[i] @ Rotation.from_euler("x", float(rolls[i]), degrees=True).as_matrix()
            rvec = Rotation.from_matrix(T_pred[:3, :3].T @ R_obs).as_rotvec()
            res[6 * i + 3 : 6 * i + 6] = rot_weight_m_per_rad * rvec
        return res

    x_init = np.zeros(12 if wrist_observable else 9, dtype=np.float64)
    opt = least_squares(_residuals, x_init, method="trf", loss="soft_l1", f_scale=0.003, max_nfev=400)
    T_tg_opt, T_wc_opt = _unpack(opt.x)

    pos_err_mm = np.zeros(N, dtype=np.float64)
    rot_err_deg = np.zeros(N, dtype=np.float64)
    for i in range(N):
        T_pred = forward_kinematics_5axis_gantry(
            T_tg_opt,
            pg[i, 0],
            pg[i, 1],
            pg[i, 2],
            yaw_deg=yaws[i],
            pitch_deg=pitches[i],
            T_wrist_clamp=T_wc_opt,
            clamp_roll_deg=rolls[i],
            wrist_euler_order=wrist_euler_order,
        )
        pos_err_mm[i] = float(np.linalg.norm(T_pred[:3, 3] - pt[i]) * 1000.0)
        R_obs = A_rot[i] @ Rotation.from_euler("x", float(rolls[i]), degrees=True).as_matrix()
        rot_err_deg[i] = _rot_err_deg(T_pred[:3, :3], R_obs)

    rms_mm = float(np.sqrt(np.mean(pos_err_mm**2)))
    rot_rms_deg = float(np.sqrt(np.mean(rot_err_deg**2)))
    passed_gate = bool(
        N >= int(min_stations)
        and is_non_coplanar
        and wrist_observable
        and rms_mm <= float(max_pos_rms_mm)
        and rot_rms_deg <= float(max_rot_rms_deg)
    )
    return {
        "mode": "5axis_hand_eye",
        "wrist_euler_order": wrist_euler_order.upper(),
        "T_tank_gantry": T_tg_opt,
        "T_wrist_clamp": T_wc_opt,
        "n_stations": N,
        "is_non_coplanar": is_non_coplanar,
        "smallest_singular_value_m": round(float(sv_xyz[2]) if len(sv_xyz) == 3 else 0.0, 5),
        "yaw_span_deg": round(yaw_span, 3),
        "pitch_span_deg": round(pitch_span, 3),
        "wrist_lever_arm_observable": wrist_observable,
        "lever_arm_wrist_to_body_m": [round(float(v), 5) for v in T_wc_opt[:3, 3]],
        "rms_mm": round(rms_mm, 4),
        "max_residual_mm": round(float(np.max(pos_err_mm)), 4),
        "rot_rms_deg": round(rot_rms_deg, 4),
        "max_rot_residual_deg": round(float(np.max(rot_err_deg)), 4),
        "per_station_residual_mm": [round(float(v), 4) for v in pos_err_mm],
        "per_station_rot_residual_deg": [round(float(v), 4) for v in rot_err_deg],
        "tank_to_gantry_transform_calibrated": passed_gate,
        "five_axis_hand_eye_calibrated": passed_gate,
    }


def interpolate_5axis_gantry_trajectory(
    gantry_rows: Sequence[Dict[str, Any]],
    query_times_s: Sequence[float],
    T_tank_gantry: np.ndarray,
    T_wrist_clamp: Optional[np.ndarray] = None,
    default_clamp_roll_deg: float = 0.0,
    delta_t_s: float = 0.0,
    wrist_euler_order: str = "ZY",
    max_extrap_s: float = 0.05,
) -> List[Optional[np.ndarray]]:
    """
    Evaluate continuous 6-DoF gantry ground-truth poses `T_{tank <- body}(t_cam + delta_t_s)` via linear position
    interpolation and exact SO(3) SLERP over the gantry encoder log.
    Returns `None` for query timestamps outside `[t_min - max_extrap_s, t_max + max_extrap_s]`.
    """
    parsed: List[Tuple[float, np.ndarray]] = []
    for gr in gantry_rows:
        if "t" not in gr or str(gr["t"]).strip() == "":
            continue
        t_val = float(gr["t"])
        xg, yg, zg = float(gr["x_g"]), float(gr["y_g"]), float(gr["z_g"])
        yaw = float(gr.get("yaw_deg", 0.0) or 0.0)
        pitch = float(gr.get("pitch_deg", 0.0) or 0.0)
        croll = (
            float(gr["clamp_roll_deg"])
            if ("clamp_roll_deg" in gr and str(gr["clamp_roll_deg"]).strip() != "")
            else float(default_clamp_roll_deg)
        )
        T_wb = forward_kinematics_5axis_gantry(
            T_tank_gantry,
            xg,
            yg,
            zg,
            yaw_deg=yaw,
            pitch_deg=pitch,
            T_wrist_clamp=T_wrist_clamp,
            clamp_roll_deg=croll,
            wrist_euler_order=wrist_euler_order,
        )
        parsed.append((t_val, T_wb))

    if not parsed:
        raise ValueError("gantry_rows contains no valid timestamp column 't'.")
    parsed.sort(key=lambda item: item[0])

    # Deduplicate identical timestamps
    t_list: List[float] = []
    pos_list: List[np.ndarray] = []
    rot_mats: List[np.ndarray] = []
    for t_val, T_wb in parsed:
        if t_list and abs(t_val - t_list[-1]) < 1e-9:
            continue
        t_list.append(t_val)
        pos_list.append(T_wb[:3, 3])
        rot_mats.append(T_wb[:3, :3])

    t_arr = np.asarray(t_list, dtype=np.float64)
    pos_arr = np.asarray(pos_list, dtype=np.float64)
    slerp = Slerp(t_arr, Rotation.from_matrix(np.asarray(rot_mats, dtype=np.float64))) if len(t_arr) >= 2 else None

    out: List[Optional[np.ndarray]] = []
    for t_q in query_times_s:
        tg = float(t_q) + float(delta_t_s)
        if tg < t_arr[0] - float(max_extrap_s) or tg > t_arr[-1] + float(max_extrap_s):
            out.append(None)
            continue
        tg_clamped = float(np.clip(tg, t_arr[0], t_arr[-1]))
        T_interp = np.eye(4, dtype=np.float64)
        if len(t_arr) == 1:
            T_interp[:3, 3] = pos_arr[0]
            T_interp[:3, :3] = rot_mats[0]
        else:
            for ax in range(3):
                T_interp[ax, 3] = float(np.interp(tg_clamped, t_arr, pos_arr[:, ax]))
            assert slerp is not None
            T_interp[:3, :3] = slerp([tg_clamped]).as_matrix()[0]
        out.append(T_interp)
    return out


def estimate_gantry_time_offset(
    cam_times_s: Sequence[float],
    cam_pos_tank: np.ndarray,
    gantry_rows: Sequence[Dict[str, Any]],
    T_tank_gantry: np.ndarray,
    T_wrist_clamp: Optional[np.ndarray] = None,
    default_clamp_roll_deg: float = 0.0,
    wrist_euler_order: str = "ZY",
    search_range_s: Tuple[float, float] = (-0.60, 0.60),
) -> Dict[str, Any]:
    """
    Estimate sub-millisecond transport offset `delta_t_s` (`t_gantry = t_cam + delta_t_s`) aligning
    dual-camera 3D positions `cam_pos_tank(t_cam)` to 5-axis gantry trajectory positions.
    """
    ct = np.asarray(cam_times_s, dtype=np.float64).reshape(-1)
    cp = np.asarray(cam_pos_tank, dtype=np.float64).reshape(-1, 3)
    valid_mask = np.isfinite(ct) & np.all(np.isfinite(cp), axis=1)
    ct = ct[valid_mask]
    cp = cp[valid_mask]
    if len(ct) < 5:
        raise ValueError(f"Need >=5 valid camera pose samples to estimate gantry time offset, got {len(ct)}.")

    def _cost(dt_val: float) -> float:
        poses_fk = interpolate_5axis_gantry_trajectory(
            gantry_rows,
            ct,
            T_tank_gantry,
            T_wrist_clamp=T_wrist_clamp,
            default_clamp_roll_deg=default_clamp_roll_deg,
            delta_t_s=float(dt_val),
            wrist_euler_order=wrist_euler_order,
            max_extrap_s=0.0,
        )
        errs_sq = []
        for p_vis, T_fk in zip(cp, poses_fk):
            if T_fk is not None:
                d = float(np.linalg.norm(p_vis - T_fk[:3, 3]))
                # Pseudo-Huber loss with delta = 25 mm for outlier robustness
                delta = 0.025
                errs_sq.append((delta**2) * (np.sqrt(1.0 + (d / delta) ** 2) - 1.0))
        if len(errs_sq) < max(4, len(ct) // 3):
            return 1e6
        return float(np.mean(errs_sq))

    lo, hi = float(search_range_s[0]), float(search_range_s[1])
    grid = np.linspace(lo, hi, int(max(41, round((hi - lo) / 0.005) + 1)))
    costs = np.array([_cost(float(g)) for g in grid], dtype=np.float64)
    best_i = int(np.argmin(costs))
    b_lo = float(grid[max(0, best_i - 2)])
    b_hi = float(grid[min(len(grid) - 1, best_i + 2)])
    res = minimize_scalar(_cost, bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-5})
    dt_best = float(res.x)

    poses_zero = interpolate_5axis_gantry_trajectory(
        gantry_rows,
        ct,
        T_tank_gantry,
        T_wrist_clamp=T_wrist_clamp,
        default_clamp_roll_deg=default_clamp_roll_deg,
        delta_t_s=0.0,
        wrist_euler_order=wrist_euler_order,
        max_extrap_s=0.02,
    )
    poses_opt = interpolate_5axis_gantry_trajectory(
        gantry_rows,
        ct,
        T_tank_gantry,
        T_wrist_clamp=T_wrist_clamp,
        default_clamp_roll_deg=default_clamp_roll_deg,
        delta_t_s=dt_best,
        wrist_euler_order=wrist_euler_order,
        max_extrap_s=0.02,
    )
    err0 = [float(np.linalg.norm(p - T[:3, 3]) * 1000.0) for p, T in zip(cp, poses_zero) if T is not None]
    err1 = [float(np.linalg.norm(p - T[:3, 3]) * 1000.0) for p, T in zip(cp, poses_opt) if T is not None]

    return {
        "delta_t_s": round(dt_best, 6),
        "delta_t_ms": round(dt_best * 1000.0, 3),
        "n_matched_samples": len(err1),
        "rms_before_sync_mm": round(float(np.sqrt(np.mean(np.square(err0)))), 3) if err0 else None,
        "rms_after_sync_mm": round(float(np.sqrt(np.mean(np.square(err1)))), 3) if err1 else None,
        "median_after_sync_mm": round(float(np.median(err1)), 3) if err1 else None,
    }


def evaluate_poses_vs_gantry(
    pose_rows: Sequence[Dict[str, Any]],
    gantry_rows: Sequence[Dict[str, Any]],
    T_tank_gantry: np.ndarray,
    inclinometer_roll_deg: Optional[float] = None,
    inclinometer_pitch_deg: Optional[float] = None,
    max_time_diff_s: float = 0.10,
    T_wrist_clamp: Optional[np.ndarray] = None,
    default_clamp_roll_deg: float = 0.0,
    delta_t_s: float = 0.0,
    wrist_euler_order: str = "ZY",
) -> Dict[str, Any]:
    """
    Compare estimated poses (from `poses.csv`) against either:
      - 3-axis gantry positions (`x_g, y_g, z_g`) + optional fixed-sting inclinometer (`roll, pitch`), OR
      - Full 5-axis gantry + servo wrist + clamp roll 6-DoF FK poses (when `T_wrist_clamp` or `yaw_deg`/`pitch_deg`
        are present), with optional sub-frame `delta_t_s` SLERP interpolation!
    """
    T_tg = np.asarray(T_tank_gantry, dtype=np.float64)
    has_5axis = (T_wrist_clamp is not None) or any(("yaw_deg" in gr or "pitch_deg" in gr) for gr in gantry_rows)

    g_by_idx: Dict[int, np.ndarray] = {}
    g_times: List[float] = []
    g_T_tank: List[np.ndarray] = []

    for gr in gantry_rows:
        xg, yg, zg = float(gr["x_g"]), float(gr["y_g"]), float(gr["z_g"])
        if has_5axis:
            yaw = float(gr.get("yaw_deg", 0.0) or 0.0)
            pitch = float(gr.get("pitch_deg", 0.0) or 0.0)
            croll = (
                float(gr["clamp_roll_deg"])
                if ("clamp_roll_deg" in gr and str(gr["clamp_roll_deg"]).strip() != "")
                else float(default_clamp_roll_deg)
            )
            T_t = forward_kinematics_5axis_gantry(
                T_tg,
                xg,
                yg,
                zg,
                yaw_deg=yaw,
                pitch_deg=pitch,
                T_wrist_clamp=T_wrist_clamp,
                clamp_roll_deg=croll,
                wrist_euler_order=wrist_euler_order,
            )
        else:
            T_t = np.eye(4, dtype=np.float64)
            T_t[:3, 3] = T_tg[:3, :3] @ np.array([xg, yg, zg], dtype=np.float64) + T_tg[:3, 3]

        if "idx" in gr and str(gr["idx"]).strip() != "":
            g_by_idx[int(gr["idx"])] = T_t
        if "t" in gr and str(gr["t"]).strip() != "":
            g_times.append(float(gr["t"]))
            g_T_tank.append(T_t)

    g_times_arr = np.asarray(g_times, dtype=np.float64) if g_times else None
    use_interp = bool(has_5axis and g_times_arr is not None and len(g_times_arr) >= 2 and abs(float(delta_t_s)) > 0.0)
    per_method: Dict[str, Dict[str, List[float]]] = {}

    for pr in pose_rows:
        if str(pr.get("success", "")).lower() not in ("true", "1"):
            continue
        method = str(pr.get("method", "unknown"))
        T_gt_tank: Optional[np.ndarray] = None

        if use_interp and "t" in pr and str(pr["t"]).strip() != "":
            T_gt_tank = interpolate_5axis_gantry_trajectory(
                gantry_rows,
                [float(pr["t"])],
                T_tg,
                T_wrist_clamp=T_wrist_clamp,
                default_clamp_roll_deg=default_clamp_roll_deg,
                delta_t_s=delta_t_s,
                wrist_euler_order=wrist_euler_order,
                max_extrap_s=max_time_diff_s,
            )[0]
        elif "idx" in pr and str(pr["idx"]).strip() != "" and int(pr["idx"]) in g_by_idx and abs(float(delta_t_s)) == 0.0:
            T_gt_tank = g_by_idx[int(pr["idx"])]
        elif g_times_arr is not None and len(g_times_arr) > 0 and "t" in pr and str(pr["t"]).strip() != "":
            if has_5axis and len(g_times_arr) >= 2:
                T_gt_tank = interpolate_5axis_gantry_trajectory(
                    gantry_rows,
                    [float(pr["t"])],
                    T_tg,
                    T_wrist_clamp=T_wrist_clamp,
                    default_clamp_roll_deg=default_clamp_roll_deg,
                    delta_t_s=delta_t_s,
                    wrist_euler_order=wrist_euler_order,
                    max_extrap_s=max_time_diff_s,
                )[0]
            else:
                t_val = float(pr["t"]) + float(delta_t_s)
                k = int(np.argmin(np.abs(g_times_arr - t_val)))
                if abs(g_times_arr[k] - t_val) <= float(max_time_diff_s):
                    T_gt_tank = g_T_tank[k]

        if T_gt_tank is None:
            continue

        p_est = np.array([float(pr["x"]), float(pr["y"]), float(pr["z"])], dtype=np.float64)
        if not np.all(np.isfinite(p_est)):
            continue
        pos_mm = float(np.linalg.norm(p_est - T_gt_tank[:3, 3]) * 1000.0)
        b = per_method.setdefault(
            method,
            {"pos_mm": [], "rot_so3_deg": [], "roll_err_deg": [], "pitch_err_deg": [], "yaw_err_deg": []},
        )
        b["pos_mm"].append(pos_mm)

        if all(k in pr for k in ("qx", "qy", "qz", "qw")):
            q = np.array([float(pr["qx"]), float(pr["qy"]), float(pr["qz"]), float(pr["qw"])], dtype=np.float64)
            if np.all(np.isfinite(q)) and np.linalg.norm(q) > 1e-6:
                R_est = Rotation.from_quat(q).as_matrix()
                rpy = Rotation.from_matrix(R_est).as_euler("xyz", degrees=True)
                if has_5axis:
                    b["rot_so3_deg"].append(_rot_err_deg(R_est, T_gt_tank[:3, :3]))
                    rpy_gt = Rotation.from_matrix(T_gt_tank[:3, :3]).as_euler("xyz", degrees=True)
                    diff = np.abs((rpy - rpy_gt + 180.0) % 360.0 - 180.0)
                    b["roll_err_deg"].append(float(diff[0]))
                    b["pitch_err_deg"].append(float(diff[1]))
                    b["yaw_err_deg"].append(float(diff[2]))
                elif inclinometer_roll_deg is not None or inclinometer_pitch_deg is not None:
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
        if d["rot_so3_deg"]:
            sa = np.asarray(d["rot_so3_deg"], dtype=np.float64)
            entry["rot_so3_median_deg"] = round(float(np.median(sa)), 3)
            entry["rot_so3_p95_deg"] = round(float(np.percentile(sa, 95)), 3)
        if d["roll_err_deg"]:
            ra = np.asarray(d["roll_err_deg"], dtype=np.float64)
            entry["roll_median_deg"] = round(float(np.median(ra)), 3)
            entry["roll_p95_deg"] = round(float(np.percentile(ra, 95)), 3)
        if d["pitch_err_deg"]:
            pta = np.asarray(d["pitch_err_deg"], dtype=np.float64)
            entry["pitch_median_deg"] = round(float(np.median(pta)), 3)
            entry["pitch_p95_deg"] = round(float(np.percentile(pta, 95)), 3)
        if d["yaw_err_deg"]:
            ya = np.asarray(d["yaw_err_deg"], dtype=np.float64)
            entry["yaw_median_deg"] = round(float(np.median(ya)), 3)
            entry["yaw_p95_deg"] = round(float(np.percentile(ya, 95)), 3)
        summary[m] = entry
    return summary
