#!/usr/bin/env python3
"""
WP7.3 Pose-Level EKF Tuning & Multi-Trajectory Evaluation.

Evaluates 5 fusion/EKF configurations across 3 trajectory families (`kinematic`, `hydro`, `towed`)
under the F8 observation noise model (Gaussian noise + 7% outliers + ~10% burst dropouts):
  (a) Vision-only (`a_vision` raw + `a_hold` hold-last-pose variant)
  (b) Legacy Hydro EKF (`bg_z=0.012`, `tau_cruise=0.65`, `v_init=0.30`)
  (c) Hydro EKF without restoring torque (`bg_z=0.0`)
  (d) Tuned constant-velocity EKF (`v_init=0.0`, `tau_cruise=0.0`, tuned on seeds 0..29)
  (e) Vision-first fusion (`PoseFusion(policy='vision_first', max_coast_s=1.0)` backed by (d))

Strict split discipline:
  - Tuning uses ONLY `--tune_seed_range` (default 0:30) and never touches `--seed_range` (default 30:50)
    or the 48-frame README trajectory.
  - Held-out evaluation reports per-family & combined metrics with 2000-resample trajectory bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from auv_tank_pose import RemusHydroParams, TorpedoHydroEKF
from auv_tank_pose._compat import collect_runtime_metadata
from auv_tank_pose.fusion import PoseFusion, load_ekf_config
from auv_tank_pose.trajectories import random_smooth_trajectory, readme_test_trajectory


def _rot_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    tr = np.clip((np.trace(R_est.T @ R_gt) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def _roll_err_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    e1 = Rotation.from_matrix(R_est).as_euler("xyz", degrees=True)
    e2 = Rotation.from_matrix(R_gt).as_euler("xyz", degrees=True)
    return float(abs((e1[0] - e2[0] + 180.0) % 360.0 - 180.0))


def _parse_range(spec: str) -> List[int]:
    if ":" in spec:
        a, b = spec.split(":", 1)
        return list(range(int(a), int(b)))
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def simulate_observations(
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    obs_seed: int,
) -> Dict[str, Any]:
    """
    Generate F8 noisy observations for a pose trajectory:
      - Pos noise: N(0, 4.2 mm) per axis
      - Rot noise (body frame): roll N(0, 2.4 deg), pitch/yaw N(0, 0.9 deg)
      - 7% outliers: pos shift random dir * U(50, 300) mm, rot random axis * U(10, 40) deg
      - ~10% burst dropouts: geometric burst length (mean 3, max 8)
    """
    rng = np.random.default_rng(obs_seed)
    n = len(poses)
    T_obs: List[np.ndarray | None] = [None] * n
    is_dropout = np.zeros(n, dtype=bool)
    burst_len = np.zeros(n, dtype=int)
    is_outlier = np.zeros(n, dtype=bool)

    # Burst dropout generation (mean geometric length = 3 capped at 8 -> effective mean ~2.82)
    # Start prob p_start = 0.039 gives ~10% overall dropout fraction.
    i = 0
    while i < n:
        if i > 0 and rng.random() < 0.039:
            L = min(8, int(rng.geometric(1.0 / 3.0)))
            L = min(L, n - i)
            is_dropout[i : i + L] = True
            burst_len[i : i + L] = L
            i += L
        else:
            i += 1

    for idx, (p_gt, R_gt) in enumerate(poses):
        if is_dropout[idx]:
            continue
        p_m = p_gt + rng.normal(0.0, 0.0042, size=3)
        rpy_noise = np.array([rng.normal(0.0, 2.4), rng.normal(0.0, 0.9), rng.normal(0.0, 0.9)], dtype=np.float64)
        R_m = R_gt @ Rotation.from_euler("xyz", rpy_noise, degrees=True).as_matrix()

        # 7% outliers (never corrupt Frame 0 so every filter starts from a valid init frame)
        if idx > 0 and rng.random() < 0.07:
            is_outlier[idx] = True
            d_dir = rng.normal(size=3)
            d_dir /= max(float(np.linalg.norm(d_dir)), 1e-12)
            p_m = p_m + d_dir * float(rng.uniform(0.050, 0.300))
            ax = rng.normal(size=3)
            ax /= max(float(np.linalg.norm(ax)), 1e-12)
            ang_rad = float(np.radians(rng.uniform(10.0, 40.0)))
            R_m = R_m @ Rotation.from_rotvec(ax * ang_rad).as_matrix()

        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_m
        T[:3, 3] = p_m
        T_obs[idx] = T

    return {
        "T_obs": T_obs,
        "is_dropout": is_dropout,
        "burst_len": burst_len,
        "is_outlier": is_outlier,
    }


def _eval_single_trajectory(
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    obs: Dict[str, Any],
    dt: float,
    mode: str,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run one config (`a_vision`, `a_hold`, `b_legacy_hydro`, `c_hydro_nobg`, `d_cv_tuned`, `e_vision_first`)."""
    n = len(poses)
    T_obs = obs["T_obs"]
    is_dropout = obs["is_dropout"]
    is_outlier = obs["is_outlier"]
    burst_len = obs["burst_len"]

    pos_err = np.full(n, np.nan, dtype=np.float64)
    rot_err = np.full(n, np.nan, dtype=np.float64)
    roll_err = np.full(n, np.nan, dtype=np.float64)
    has_out = np.zeros(n, dtype=bool)
    accepted_outliers = 0
    total_outliers = int(np.sum(is_outlier))

    if mode in ("a_vision", "a_hold"):
        prev = None
        for i, (p_gt, R_gt) in enumerate(poses):
            Tm = T_obs[i]
            if Tm is not None:
                prev = Tm
                T_out = Tm
                if is_outlier[i]:
                    accepted_outliers += 1
            else:
                T_out = prev if mode == "a_hold" else None
            if T_out is not None:
                has_out[i] = True
                pos_err[i] = float(np.linalg.norm(T_out[:3, 3] - p_gt) * 1000.0)
                rot_err[i] = _rot_err_deg(T_out[:3, :3], R_gt)
                roll_err[i] = _roll_err_deg(T_out[:3, :3], R_gt)
    elif mode in ("b_legacy_hydro", "c_hydro_nobg", "d_cv_tuned"):
        ekf: TorpedoHydroEKF | None = None
        if mode == "b_legacy_hydro":
            tau = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0])
            pos_std, rot_std, gate = 0.011, (0.045, 0.022, 0.022), 6.5
            max_coast = None
            factory = lambda T0: TorpedoHydroEKF(T0, v_body_init=np.array([0.30, 0.0, 0.0]))
        elif mode == "c_hydro_nobg":
            tau = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0])
            pos_std, rot_std, gate = 0.011, (0.045, 0.022, 0.022), 6.5
            max_coast = None
            factory = lambda T0: TorpedoHydroEKF(
                T0, v_body_init=np.array([0.30, 0.0, 0.0]), params=RemusHydroParams(bg_z_m=0.0)
            )
        else:
            assert cfg is not None
            tau = np.zeros(6, dtype=np.float64)
            mc = cfg["measurement_noise"]
            pos_std = float(mc["pos_std_m"])
            rot_std = mc["rot_std_rad"]
            gate = float(mc["mahalanobis_gate"])
            max_coast = float(cfg.get("max_coast_s", 1.0))
            factory = lambda T0: TorpedoHydroEKF(
                T0,
                v_body_init=np.zeros(3, dtype=np.float64),
                motion_model="constant_velocity",
                process_noise=cfg["process_noise"],
                P0_diag=cfg["P0_diag"],
                max_coast_s=max_coast,
            )

        for i, (p_gt, R_gt) in enumerate(poses):
            Tm = T_obs[i]
            T_out = None
            if ekf is None:
                if Tm is not None:
                    ekf = factory(Tm)
                    T_out = Tm
            else:
                ekf.predict(dt, tau_ctrl_body=tau)
                if Tm is not None:
                    T_u, acc = ekf.update_pose(Tm, pos_std_m=pos_std, rot_std_rad=rot_std, mahalanobis_gate=gate)
                    if acc and is_outlier[i]:
                        accepted_outliers += 1
                    T_out = T_u if acc else (None if ekf.is_stale() else ekf.current_pose())
                else:
                    T_out = None if ekf.is_stale() else ekf.current_pose()
            if T_out is not None:
                has_out[i] = True
                pos_err[i] = float(np.linalg.norm(T_out[:3, 3] - p_gt) * 1000.0)
                rot_err[i] = _rot_err_deg(T_out[:3, :3], R_gt)
                roll_err[i] = _roll_err_deg(T_out[:3, :3], R_gt)
    elif mode == "e_vision_first":
        assert cfg is not None
        mc = cfg["measurement_noise"]
        max_coast = float(cfg.get("max_coast_s", 1.0))
        fusion = PoseFusion(
            ekf_factory=lambda T0: TorpedoHydroEKF(
                T0,
                v_body_init=np.zeros(3, dtype=np.float64),
                motion_model="constant_velocity",
                process_noise=cfg["process_noise"],
                P0_diag=cfg["P0_diag"],
                max_coast_s=max_coast,
            ),
            policy="vision_first",
            max_coast_s=max_coast,
            pos_std_m=float(mc["pos_std_m"]),
            rot_std_rad=mc["rot_std_rad"],
            mahalanobis_gate=float(mc["mahalanobis_gate"]),
        )
        for i, (p_gt, R_gt) in enumerate(poses):
            Tm = T_obs[i]
            vis = {"success": Tm is not None, "num_active_views": 2 if Tm is not None else 0, "T_w_b": Tm}
            T_out, src = fusion.step(dt, vis)
            if src == "vision" and is_outlier[i]:
                accepted_outliers += 1
            if T_out is not None:
                has_out[i] = True
                pos_err[i] = float(np.linalg.norm(T_out[:3, 3] - p_gt) * 1000.0)
                rot_err[i] = _rot_err_deg(T_out[:3, :3], R_gt)
                roll_err[i] = _roll_err_deg(T_out[:3, :3], R_gt)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return {
        "pos_err": pos_err,
        "rot_err": rot_err,
        "roll_err": roll_err,
        "has_out": has_out,
        "is_dropout": is_dropout,
        "burst_len": burst_len,
        "is_outlier": is_outlier,
        "accepted_outliers": accepted_outliers,
        "total_outliers": total_outliers,
    }


def _score_candidate_worker(
    task: Tuple[Dict[str, Any], Dict[str, List[Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]]], float],
) -> Tuple[float, float, float, float, Dict[str, Any]]:
    cfg, precomputed_by_fam, dt = task
    pos_all, rot_all = [], []
    fam_objs = []
    acc_out, tot_out = 0, 0
    for _fam, items in precomputed_by_fam.items():
        fp, fr = [], []
        for poses, obs in items:
            res = _eval_single_trajectory(poses, obs, dt, mode="d_cv_tuned", cfg=cfg)
            fin = np.isfinite(res["pos_err"])
            fp.append(res["pos_err"][fin])
            fr.append(res["rot_err"][fin])
            acc_out += res["accepted_outliers"]
            tot_out += res["total_outliers"]
        p_f = float(np.median(np.concatenate(fp)))
        r_f = float(np.median(np.concatenate(fr)))
        fam_objs.append(r_f + p_f / 5.0)
        pos_all.extend(fp)
        rot_all.extend(fr)
    p_med = float(np.median(np.concatenate(pos_all)))
    r_med = float(np.median(np.concatenate(rot_all)))
    out_rate = acc_out / max(1, tot_out)
    # Balance combined accuracy & worst-family tracking, with smooth strong penalty above 0.4% outlier acceptance
    base_obj = 0.5 * (r_med + p_med / 5.0) + 0.5 * max(fam_objs)
    obj = base_obj + 500.0 * max(0.0, out_rate - 0.004)
    return obj, p_med, r_med, out_rate, cfg


def _build_traj_worker(task: Tuple[str, int, int, float]) -> Tuple[str, int, List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    fam, seed, n_frames, dt = task
    fam_off = {"kinematic": 0, "hydro": 10000, "towed": 20000}[fam]
    poses = random_smooth_trajectory(seed + fam_off, fam, n_frames=n_frames, dt=dt)
    obs = simulate_observations(poses, obs_seed=50000 + seed + fam_off)
    return fam, seed, poses, obs


def _eval_heldout_worker(task: Tuple[str, int, int, float, Dict[str, Any]]) -> Tuple[str, int, Dict[str, Dict[str, Any]]]:
    fam, seed, n_frames, dt, tuned_cfg = task
    fam_off = {"kinematic": 0, "hydro": 10000, "towed": 20000}[fam]
    poses = random_smooth_trajectory(seed + fam_off, fam, n_frames=n_frames, dt=dt)
    obs = simulate_observations(poses, obs_seed=50000 + seed + fam_off)
    out = {}
    for mode in ("a_vision", "a_hold", "b_legacy_hydro", "c_hydro_nobg", "d_cv_tuned", "e_vision_first"):
        out[mode] = _eval_single_trajectory(poses, obs, dt, mode=mode, cfg=tuned_cfg)
    return fam, seed, out


def _sample_random_config(rng: np.random.Generator) -> Dict[str, Any]:
    def logu(lo: float, hi: float) -> float:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))

    pos_rw = logu(0.002, 0.020)
    rot_rw_r = logu(0.015, 0.090)
    rot_rw_py = logu(0.008, 0.050)
    acc_psd = logu(0.10, 0.65)
    alpha_r = logu(0.55, 2.60)
    alpha_py = logu(0.25, 1.50)
    pos_std = logu(0.004, 0.010)
    rot_std_r = logu(0.030, 0.055)
    rot_std_py = logu(0.012, 0.028)
    gate = float(rng.uniform(3.2, 4.7))
    return {
        "motion_model": "constant_velocity",
        "max_coast_s": 1.0,
        "init_speed_m_s": 0.0,
        "tau_cruise_N": 0.0,
        "process_noise": {
            "pos_rw_m": round(pos_rw, 6),
            "rot_rw_rad": [round(rot_rw_r, 6), round(rot_rw_py, 6), round(rot_rw_py, 6)],
            "acc_psd": round(acc_psd, 6),
            "alpha_psd": [round(alpha_r, 6), round(alpha_py, 6), round(alpha_py, 6)],
        },
        "P0_diag": [
            0.015**2, 0.015**2, 0.015**2,
            0.06**2, 0.06**2, 0.06**2,
            0.35**2, 0.35**2, 0.35**2,
            0.45**2, 0.45**2, 0.45**2,
        ],
        "measurement_noise": {
            "pos_std_m": round(pos_std, 6),
            "rot_std_rad": [round(rot_std_r, 6), round(rot_std_py, 6), round(rot_std_py, 6)],
            "mahalanobis_gate": round(gate, 4),
            "mono_lateral_std_m": 0.030,
            "mono_depth_std_m": 1.80,
            "mono_rot_std_rad": [0.45, 0.12, 0.12],
            "mono_gate": 5.5,
        },
    }


def _bootstrap_ci(
    trajs: List[Dict[str, Any]],
    stat_fn,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Tuple[float, float, float]:
    """Trajectory-level bootstrap returning (point_estimate, ci_low_95, ci_high_95)."""
    point = float(stat_fn(trajs))
    rng = np.random.default_rng(seed)
    m = len(trajs)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        vals[b] = float(stat_fn([trajs[i] for i in idx]))
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return round(point, 3), round(float(lo), 3), round(float(hi), 3)


def _summarize_group(trajs: List[Dict[str, Any]], dt: float) -> Dict[str, Any]:
    def _cat(ts, key, mask_fn=None):
        arrs = []
        for t in ts:
            m = np.isfinite(t[key]) if mask_fn is None else mask_fn(t)
            if np.any(m):
                arrs.append(t[key][m])
        return np.concatenate(arrs) if arrs else np.array([np.nan])

    def _safe_stat(fn, arr):
        return float(fn(arr)) if len(arr) > 0 and np.any(np.isfinite(arr)) else float("nan")

    pos_med = _bootstrap_ci(trajs, lambda ts: _safe_stat(np.nanmedian, _cat(ts, "pos_err")))
    pos_p95 = _bootstrap_ci(trajs, lambda ts: _safe_stat(lambda a: np.nanpercentile(a, 95), _cat(ts, "pos_err")))
    rot_med = _bootstrap_ci(trajs, lambda ts: _safe_stat(np.nanmedian, _cat(ts, "rot_err")))
    rot_p95 = _bootstrap_ci(trajs, lambda ts: _safe_stat(lambda a: np.nanpercentile(a, 95), _cat(ts, "rot_err")))
    roll_med = _bootstrap_ci(trajs, lambda ts: _safe_stat(np.nanmedian, _cat(ts, "roll_err")))
    roll_p95 = _bootstrap_ci(trajs, lambda ts: _safe_stat(lambda a: np.nanpercentile(a, 95), _cat(ts, "roll_err")))

    drop_mask = lambda t: t["is_dropout"] & np.isfinite(t["pos_err"])
    if np.any(np.isfinite(_cat(trajs, "pos_err", drop_mask))):
        drop_pos_med = _bootstrap_ci(trajs, lambda ts: _safe_stat(np.nanmedian, _cat(ts, "pos_err", drop_mask)))
        drop_rot_med = _bootstrap_ci(trajs, lambda ts: _safe_stat(np.nanmedian, _cat(ts, "rot_err", drop_mask)))
    else:
        drop_pos_med = (float("nan"), float("nan"), float("nan"))
        drop_rot_med = (float("nan"), float("nan"), float("nan"))

    tot_frames = sum(len(t["has_out"]) for t in trajs)
    out_frames = sum(int(np.sum(t["has_out"])) for t in trajs)
    short_drop_tot = sum(int(np.sum(t["is_dropout"] & (t["burst_len"] * dt <= 1.0 + 1e-9))) for t in trajs)
    short_drop_out = sum(
        int(np.sum(t["is_dropout"] & (t["burst_len"] * dt <= 1.0 + 1e-9) & t["has_out"])) for t in trajs
    )
    acc_out = sum(t["accepted_outliers"] for t in trajs)
    tot_out = sum(t["total_outliers"] for t in trajs)

    return {
        "n_trajectories": len(trajs),
        "coverage": round(out_frames / max(1, tot_frames), 4),
        "short_dropout_coverage": round(short_drop_out / max(1, short_drop_tot), 4),
        "accepted_outlier_rate": round(acc_out / max(1, tot_out), 4),
        "pos_median_mm": {"val": pos_med[0], "ci95": [pos_med[1], pos_med[2]]},
        "pos_p95_mm": {"val": pos_p95[0], "ci95": [pos_p95[1], pos_p95[2]]},
        "rot_median_deg": {"val": rot_med[0], "ci95": [rot_med[1], rot_med[2]]},
        "rot_p95_deg": {"val": rot_p95[0], "ci95": [rot_p95[1], rot_p95[2]]},
        "roll_median_deg": {"val": roll_med[0], "ci95": [roll_med[1], roll_med[2]]},
        "roll_p95_deg": {"val": roll_p95[0], "ci95": [roll_p95[1], roll_p95[2]]},
        "dropout_pos_median_mm": {"val": drop_pos_med[0], "ci95": [drop_pos_med[1], drop_pos_med[2]]},
        "dropout_rot_median_deg": {"val": drop_rot_med[0], "ci95": [drop_rot_med[1], drop_rot_med[2]]},
    }


def _check_readme_gt(tuned_cfg: Dict[str, Any], dt: float) -> Dict[str, float]:
    traj = readme_test_trajectory(48)
    tau_legacy = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0])

    # (b) Legacy Hydro
    p0, R0 = traj[0]
    T0 = np.eye(4); T0[:3, :3], T0[:3, 3] = R0, p0
    ekf_b = TorpedoHydroEKF(T0, v_body_init=np.array([0.30, 0.0, 0.0]))
    err_b = []
    for p_gt, R_gt in traj[1:]:
        Tg = np.eye(4); Tg[:3, :3], Tg[:3, 3] = R_gt, p_gt
        ekf_b.predict(dt, tau_ctrl_body=tau_legacy)
        Tu, _ = ekf_b.update_pose(Tg, pos_std_m=0.011, rot_std_rad=(0.045, 0.022, 0.022), mahalanobis_gate=6.5)
        err_b.append(_rot_err_deg(Tu[:3, :3], R_gt))

    # (d) Tuned CV
    mc = tuned_cfg["measurement_noise"]
    ekf_d = TorpedoHydroEKF(
        T0,
        v_body_init=np.zeros(3),
        motion_model="constant_velocity",
        process_noise=tuned_cfg["process_noise"],
        P0_diag=tuned_cfg["P0_diag"],
        max_coast_s=float(tuned_cfg.get("max_coast_s", 1.0)),
    )
    err_d = []
    for p_gt, R_gt in traj[1:]:
        Tg = np.eye(4); Tg[:3, :3], Tg[:3, 3] = R_gt, p_gt
        ekf_d.predict(dt)
        Tu, _ = ekf_d.update_pose(
            Tg, pos_std_m=float(mc["pos_std_m"]), rot_std_rad=mc["rot_std_rad"], mahalanobis_gate=float(mc["mahalanobis_gate"])
        )
        err_d.append(_rot_err_deg(Tu[:3, :3], R_gt))

    return {
        "b_legacy_hydro_gt_rot_median_deg": round(float(np.median(err_b)), 3),
        "d_cv_tuned_gt_rot_median_deg": round(float(np.median(err_d)), 3),
    }


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="WP7.3 Pose-Level EKF Tuning & Multi-Trajectory Evaluation")
    parser.add_argument("--tune", action="store_true", help="Run random search on tune_seed_range and save ekf_out")
    parser.add_argument("--n_search", type=int, default=120, help="Number of random configs (<= 200)")
    parser.add_argument("--tune_seed_range", type=str, default="0:30", help="Tuning seed range (strictly disjoint from eval)")
    parser.add_argument("--seed_range", type=str, default="30:50", help="Held-out evaluation seed range")
    parser.add_argument("--families", type=str, default="kinematic,hydro,towed")
    parser.add_argument("--n_frames", type=int, default=96)
    parser.add_argument("--dt", type=float, default=1.0 / 6.0)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    parser.add_argument("--ekf_config", type=str, default=str(proj / "configs" / "ekf_tuned.yaml"))
    parser.add_argument("--out_dir", type=str, default=str(proj / "outputs" / "eval_ekf_pose_level"))
    parser.add_argument("--publish", action="store_true", help="Write summary JSON to docs/results/ekf_pose_level_results.json")
    args = parser.parse_args()

    if args.n_search > 200:
        raise ValueError("--n_search must be <= 200 per WP7.3 spec.")

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    tune_seeds = _parse_range(args.tune_seed_range)
    eval_seeds = _parse_range(args.seed_range)
    if set(tune_seeds) & set(eval_seeds):
        raise ValueError("tune_seed_range and seed_range must be strictly disjoint!")

    ekf_cfg_path = Path(args.ekf_config)
    tuning_meta: Dict[str, Any] = {}

    if args.tune or not ekf_cfg_path.exists():
        print(
            f"[WP7.3] Precomputing {len(tune_seeds)} seeds x {len(families)} families tuning trajectories...",
            flush=True,
        )
        tune_tasks = [(fam, s, args.n_frames, args.dt) for fam in families for s in tune_seeds]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            built = list(ex.map(_build_traj_worker, tune_tasks))
        screen_seed_set = set(tune_seeds[: min(6, len(tune_seeds))])
        screen_data: Dict[str, List[Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]]] = {f: [] for f in families}
        full_data: Dict[str, List[Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]]] = {f: [] for f in families}
        for fam, s, poses, obs in built:
            full_data[fam].append((poses, obs))
            if s in screen_seed_set:
                screen_data[fam].append((poses, obs))

        n_screen = sum(len(v) for v in screen_data.values())
        n_full = sum(len(v) for v in full_data.values())
        print(
            f"[WP7.3] Screening {args.n_search} random configs on {n_screen} trajs (workers={args.workers})...",
            flush=True,
        )
        rng = np.random.default_rng(20260703)
        cands = [_sample_random_config(rng) for _ in range(args.n_search)]

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            screened = list(ex.map(_score_candidate_worker, [(c, screen_data, args.dt) for c in cands]))
        screened.sort(key=lambda x: x[0])

        # Stage 2: re-evaluate top 8 candidates on ALL tuning seeds
        top_cands = [item[4] for item in screened[: min(8, len(screened))]]
        print(f"[WP7.3] Refining top {len(top_cands)} configs on all {n_full} tuning trajs...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            finalists = list(ex.map(_score_candidate_worker, [(c, full_data, args.dt) for c in top_cands]))
        finalists.sort(key=lambda x: x[0])

        best_obj, best_p, best_r, best_out, tuned_cfg = finalists[0]
        tuning_meta = {
            "n_search": args.n_search,
            "tune_seeds": args.tune_seed_range,
            "best_objective": round(best_obj, 4),
            "tune_pos_median_mm": round(best_p, 3),
            "tune_rot_median_deg": round(best_r, 3),
            "tune_accepted_outlier_rate": round(best_out, 4),
        }
        ekf_cfg_path.parent.mkdir(parents=True, exist_ok=True)
        ekf_cfg_path.write_text(
            "# Tuned constant-velocity EKF config (WP7.3, tuned ONLY on seeds 0..29; never tuned on README 48-frame test set)\n"
            + yaml.safe_dump(tuned_cfg, sort_keys=False),
            encoding="utf-8",
        )
        print(f"[WP7.3] Saved tuned config to {ekf_cfg_path} | obj={best_obj:.3f} (pos={best_p:.2f} mm, rot={best_r:.2f} deg, outlier_acc={best_out*100:.2f}%)")
    else:
        tuned_cfg = load_ekf_config(ekf_cfg_path)
        print(f"[WP7.3] Loaded existing EKF config from {ekf_cfg_path}")

    print(f"[WP7.3] Evaluating held-out seeds {args.seed_range} across {families} (workers={args.workers})...")
    eval_tasks = [(fam, s, args.n_frames, args.dt, tuned_cfg) for fam in families for s in eval_seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        eval_rows = list(ex.map(_eval_heldout_worker, eval_tasks))

    modes = ("a_vision", "a_hold", "b_legacy_hydro", "c_hydro_nobg", "d_cv_tuned", "e_vision_first")
    by_family: Dict[str, Dict[str, List[Dict[str, Any]]]] = {fam: {m: [] for m in modes} for fam in families}
    combined: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}
    for fam, _seed, res_map in eval_rows:
        for m in modes:
            by_family[fam][m].append(res_map[m])
            combined[m].append(res_map[m])

    results: Dict[str, Any] = {"combined": {}, "by_family": {}}
    for m in modes:
        results["combined"][m] = _summarize_group(combined[m], args.dt)
    for fam in families:
        results["by_family"][fam] = {m: _summarize_group(by_family[fam][m], args.dt) for m in modes}

    # Common-frame (e) vs (a) comparison + WP7.3 acceptance criteria check
    def _acceptance_for(group_map: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        pos_a_c, rot_a_c, pos_e_c, rot_e_c = [], [], [], []
        for ta, te in zip(group_map["a_vision"], group_map["e_vision_first"]):
            both = ta["has_out"] & te["has_out"]
            pos_a_c.append(ta["pos_err"][both])
            rot_a_c.append(ta["rot_err"][both])
            pos_e_c.append(te["pos_err"][both])
            rot_e_c.append(te["rot_err"][both])
        pa_med = float(np.median(np.concatenate(pos_a_c)))
        ra_med = float(np.median(np.concatenate(rot_a_c)))
        pe_med = float(np.median(np.concatenate(pos_e_c)))
        re_med = float(np.median(np.concatenate(rot_e_c)))

        s_a = _summarize_group(group_map["a_vision"], args.dt)
        s_d = _summarize_group(group_map["d_cv_tuned"], args.dt)
        s_e = _summarize_group(group_map["e_vision_first"], args.dt)

        c1_rot = re_med <= 1.05 * ra_med
        c1_pos = pe_med <= pa_med
        c2_pos = s_e["dropout_pos_median_mm"]["val"] <= 3.0 * s_a["pos_median_mm"]["val"]
        c2_rot = s_e["dropout_rot_median_deg"]["val"] <= 3.0 * s_a["rot_median_deg"]["val"]
        c2_cov = s_e["short_dropout_coverage"] >= 0.80
        c4_out = (s_d["accepted_outlier_rate"] < 0.01) and (s_e["accepted_outlier_rate"] < 0.01)
        return {
            "common_frames_a_pos_med_mm": round(pa_med, 3),
            "common_frames_e_pos_med_mm": round(pe_med, 3),
            "common_frames_a_rot_med_deg": round(ra_med, 3),
            "common_frames_e_rot_med_deg": round(re_med, 3),
            "criterion_1_e_vs_a_common": bool(c1_rot and c1_pos),
            "criterion_2_e_dropout_error_and_cov": bool(c2_pos and c2_rot and c2_cov),
            "criterion_4_outlier_rate_lt_1pct": bool(c4_out),
        }

    gt_check = _check_readme_gt(tuned_cfg, args.dt)
    c3_gt = (gt_check["d_cv_tuned_gt_rot_median_deg"] < 0.5) and (abs(gt_check["b_legacy_hydro_gt_rot_median_deg"] - 4.0) <= 1.0)
    acceptance = {
        "combined": _acceptance_for(combined),
        "kinematic": _acceptance_for(by_family["kinematic"]) if "kinematic" in by_family else None,
        "readme_gt_check": gt_check,
        "criterion_3_readme_gt": bool(c3_gt),
    }

    payload = {
        "eval_seeds": args.seed_range,
        "families": families,
        "n_frames": args.n_frames,
        "dt_s": args.dt,
        "tuning": tuning_meta,
        "tuned_config": tuned_cfg,
        "results": results,
        "acceptance": acceptance,
    }

    out_dir = (proj / "docs" / "results") if args.publish else Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "ekf_pose_level_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "ekf_pose_level_results.meta.json").write_text(
        json.dumps(collect_runtime_metadata({"script": "eval_ekf_pose_level"}), indent=2),
        encoding="utf-8",
    )

    print("\n=== WP7.3 HELD-OUT SUMMARY (Combined: seeds " + args.seed_range + ") ===")
    print(f"{'Mode':16s} | {'Pos Med [95%CI] mm':24s} | {'Rot Med [95%CI] deg':24s} | {'Roll Med deg':12s} | {'Drop Pos/Rot':15s} | {'Cov':6s} | {'OutAcc':6s}")
    print("-" * 118)
    for m in modes:
        r = results["combined"][m]
        pm, rm = r["pos_median_mm"], r["rot_median_deg"]
        print(
            f"{m:16s} | {pm['val']:5.2f} [{pm['ci95'][0]:5.2f},{pm['ci95'][1]:5.2f}]     | "
            f"{rm['val']:5.2f} [{rm['ci95'][0]:5.2f},{rm['ci95'][1]:5.2f}]     | "
            f"{r['roll_median_deg']['val']:6.2f}       | "
            f"{r['dropout_pos_median_mm']['val']:5.1f}/{r['dropout_rot_median_deg']['val']:4.2f}     | "
            f"{r['coverage']*100:5.1f}% | {r['accepted_outlier_rate']*100:5.2f}%"
        )
    print("\nAcceptance checks:", json.dumps(acceptance, indent=2))
    print(f"[OK] Wrote {out_json}")


if __name__ == "__main__":
    main()
