"""Reusable 3D AUV trajectory generators (README 48-frame test curve + multi-family benchmarks)."""

from __future__ import annotations

from typing import List, Sequence, Tuple
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def readme_test_pose(s: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate the canonical 3D S-curve kinematic test pose at normalized progress s in [0, 1].
    Matches `generate_isaac_dataset.py`'s original `_unseen_test_trajectory` exactly.
    Returns (pos_w (3,), R_wb (3, 3)).
    """
    s_f = float(s)
    x = 1.38 + 2.38 * s_f
    y = 2.08 - 0.54 * s_f + 0.22 * np.sin(2.0 * np.pi * s_f)
    z = 0.56 - 0.10 * np.sin(np.pi * s_f) + 0.04 * np.cos(3.0 * np.pi * s_f)
    dx = 2.38
    dy = -0.54 + 0.22 * 2.0 * np.pi * np.cos(2.0 * np.pi * s_f)
    yaw_deg = float(np.degrees(np.arctan2(dy, dx)))
    roll_deg = float(24.0 * np.sin(2.0 * np.pi * s_f + 0.3))
    pitch_deg = float(7.5 * np.cos(2.0 * np.pi * s_f))
    R_wb = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()
    return np.array([x, y, z], dtype=np.float64), R_wb


def readme_test_trajectory(n_frames: int = 48) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return `n_frames` poses `(pos_w, R_wb)` along the canonical README 3D S-curve."""
    denom = max(1, n_frames - 1)
    return [readme_test_pose(i / denom) for i in range(n_frames)]


def pose_at_time_offset(
    poses: Sequence[Tuple[np.ndarray, np.ndarray]],
    frame_idx: int,
    delta_s: float,
    dt: float = 1.0 / 6.0,
    is_readme: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate pose at `t = frame_idx * dt + delta_s` for inter-camera time-offset modeling (WP6.1).
    Uses exact analytical `readme_test_pose(s + delta_s / T_total)` when `is_readme=True`,
    and linear + SO(3) SLERP interpolation for discrete sampled trajectories.
    """
    n = len(poses)
    if abs(delta_s) < 1e-12 or n <= 1:
        return poses[frame_idx]
    if is_readme:
        t_total = (n - 1) * float(dt)
        s = float(frame_idx) / float(n - 1) + float(delta_s) / t_total
        return readme_test_pose(s)

    u = float(np.clip(frame_idx + float(delta_s) / float(dt), 0.0, float(n - 1)))
    i0 = int(np.floor(u))
    i1 = min(n - 1, i0 + 1)
    alpha = u - i0
    if i0 == i1 or alpha < 1e-12:
        return poses[i0]
    p0, R0 = poses[i0]
    p1, R1 = poses[i1]
    p = (1.0 - alpha) * p0 + alpha * p1
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([R0, R1]))
    R = slerp([alpha]).as_matrix()[0]
    return p, R


def random_smooth_trajectory(
    seed: int,
    family: str,
    n_frames: int = 96,
    dt: float = 1.0 / 6.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate diverse smooth 3D trajectories inside the 5.28 x 3.52 x 1.05 m glass tank (WP7.3).

    Families:
      - "kinematic": Smooth curved cruise inside core workspace with sinusoidal pitch & roll.
      - "hydro": Integrated through the Fossen 6-DoF TorpedoHydroEKF dynamics with smooth random thrust/torques.
      - "towed": Piecewise constant-velocity straight towing segments with fixed attitude + 0.2 deg vibration.
    """
    if family not in ("kinematic", "hydro", "towed"):
        raise ValueError(f"Unsupported trajectory family='{family}'; expected 'kinematic', 'hydro', or 'towed'.")

    rng = np.random.default_rng(seed)
    t_arr = np.arange(n_frames, dtype=np.float64) * float(dt)
    T_tot = max(t_arr[-1], dt)

    if family == "kinematic":
        speed = float(rng.uniform(0.10, 0.50))
        travel = min(2.8, speed * T_tot)
        direction = 1.0 if rng.random() < 0.5 else -1.0
        x_mid = float(rng.uniform(2.3, 3.0))
        x0 = np.clip(x_mid - 0.5 * direction * travel, 1.05, 4.20)
        x1 = np.clip(x0 + direction * travel, 1.05, 4.20)
        y0 = float(rng.uniform(1.15, 2.35))
        y1 = float(rng.uniform(1.15, 2.35))
        y_amp = float(rng.uniform(0.05, 0.28))
        y_freq = float(rng.uniform(0.5, 1.5))
        y_ph = float(rng.uniform(0.0, 2.0 * np.pi))

        z_mid = float(rng.uniform(0.45, 0.65))
        z_amp = float(rng.uniform(0.03, 0.14))
        z_ph = float(rng.uniform(0.0, 2.0 * np.pi))

        roll_amp = float(rng.uniform(0.0, 30.0))
        roll_freq = float(rng.uniform(0.05, 0.30))
        roll_ph = float(rng.uniform(0.0, 2.0 * np.pi))
        pitch_amp = float(rng.uniform(0.0, 10.0))
        pitch_ph = float(rng.uniform(0.0, 2.0 * np.pi))

        poses: List[Tuple[np.ndarray, np.ndarray]] = []
        for i, t in enumerate(t_arr):
            s = i / max(1, n_frames - 1)
            x = float(np.clip(x0 + (x1 - x0) * s, 1.0, 4.3))
            y = float(np.clip(y0 + (y1 - y0) * s + y_amp * np.sin(2.0 * np.pi * y_freq * s + y_ph), 0.8, 2.7))
            z = float(np.clip(z_mid + z_amp * np.sin(2.0 * np.pi * s + z_ph), 0.3, 0.8))
            dx = (x1 - x0) / T_tot
            dy = (y1 - y0) / T_tot + y_amp * (2.0 * np.pi * y_freq / T_tot) * np.cos(2.0 * np.pi * y_freq * s + y_ph)
            yaw_deg = float(np.degrees(np.arctan2(dy, dx)))
            roll_deg = float(roll_amp * np.sin(2.0 * np.pi * roll_freq * t + roll_ph))
            pitch_deg = float(pitch_amp * np.cos(2.0 * np.pi * 0.12 * t + pitch_ph))
            R_wb = Rotation.from_euler("xyz", [roll_deg, pitch_deg, yaw_deg], degrees=True).as_matrix()
            poses.append((np.array([x, y, z], dtype=np.float64), R_wb))
        return poses

    if family == "hydro":
        from .hydro_ekf import TorpedoHydroEKF

        x0 = float(rng.uniform(1.08, 1.48))
        y0 = float(rng.uniform(1.30, 2.20))
        z0 = float(rng.uniform(0.42, 0.65))
        yaw0 = float(rng.uniform(-12.0, 12.0))
        R0 = Rotation.from_euler("xyz", [float(rng.uniform(-10, 10)), float(rng.uniform(-4, 4)), yaw0], degrees=True).as_matrix()
        T0 = np.eye(4, dtype=np.float64)
        T0[:3, :3] = R0
        T0[:3, 3] = [x0, y0, z0]
        ekf_sim = TorpedoHydroEKF(T0, v_body_init=np.array([float(rng.uniform(0.10, 0.22)), 0.0, 0.0]))

        # Smooth low-frequency control forces & torques chosen so trajectory stays naturally inside tank
        f_surge_base = float(rng.uniform(0.10, 0.30))
        f_surge_amp = float(rng.uniform(0.0, 0.10))
        tau_roll_amp = float(rng.uniform(0.0, 0.14))
        tau_pitch_amp = float(rng.uniform(0.0, 0.06))
        tau_yaw_amp = float(rng.uniform(0.0, 0.08))
        ph = rng.uniform(0.0, 2.0 * np.pi, size=4)

        poses = [(ekf_sim.p_w.copy(), ekf_sim.R_wb.copy())]
        for i in range(1, n_frames):
            t = t_arr[i]
            tau = np.array(
                [
                    f_surge_base + f_surge_amp * np.sin(0.4 * t + ph[0]),
                    0.0,
                    0.0,
                    tau_roll_amp * np.sin(0.6 * t + ph[1]),
                    tau_pitch_amp * np.sin(0.5 * t + ph[2]),
                    tau_yaw_amp * np.sin(0.35 * t + ph[3]),
                ],
                dtype=np.float64,
            )
            ekf_sim.predict(dt, tau_ctrl_body=tau)
            poses.append((ekf_sim.p_w.copy(), ekf_sim.R_wb.copy()))
        return poses

    # family == "towed": piecewise constant-velocity straight carriage runs + small 0.2 deg vibration
    n_seg = int(rng.integers(2, 4))
    p_curr = np.array([rng.uniform(1.15, 2.2), rng.uniform(1.0, 2.5), rng.uniform(0.38, 0.72)], dtype=np.float64)
    waypoints = [p_curr.copy()]
    seg_dt = T_tot / n_seg
    for _ in range(n_seg):
        speed = float(rng.uniform(0.10, 0.42))
        dist = speed * seg_dt
        for _try in range(20):
            cand = np.array([rng.uniform(1.1, 4.2), rng.uniform(0.9, 2.6), rng.uniform(0.35, 0.75)], dtype=np.float64)
            vec = cand - p_curr
            nrm = float(np.linalg.norm(vec))
            if nrm > 0.2:
                step = vec * (min(dist, nrm) / nrm)
                nxt = np.clip(p_curr + step, [1.05, 0.85, 0.32], [4.25, 2.65, 0.78])
                p_curr = nxt
                break
        waypoints.append(p_curr.copy())
    waypoints_arr = np.asarray(waypoints, dtype=np.float64)
    seg_lens = np.linalg.norm(np.diff(waypoints_arr, axis=0), axis=1) + 1e-6
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)]) / float(np.sum(seg_lens))
    fixed_roll = float(rng.uniform(-5.0, 5.0))
    fixed_pitch = float(rng.uniform(-4.0, 4.0))
    fixed_yaw = float(rng.uniform(-20.0, 20.0))
    R_nom = Rotation.from_euler("xyz", [fixed_roll, fixed_pitch, fixed_yaw], degrees=True).as_matrix()

    poses = []
    for i in range(n_frames):
        s = i / max(1, n_frames - 1)
        seg = min(n_seg - 1, int(np.searchsorted(cum, s, side="right") - 1))
        seg = max(0, seg)
        alpha = (s - cum[seg]) / max(cum[seg + 1] - cum[seg], 1e-9)
        p = (1.0 - alpha) * waypoints_arr[seg] + alpha * waypoints_arr[seg + 1]
        vib = rng.normal(0.0, 0.2, size=3)
        R_wb = R_nom @ Rotation.from_euler("xyz", vib, degrees=True).as_matrix()
        poses.append((p.astype(np.float64), R_wb))
    return poses
