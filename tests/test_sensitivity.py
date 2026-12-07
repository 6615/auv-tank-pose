"""WP6.1 time-offset pose interpolation unit tests."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose.trajectories import pose_at_time_offset, readme_test_pose, readme_test_trajectory


def test_pose_at_time_offset_readme_exact_and_discrete_slerp() -> None:
    dt = 1.0 / 6.0
    traj = readme_test_trajectory(48)

    # 1) README analytical mode matches readme_test_pose(s + delta / T_total) exactly
    delta_s = 0.033
    p_off, R_off = pose_at_time_offset(traj, frame_idx=12, delta_s=delta_s, dt=dt, is_readme=True)
    p_ref, R_ref = readme_test_pose(12.0 / 47.0 + delta_s / (47.0 * dt))
    assert np.allclose(p_off, p_ref, atol=1e-12)
    assert np.allclose(R_off, R_ref, atol=1e-12)

    # 2) Zero offset returns identical pose
    p0, R0 = pose_at_time_offset(traj, frame_idx=12, delta_s=0.0, dt=dt, is_readme=False)
    assert np.allclose(p0, traj[12][0], atol=1e-12)
    assert np.allclose(R0, traj[12][1], atol=1e-12)

    # 3) Discrete midpoint linear + SLERP interpolation exact on constant-velocity rotation
    R_a = np.eye(3)
    R_b = Rotation.from_euler("z", 40.0, degrees=True).as_matrix()
    simple = [(np.array([0.0, 0.0, 0.0]), R_a), (np.array([1.0, 2.0, 3.0]), R_b)]
    p_mid, R_mid = pose_at_time_offset(simple, frame_idx=0, delta_s=0.5 * dt, dt=dt, is_readme=False)
    assert np.allclose(p_mid, [0.5, 1.0, 1.5], atol=1e-12)
    R_mid_expected = Rotation.from_euler("z", 20.0, degrees=True).as_matrix()
    assert np.allclose(R_mid, R_mid_expected, atol=1e-12)
