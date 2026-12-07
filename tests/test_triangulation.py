"""Ray triangulation singularity safety and exact intersection tests."""

from __future__ import annotations

import numpy as np

from auv_tank_pose import triangulate_rays_midpoint


def test_collinear_rays_return_nan_inf() -> None:
    p_col, skew_col = triangulate_rays_midpoint(
        np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
    )
    assert np.all(np.isnan(p_col)) and np.isinf(skew_col)


def test_intersecting_noncollinear_rays_exact_midpoint() -> None:
    target = np.array([2.4, 1.8, 0.6], dtype=np.float64)
    o1 = np.array([0.2, 0.2, 0.4], dtype=np.float64)
    o2 = np.array([5.0, 3.2, 0.7], dtype=np.float64)
    d1 = (target - o1) / np.linalg.norm(target - o1)
    d2 = (target - o2) / np.linalg.norm(target - o2)
    pt, skew = triangulate_rays_midpoint(np.stack([o1, o2]), np.stack([d1, d2]))
    assert float(np.linalg.norm(pt - target)) < 1e-9
    assert skew < 1e-9
