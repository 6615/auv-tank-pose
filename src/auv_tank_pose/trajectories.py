"""Reusable 3D AUV trajectory generators (README 48-frame test curve + multi-family benchmarks)."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.spatial.transform import Rotation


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
