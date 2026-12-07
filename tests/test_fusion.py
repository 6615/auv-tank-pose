"""PoseFusion unit tests: legacy A6 bit-for-bit parity and vision_first behavior (WP7.2)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import TorpedoHydroEKF
from auv_tank_pose.fusion import PoseFusion


def _make_pose(pos, rpy_deg) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
    T[:3, 3] = pos
    return T


def test_pose_fusion_legacy_matches_original_a6_branch_frame_by_frame() -> None:
    """PoseFusion(policy='legacy') must reproduce original A6 branch state & outputs identically."""
    dt = 1.0 / 6.0
    tau_cruise = np.array([0.65, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cam_pos = np.array([0.1, 0.2, 0.8], dtype=np.float64)

    # Synthetic sequence covering: pre-init miss, init dual, normal dual, outlier reject,
    # monocular ray update, full dropout, and resumed dual updates.
    seq = [
        {"success": False, "num_active_views": 0, "T_w_b": None},
        {"success": True, "num_active_views": 2, "T_w_b": _make_pose([1.40, 2.00, 0.55], [4.0, 2.0, -5.0])},
        {"success": True, "num_active_views": 2, "T_w_b": _make_pose([1.45, 1.99, 0.55], [6.0, 2.0, -5.0])},
        {"success": True, "num_active_views": 2, "T_w_b": _make_pose([2.40, 1.20, 0.55], [55.0, 2.0, -5.0])},  # outlier
        {
            "success": True,
            "num_active_views": 1,
            "T_w_b": _make_pose([1.56, 1.97, 0.54], [8.0, 2.0, -5.0]),
            "cam_pos_w": cam_pos,
            "obs_water_ray_dir_w": np.array([0.85, 0.52, -0.10]),
        },
        {"success": False, "num_active_views": 0, "T_w_b": None},
        {"success": True, "num_active_views": 2, "T_w_b": _make_pose([1.66, 1.95, 0.53], [11.0, 1.5, -5.0])},
    ]

    # Reference: original inline A6 logic from evaluate_tro_markerless_upgrade.py
    ekf_ref: TorpedoHydroEKF | None = None
    ref_outputs = []
    ref_held = []
    for item in seq:
        na = item["num_active_views"] if item["success"] else 0
        if ekf_ref is None:
            if na >= 2:
                ekf_ref = TorpedoHydroEKF(item["T_w_b"], v_body_init=np.array([0.30, 0.0, 0.0]))
                T_sol = item["T_w_b"]
            else:
                T_sol = None
        else:
            ekf_ref.predict(dt, tau_ctrl_body=tau_cruise)
            if na >= 2:
                T_sol, acc = ekf_ref.update_pose(
                    item["T_w_b"], pos_std_m=0.011, rot_std_rad=(0.045, 0.022, 0.022), mahalanobis_gate=6.5
                )
                if not acc:
                    T_sol = None
            elif na == 1:
                T_sol, acc = ekf_ref.update_monocular_ray_pose(
                    item["T_w_b"], cam_pos_w=item["cam_pos_w"], obs_water_ray_dir_w=item["obs_water_ray_dir_w"]
                )
                if not acc:
                    T_sol = None
            else:
                T_sol = None
        ref_outputs.append(T_sol)
        ref_held.append(None if ekf_ref is None else ekf_ref.current_pose())

    fusion = PoseFusion(
        ekf_factory=lambda T0: TorpedoHydroEKF(T0, v_body_init=np.array([0.30, 0.0, 0.0])),
        policy="legacy",
        pos_std_m=0.011,
        rot_std_rad=(0.045, 0.022, 0.022),
        mahalanobis_gate=6.5,
    )
    for idx, item in enumerate(seq):
        T_out, _ = fusion.step(dt, item, tau_ctrl_body=tau_cruise)
        if ref_outputs[idx] is None:
            assert T_out is None
        else:
            assert T_out is not None
            assert np.array_equal(T_out, ref_outputs[idx])
        if ref_held[idx] is None:
            assert fusion.prior_pose() is None
        else:
            assert np.array_equal(fusion.prior_pose(), ref_held[idx])


def test_pose_fusion_vision_first_passthrough_outlier_and_coast_timeout() -> None:
    """vision_first passes raw accepted vision, bridges outliers/dropouts, and stops after max_coast_s."""
    dt = 0.25
    fusion = PoseFusion(
        ekf_factory=lambda T0: TorpedoHydroEKF(T0, motion_model="constant_velocity", max_coast_s=0.6),
        policy="vision_first",
        max_coast_s=0.6,
        pos_std_m=0.01,
        rot_std_rad=0.03,
        mahalanobis_gate=5.0,
    )

    # Frame 0: init with raw vision
    T0 = _make_pose([1.50, 1.50, 0.50], [10.0, 0.0, 0.0])
    out0, src0 = fusion.step(dt, {"success": True, "num_active_views": 2, "T_w_b": T0})
    assert src0 == "vision" and np.array_equal(out0, T0)

    # Frame 1: accepted dual vision -> must output RAW T1 (not smoothed EKF!)
    T1 = _make_pose([1.56, 1.50, 0.50], [14.0, 0.0, 0.0])
    out1, src1 = fusion.step(dt, {"success": True, "num_active_views": 2, "T_w_b": T1})
    assert src1 == "vision" and np.array_equal(out1, T1)

    # Frame 2: huge outlier -> rejected by gate, outputs EKF prediction instead of outlier!
    T_bad = _make_pose([2.90, 2.50, 0.50], [80.0, 0.0, 0.0])
    out2, src2 = fusion.step(dt, {"success": True, "num_active_views": 2, "T_w_b": T_bad})
    assert src2 == "ekf_predict" and out2 is not None
    assert float(np.linalg.norm(out2[:3, 3] - T1[:3, 3])) < 0.20

    # Frame 3: dropout at coast_time_s = 0.50 <= 0.60 -> still coasts
    out3, src3 = fusion.step(dt, {"success": False, "num_active_views": 0, "T_w_b": None})
    assert src3 == "ekf_predict" and out3 is not None

    # Frame 4: dropout at coast_time_s = 0.75 > 0.60 -> stale, returns None!
    out4, src4 = fusion.step(dt, {"success": False, "num_active_views": 0, "T_w_b": None})
    assert src4 == "none" and out4 is None
