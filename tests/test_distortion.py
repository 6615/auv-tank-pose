"""Iterative undistortion convergence test across full 1920x1080 image including corners (WP5.1)."""

from __future__ import annotations

import numpy as np

from auv_tank_pose import SubmergedCamera


def test_flatport_undistort_roundtrip_with_radial_distortion() -> None:
    K = np.array([[965.5, 0.0, 960.0], [0.0, 965.5, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([-0.20, 0.03, 0.0, 0.0, 0.0], dtype=np.float64)
    cam = SubmergedCamera(
        K=K,
        T_w_c=np.eye(4),
        port_type="flat_port",
        port_distance_m=0.008,
        port_glass_thickness_m=0.005,
        n_air=1.0003,
        n_glass=1.52,
        n_water=1.333,
        dist_coeffs=dist,
    )
    us, vs = np.meshgrid(np.linspace(0.0, 1919.0, 41), np.linspace(0.0, 1079.0, 23))
    uv = np.column_stack([us.ravel(), vs.ravel()])
    oc, dc = cam.pixel_to_water_ray_cam(uv, force_pinhole=False)
    pts_c = oc + 2.5 * dc
    uv_back, ok = cam.project_cam_point(pts_c, force_pinhole=False, return_valid=True)
    assert np.all(ok)
    max_err = float(np.max(np.linalg.norm(uv_back - uv, axis=1)))
    # Before WP5.1 fix: max_err = 3.072 px; after fix: ~1e-12 px
    assert max_err < 1e-6, f"Undistort roundtrip error too large: {max_err:.3e} px"


def test_distortion_monotonicity_check_and_camera_warning() -> None:
    """WP5.2: (-0.20, 0.03) is monotonic across 1920x1080; (-0.30, 0.10, ..., -0.015) folds back."""
    import warnings
    from auv_tank_pose.refractive_stereo import check_distortion_monotonic

    K = np.array([[965.5, 0.0, 960.0], [0.0, 965.5, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    good = np.array([-0.20, 0.03, 0.0, 0.0, 0.0], dtype=np.float64)
    bad = np.array([-0.30, 0.10, 0.0005, -0.0005, -0.015], dtype=np.float64)

    ok_good, fold_good = check_distortion_monotonic(K, good, (1920, 1080))
    assert ok_good and fold_good is None

    ok_bad, fold_bad = check_distortion_monotonic(K, bad, (1920, 1080))
    assert (not ok_bad) and (fold_bad is not None) and (fold_bad > 0.0)

    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always")
        SubmergedCamera(K=K, T_w_c=np.eye(4), dist_coeffs=bad, image_size=(1920, 1080))
        assert any(issubclass(w.category, UserWarning) for w in w_rec)
