"""WP5.5 synthetic planar target renderer parity and high-distortion precision tests."""

from __future__ import annotations

import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

from auv_tank_pose import (
    SubmergedCamera,
    create_charuco_board,
    detect_charuco_corners,
    look_at_extrinsics,
    render_charuco_board_png,
)
from auv_tank_pose.config import cameras_from_config, load_config
from auv_tank_pose.synthetic_render import render_planar_target


# Recorded bit-exact SHA-256 prefixes from pre-refactor _warp_board_into_flatport_image
_EXPECTED_12_PAIR_HASHES = [
    ("e1db1e1e339154ef", "0b4261ef75e64c45"),
    ("0ffa0feeff89094e", "edede1b8ae45c207"),
    ("0b34051e098cb691", "269086340472ab0c"),
    ("96e1ccd0dc349fec", "6cabe81785d4fc2c"),
    ("369d95ca4109ab7e", "5fef7612c54e871f"),
    ("a1776ef262ab5e67", "7cf962de904cb9ea"),
    ("5f6bdddccab25f44", "f94170e3d62c527d"),
    ("cd1da81f7fee7312", "b764ba3ac683bf6a"),
    ("f238616d70571f09", "8044e3e0dad41011"),
    ("333752969bca3401", "c78d616e9981fd89"),
    ("aaf0ee65777598f1", "ed99d7e387cb11f2"),
    ("f37a07e72f93698b", "0a053b9d4e6d4b18"),
]


def test_render_planar_target_default_grid_matches_legacy_selftest_bit_for_bit() -> None:
    cfg = load_config("configs/tank_and_cameras.yaml")
    res_w, res_h = cfg["cameras"]["resolution"]
    cams = cameras_from_config(cfg)
    board, _ = create_charuco_board(7, 5, 0.080, 0.060)
    bpng = render_charuco_board_png(board, 200, 0.25)
    bw, bh, pad = 7 * 0.080, 5 * 0.080, 0.25 * 0.080
    Tfb = np.eye(4)
    Tfb[0, 0], Tfb[2, 2], Tfb[0, 3], Tfb[2, 3] = -1.0, -1.0, bw, 0.005
    Lx, Ly = cfg["tank"]["length_m"], cfg["tank"]["width_m"]

    for i in range(12):
        cw = np.array([Lx * 0.5 + 0.14 * (i - 5.5), Ly * 0.5 + 0.20 * np.sin(i * 0.9), 0.54 + 0.08 * np.cos(i * 1.1)])
        base = look_at_extrinsics(cw, cw + (cw - cams[0].T_w_c[:3, 3]))
        dR = Rotation.from_euler("xyz", [12 * np.sin(i), 15 * np.cos(i * 0.8), 10 * np.sin(i * 1.3)], degrees=True).as_matrix()
        Rwb = base[:3, :3] @ dR
        Tf = np.eye(4)
        Tf[:3, :3], Tf[:3, 3] = Rwb, cw - Rwb @ np.array([bw * 0.5, bh * 0.5, 0.0])
        Tb = Tf @ Tfb
        im1 = render_planar_target(cams[0], bpng, bw, bh, pad, Tf, res_w, res_h)
        im2 = render_planar_target(cams[1], bpng, bw, bh, pad, Tb, res_w, res_h)
        h1 = hashlib.sha256(im1.tobytes()).hexdigest()[:16]
        h2 = hashlib.sha256(im2.tobytes()).hexdigest()[:16]
        assert (h1, h2) == _EXPECTED_12_PAIR_HASHES[i], f"Mismatch on pair {i}: {(h1, h2)}"


def test_render_planar_target_fine_grid_high_distortion_precision() -> None:
    """WP5.5: Air + 5mm glass + (-0.20, 0.03) at 0.5 m: (32,24) must beat (8,6) and hit med <0.1, p95 <0.2 px."""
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
        n_water=1.0003,
        dist_coeffs=dist,
        image_size=(1920, 1080),
    )
    board, corners_3d = create_charuco_board(7, 5, 0.080, 0.060)
    bpng = render_charuco_board_png(board, 200, 0.25)
    bw, bh, pad = 7 * 0.080, 5 * 0.080, 0.25 * 0.080

    # Place board at Z = 0.50 m filling most of the 1920x1080 frame with slight tilt
    R = Rotation.from_euler("xyz", [8.0, -10.0, 3.0], degrees=True).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.array([0.0, 0.0, 0.50]) - R @ np.array([bw * 0.5, bh * 0.5, 0.0])

    pts_w = corners_3d @ R.T + T[:3, 3]
    uv_gt = cam.project_world_point(pts_w)

    errs = {}
    for grid in ((8, 6), (32, 24)):
        img = render_planar_target(cam, bpng, bw, bh, pad, T, 1920, 1080, grid=grid)
        uv_det, ids = detect_charuco_corners(img, board)
        assert len(ids) >= 20, f"Detected too few corners ({len(ids)}) for grid={grid}"
        e = np.linalg.norm(uv_det - uv_gt[ids], axis=1)
        errs[grid] = (float(np.median(e)), float(np.percentile(e, 95)))

    med8, p95_8 = errs[(8, 6)]
    med32, p95_32 = errs[(32, 24)]
    print(f"\n[WP5.5] grid=(8,6): med={med8:.4f} px, p95={p95_8:.4f} px | grid=(32,24): med={med32:.4f} px, p95={p95_32:.4f} px")
    assert med32 < 0.10, f"Expected (32,24) median < 0.10 px, got {med32:.4f}"
    assert p95_32 < 0.20, f"Expected (32,24) p95 < 0.20 px, got {p95_32:.4f}"
    assert med32 <= med8 + 0.05
