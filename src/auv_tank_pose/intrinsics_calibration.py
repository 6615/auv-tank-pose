"""In-air flat-port camera intrinsics and lens distortion calibration (WP5.3)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .calibration_charuco import detect_charuco_corners
from .refractive_stereo import SubmergedCamera, check_distortion_monotonic


def collect_charuco_points(
    images: Sequence[np.ndarray],
    board: cv2.aruco.CharucoBoard,
    min_corners: int = 8,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Detect ChArUco corners across a sequence of images and match to 3D board coordinates.
    Views with fewer than `min_corners` (default 8) detected corners are discarded.
    Returns list of `(obj_pts (K,3), img_pts (K,2), ids (K,))`.
    """
    all_corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    collected: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for img in images:
        if img is None:
            continue
        uv, ids = detect_charuco_corners(img, board)
        if len(ids) < int(min_corners):
            continue
        obj = all_corners_3d[ids].astype(np.float64)
        collected.append((obj, uv.astype(np.float64), ids.astype(np.int32)))
    return collected


def _compute_coverage_16x9(img_list: Sequence[np.ndarray], image_size: Tuple[int, int]) -> float:
    W, H = float(image_size[0]), float(image_size[1])
    grid = np.zeros((9, 16), dtype=bool)
    for uv in img_list:
        if len(uv) == 0:
            continue
        gx = np.clip((uv[:, 0] / W * 16.0).astype(int), 0, 15)
        gy = np.clip((uv[:, 1] / H * 9.0).astype(int), 0, 8)
        grid[gy, gx] = True
    return float(np.mean(grid))


def _pinhole_view_rms(
    obj_list: Sequence[np.ndarray],
    img_list: Sequence[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
    rvecs: Sequence[np.ndarray],
    tvecs: Sequence[np.ndarray],
) -> Tuple[float, List[float], List[float]]:
    all_sq = []
    view_rms = []
    view_z = []
    for obj, img, rv, tv in zip(obj_list, img_list, rvecs, tvecs):
        proj, _ = cv2.projectPoints(obj.astype(np.float64), rv, tv, K, dist)
        err = proj.reshape(-1, 2) - img.astype(np.float64)
        sq = np.sum(err * err, axis=1)
        all_sq.append(sq)
        view_rms.append(float(np.sqrt(np.mean(sq))))
        R = Rotation.from_rotvec(np.asarray(rv, dtype=np.float64).ravel()).as_matrix()
        pts_c = obj @ R.T + np.asarray(tv, dtype=np.float64).ravel()
        view_z.append(float(np.mean(pts_c[:, 2])))
    total_rms = float(np.sqrt(np.mean(np.concatenate(all_sq))))
    return total_rms, view_rms, view_z


def calibrate_intrinsics_in_air(
    obj_list: Sequence[np.ndarray],
    img_list: Sequence[np.ndarray],
    image_size: Tuple[int, int],
    model: str = "k5",
    flat_port: Optional[Mapping[str, float]] = None,
    fix_aspect_ratio: bool = False,
) -> Dict[str, Any]:
    """
    Two-stage in-air camera calibration through a waterproof flat-port housing (WP5.3):
      - Step 1: OpenCV `cv2.calibrateCamera` (`model="k5"` or `"rational"`), with up to 2 rounds
        of outlier view rejection (> 3x median view RMS).
      - Step 2 (when `flat_port={"glass_thickness_m": ..., "n_glass": ...}` is provided):
        Joint non-linear least-squares (`soft_l1`, `f_scale=1.0`) refining `K`, `dist`, and all
        board poses using exact air-glass-air Snell refraction through the flat viewport!

    Raises `ValueError` if the resulting distortion model fails `check_distortion_monotonic`.
    """
    if model not in ("k5", "rational"):
        raise ValueError(f"Unsupported distortion model='{model}'; expected 'k5' or 'rational'.")
    if len(obj_list) != len(img_list) or len(obj_list) < 4:
        raise ValueError("Need at least 4 matched (obj_pts, img_pts) views for calibration.")

    W, H = int(image_size[0]), int(image_size[1])
    flags = 0
    if model == "rational":
        flags |= cv2.CALIB_RATIONAL_MODEL
    if fix_aspect_ratio:
        flags |= cv2.CALIB_FIX_ASPECT_RATIO

    kept = list(range(len(obj_list)))
    dropped: List[int] = []

    K1 = np.eye(3, dtype=np.float64)
    d1 = np.zeros(8 if model == "rational" else 5, dtype=np.float64)
    rvecs1: List[np.ndarray] = []
    tvecs1: List[np.ndarray] = []
    rms1 = float("nan")
    view_rms1: List[float] = []
    view_z1: List[float] = []

    for trim_round in range(3):
        o_cv = [np.asarray(obj_list[i], dtype=np.float32) for i in kept]
        p_cv = [np.asarray(img_list[i], dtype=np.float32).reshape(-1, 1, 2) for i in kept]
        _, K1, d1_raw, rvecs1, tvecs1 = cv2.calibrateCamera(o_cv, p_cv, (W, H), None, None, flags=flags)
        n_dist = 8 if model == "rational" else 5
        d1 = np.zeros(n_dist, dtype=np.float64)
        flat_d = np.asarray(d1_raw, dtype=np.float64).ravel()
        d1[: min(n_dist, len(flat_d))] = flat_d[: min(n_dist, len(flat_d))]

        rms1, view_rms1, view_z1 = _pinhole_view_rms(
            [obj_list[i] for i in kept], [img_list[i] for i in kept], K1, d1, rvecs1, tvecs1
        )
        if trim_round >= 2 or len(kept) <= 6:
            break
        med_r = float(np.median(view_rms1))
        # Floor at 0.25 px so genuine ~0.2-0.5 px flat-port parallax on clean views is not falsely trimmed as an outlier
        bad_local = [idx for idx, r in enumerate(view_rms1) if r > 3.0 * max(med_r, 0.25)]
        if not bad_local or (len(kept) - len(bad_local)) < 6:
            break
        for loc in sorted(bad_local, reverse=True):
            dropped.append(kept.pop(loc))

    dropped.sort()
    obj_kept = [np.asarray(obj_list[i], dtype=np.float64) for i in kept]
    img_kept = [np.asarray(img_list[i], dtype=np.float64) for i in kept]
    n_views = len(kept)
    n_dist = 8 if model == "rational" else 5

    step1_summary = {
        "K": K1.copy(),
        "dist": d1.copy(),
        "rms_px": rms1,
        "per_view_rms_px": list(view_rms1),
        "view_mean_z_m": list(view_z1),
    }

    K_final = K1.copy()
    d_final = d1.copy()
    rms_final = rms1
    view_rms_final = list(view_rms1)
    board_poses_final = []
    for rv, tv in zip(rvecs1, tvecs1):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_rotvec(np.asarray(rv, dtype=np.float64).ravel()).as_matrix()
        T[:3, 3] = np.asarray(tv, dtype=np.float64).ravel()
        board_poses_final.append(T)
    view_z_final = list(view_z1)
    step2_summary: Optional[Dict[str, Any]] = None

    if flat_port is not None:
        t_glass = float(flat_port["glass_thickness_m"])
        n_glass = float(flat_port["n_glass"])
        n_air = float(flat_port.get("n_air", 1.0003))
        d_port_nom = float(flat_port.get("port_distance_m", 0.008))

        n_intr = (3 if fix_aspect_ratio else 4) + n_dist
        intr0 = (
            [K1[0, 0], K1[0, 2], K1[1, 2]]
            if fix_aspect_ratio
            else [K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2]]
        )
        x0_parts = [np.asarray(intr0, dtype=np.float64), d1.copy()]
        for rv, tv in zip(rvecs1, tvecs1):
            x0_parts.append(np.asarray(rv, dtype=np.float64).ravel())
            x0_parts.append(np.asarray(tv, dtype=np.float64).ravel())
        x0 = np.concatenate(x0_parts)

        # Build Jacobian sparsity pattern so sparse TRF finite-differences run ~10x faster
        n_res = sum(len(o) * 2 for o in obj_kept)
        n_params = len(x0)
        sparsity = lil_matrix((n_res, n_params), dtype=int)
        row_off = 0
        for v_i, o in enumerate(obj_kept):
            m = len(o) * 2
            sparsity[row_off : row_off + m, 0:n_intr] = 1
            p_off = n_intr + 6 * v_i
            sparsity[row_off : row_off + m, p_off : p_off + 6] = 1
            row_off += m

        def _unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            if fix_aspect_ratio:
                fx = fy = float(x[0])
                cx, cy = float(x[1]), float(x[2])
                dist_v = x[3 : 3 + n_dist]
            else:
                fx, fy, cx, cy = float(x[0]), float(x[1]), float(x[2]), float(x[3])
                dist_v = x[4 : 4 + n_dist]
            K_cur = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            return K_cur, dist_v

        def _residuals(x: np.ndarray) -> np.ndarray:
            K_cur, dist_v = _unpack(x)
            cam_cur = SubmergedCamera(
                K=K_cur,
                T_w_c=np.eye(4, dtype=np.float64),
                port_type="flat_port",
                port_distance_m=d_port_nom,
                port_glass_thickness_m=t_glass,
                n_air=n_air,
                n_glass=n_glass,
                n_water=n_air,
                dist_coeffs=dist_v,
            )
            res_blocks = []
            for v_i in range(n_views):
                base = n_intr + 6 * v_i
                R_v = Rotation.from_rotvec(x[base : base + 3]).as_matrix()
                t_v = x[base + 3 : base + 6]
                pts_c = obj_kept[v_i] @ R_v.T + t_v
                proj = cam_cur.project_cam_point(pts_c)
                diff = np.nan_to_num(proj - img_kept[v_i], nan=1e3, posinf=1e3, neginf=-1e3)
                res_blocks.append(diff.ravel())
            return np.concatenate(res_blocks)

        sol = least_squares(
            _residuals,
            x0,
            method="trf",
            loss="soft_l1",
            f_scale=1.0,
            x_scale="jac",
            jac_sparsity=sparsity,
            xtol=1e-10,
            ftol=1e-10,
            max_nfev=150,
        )
        K_final, d_final = _unpack(sol.x)
        cam_opt = SubmergedCamera(
            K=K_final,
            T_w_c=np.eye(4, dtype=np.float64),
            port_type="flat_port",
            port_distance_m=d_port_nom,
            port_glass_thickness_m=t_glass,
            n_air=n_air,
            n_glass=n_glass,
            n_water=n_air,
            dist_coeffs=d_final,
        )
        all_sq2 = []
        view_rms_final = []
        view_z_final = []
        board_poses_final = []
        for v_i in range(n_views):
            base = n_intr + 6 * v_i
            R_v = Rotation.from_rotvec(sol.x[base : base + 3]).as_matrix()
            t_v = sol.x[base + 3 : base + 6]
            T_v = np.eye(4, dtype=np.float64)
            T_v[:3, :3], T_v[:3, 3] = R_v, t_v
            board_poses_final.append(T_v)
            pts_c = obj_kept[v_i] @ R_v.T + t_v
            proj = cam_opt.project_cam_point(pts_c)
            sq = np.sum((proj - img_kept[v_i]) ** 2, axis=1)
            all_sq2.append(sq)
            view_rms_final.append(float(np.sqrt(np.mean(sq))))
            view_z_final.append(float(np.mean(pts_c[:, 2])))
        rms_final = float(np.sqrt(np.mean(np.concatenate(all_sq2))))
        step2_summary = {
            "K": K_final.copy(),
            "dist": d_final.copy(),
            "rms_px": rms_final,
            "per_view_rms_px": list(view_rms_final),
            "view_mean_z_m": list(view_z_final),
            "converged": bool(sol.success),
            "flat_port": {"glass_thickness_m": t_glass, "n_glass": n_glass, "n_air": n_air},
        }

    ok_mono, r_fold = check_distortion_monotonic(K_final, d_final, (W, H))
    if not ok_mono:
        raise ValueError(
            f"Calibrated distortion {d_final.tolist()} failed monotonicity check at normalized radius r={r_fold:.4f}!"
        )

    coverage = _compute_coverage_16x9(img_kept, (W, H))
    res_vs_dist = sorted(
        [
            {
                "view_idx": kept[i],
                "mean_z_m": round(view_z_final[i], 4),
                "step1_pinhole_rms_px": round(view_rms1[i], 4),
                "step2_flatport_rms_px": round(view_rms_final[i], 4),
            }
            for i in range(n_views)
        ],
        key=lambda d: d["mean_z_m"],
    )

    return {
        "K": K_final,
        "dist": d_final,
        "image_size": [W, H],
        "model": model,
        "rms_px": rms_final,
        "per_view_rms_px": view_rms_final,
        "board_poses": board_poses_final,
        "n_views_used": n_views,
        "kept_view_indices": kept,
        "dropped_view_indices": dropped,
        "coverage_16x9": round(coverage, 4),
        "distance_range_m": [round(float(min(view_z_final)), 4), round(float(max(view_z_final)), 4)],
        "monotonic_ok": True,
        "step1": step1_summary,
        "step2": step2_summary,
        "residual_vs_distance": res_vs_dist,
    }


def generate_air_selftest_views(
    board: cv2.aruco.CharucoBoard,
    sq_x: int = 7,
    sq_y: int = 5,
    sq_m: float = 0.080,
    glass_thickness_m: float = 0.005,
    n_glass: float = 1.52,
    seed: int = 20260503,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Render 25 synthetic air + 5 mm flat-port views across 0.45-1.48 m, ±40 deg tilt, covering all 4 corners."""
    from .calibration_charuco import render_charuco_board_png
    from .synthetic_render import render_planar_target

    K_gt = np.array([[975.2, 0.0, 968.0], [0.0, 960.7, 535.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_gt = np.array([-0.20, 0.03, 0.0005, -0.0003, 0.0], dtype=np.float64)
    W, H = 1920, 1080
    cam_gt = SubmergedCamera(
        K=K_gt,
        T_w_c=np.eye(4),
        port_type="flat_port",
        port_distance_m=0.008,
        port_glass_thickness_m=glass_thickness_m,
        n_air=1.0003,
        n_glass=n_glass,
        n_water=1.0003,
        dist_coeffs=dist_gt,
        image_size=(W, H),
    )

    border_sq = 0.25
    bpng = render_charuco_board_png(board, px_per_square=200, border_squares=border_sq)
    bw, bh, pad = sq_x * sq_m, sq_y * sq_m, border_sq * sq_m

    specs = [
        (0.45, 0.00, 0.00, 12.0, -14.0, 4.0),
        (0.50, -0.52, -0.24, 18.0, 16.0, -6.0),
        (0.50, 0.52, -0.24, 18.0, -16.0, 7.0),
        (0.50, -0.52, 0.24, -18.0, 16.0, 5.0),
        (0.50, 0.52, 0.24, -18.0, -16.0, -8.0),
        (0.62, 0.00, 0.00, 40.0, 0.0, 3.0),
        (0.62, 0.00, 0.00, -40.0, 0.0, -4.0),
        (0.64, 0.00, 0.00, 0.0, 40.0, 6.0),
        (0.64, 0.00, 0.00, 0.0, -40.0, -5.0),
        (0.76, -0.78, -0.40, 16.0, 22.0, -10.0),
        (0.76, 0.78, -0.40, 16.0, -22.0, 10.0),
        (0.76, -0.78, 0.40, -16.0, 22.0, 8.0),
        (0.76, 0.78, 0.40, -16.0, -22.0, -9.0),
        (0.88, -0.88, 0.00, 10.0, 28.0, 12.0),
        (0.88, 0.88, 0.00, -10.0, -28.0, -12.0),
        (0.92, 0.00, -0.46, 26.0, 8.0, 5.0),
        (0.92, 0.00, 0.46, -26.0, -8.0, -5.0),
        (1.18, -0.92, -0.48, 15.0, 22.0, 10.0),
        (1.18, 0.92, -0.48, 15.0, -22.0, -10.0),
        (1.18, -0.92, 0.48, -15.0, 22.0, -10.0),
        (1.18, 0.92, 0.48, -15.0, -22.0, 10.0),
        (1.30, -0.35, 0.10, 34.0, -20.0, 8.0),
        (1.34, 0.35, -0.10, -34.0, 20.0, -8.0),
        (1.44, -0.68, -0.32, 24.0, 28.0, -6.0),
        (1.48, 0.68, 0.32, -24.0, -28.0, 6.0),
    ]

    rng = np.random.default_rng(seed)
    images: List[np.ndarray] = []
    for z_m, x_norm, y_norm, rx, ry, rz in specs:
        R = Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = np.array([x_norm * z_m, y_norm * z_m, z_m]) - R @ np.array([bw * 0.5, bh * 0.5, 0.0])
        img = render_planar_target(cam_gt, bpng, bw, bh, pad, T, W, H, grid=(32, 24), background_bgr=(45, 45, 45))
        img = np.clip(img.astype(np.int16) + rng.integers(-4, 5, size=img.shape), 0, 255).astype(np.uint8)
        images.append(img)
    return images, K_gt, dist_gt
