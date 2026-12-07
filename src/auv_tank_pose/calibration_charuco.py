"""
Underwater Dual-Camera ChArUco Refractive Extrinsic & Viewport Calibration.

Designed for two submerged cameras placed at opposite inner diagonal corners
of the glass tank:
  1. Generates printable high-contrast ChArUco board images.
  2. Detects ChArUco corners across synchronized image pairs (Cam 1, Cam 2).
  3. Initializes each board pose and relative extrinsics T_{C2 <- C1}, then runs
     Joint Non-Linear Refractive Bundle Adjustment minimizing exact Snell's-law
     flat-port (or dome-port) reprojection error across all views!
  4. Optionally aligns both cameras to the Gantry Tank World Frame W given a
     reference gantry-mounted board pose T_{W <- B0}.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple
import warnings

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .refractive_stereo import SubmergedCamera, triangulate_rays_midpoint


def create_charuco_board(
    squares_x: int = 7,
    squares_y: int = 5,
    square_length_m: float = 0.080,
    marker_length_m: float = 0.060,
    dict_id: int = cv2.aruco.DICT_4X4_50,
) -> Tuple[cv2.aruco.CharucoBoard, np.ndarray]:
    """Create an OpenCV ChArUco board and return (board, chessboard_corners_3d_in_board_frame)."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard((squares_x, squares_y), square_length_m, marker_length_m, aruco_dict)
    corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float64)
    return board, corners_3d


def render_charuco_board_png(board: cv2.aruco.CharucoBoard, px_per_square: int = 200, border_squares: float = 0.25) -> np.ndarray:
    """
    Render a geometrically exact BGR image of the ChArUco board without aspect-ratio letterboxing.
    Active board area is (squares_x * px_per_square, squares_y * px_per_square), padded uniformly
    by `border_squares * px_per_square` white pixels on all 4 sides.
    """
    sx, sy = board.getChessboardSize()
    active_w, active_h = sx * px_per_square, sy * px_per_square
    gray = board.generateImage((active_w, active_h), marginSize=0, borderBits=1)
    pad = int(round(border_squares * px_per_square))
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)


def detect_charuco_corners(
    image_bgr: np.ndarray,
    board: cv2.aruco.CharucoBoard,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect sub-pixel ChArUco corners in an image. Returns (corners_uv (K,2), corner_ids (K,))."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    charuco_params = cv2.aruco.CharucoParameters()
    detector = cv2.aruco.CharucoDetector(board, charuco_params, params)
    c_corners, c_ids, _, _ = detector.detectBoard(gray)
    if c_corners is None or c_ids is None or len(c_ids) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.int32)
    return c_corners.reshape(-1, 2).astype(np.float64), c_ids.reshape(-1).astype(np.int32)


def _solve_board_pose_in_cam(
    cam: SubmergedCamera,
    board_pts_3d: np.ndarray,
    uv_obs: np.ndarray,
    corner_ids: np.ndarray,
) -> Optional[np.ndarray]:
    """Solve single-frame board pose T_{C <- B} accounting for housing refraction."""
    if len(corner_ids) < 6:
        return None
    pts_b = board_pts_3d[corner_ids]
    _, d_c = cam.pixel_to_water_ray_cam(uv_obs)
    uv_equiv = d_c[:, :2] / np.clip(d_c[:, 2:3], 1e-5, None)
    ok, rvec, tvec = cv2.solvePnP(
        pts_b.astype(np.float64),
        uv_equiv.astype(np.float64),
        np.eye(3, dtype=np.float64),
        None,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    x0 = np.concatenate([rvec.ravel(), tvec.ravel()])

    def res(x: np.ndarray) -> np.ndarray:
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        pts_c = pts_b @ R.T + x[3:6]
        min_z = cam.port_distance_m + cam.port_glass_thickness_m + 0.03
        if np.any(pts_c[:, 2] <= min_z):
            return np.full(len(pts_b) * 2, 1e3)
        proj = cam.project_cam_point(pts_c)
        return np.nan_to_num(proj - uv_obs, nan=1e3, posinf=1e3, neginf=-1e3).ravel()

    sol = least_squares(res, x0, method="lm")
    T_c_b = np.eye(4, dtype=np.float64)
    T_c_b[:3, :3] = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    T_c_b[:3, 3] = sol.x[3:6]
    return T_c_b


def calibrate_dual_submerged_rig(
    cam1_template: SubmergedCamera,
    cam2_template: SubmergedCamera,
    board_corners_3d: np.ndarray,
    detections_cam1: List[Tuple[np.ndarray, np.ndarray]],
    detections_cam2: List[Tuple[np.ndarray, np.ndarray]],
    T_w_board0: Optional[np.ndarray] = None,
    anchor_frame_idx: int = 0,
    optimize_port_distance: bool = False,
    cam2_sees_back_face: bool = False,
    board_thickness_m: float = 0.005,
    board_width_m: Optional[float] = None,
    estimate_front_back: bool = False,
    optimize_port_tilt: bool = False,
) -> Dict[str, Any]:
    """
    Joint Refractive Bundle Adjustment for Dual Submerged Cameras.
    Supports:
      - Single-sided (`cam2_sees_back_face=False`) or double-sided (`cam2_sees_back_face=True`) ChArUco board
      - Optional 6-DoF front-to-back printing misalignment refinement (`estimate_front_back=True`,
        Gaussian prior σ = 2 mm / 0.5 deg, WP5.4)
      - Optional flat-port viewport normal tilt estimation (`optimize_port_tilt=True`, bounded ±3 deg
        with Gaussian prior σ = 1 deg and parameter correlation check > 0.95, WP5.6).
    """
    n_frames = len(detections_cam1)
    if len(detections_cam2) != n_frames:
        raise ValueError(
            f"Mismatched detection list lengths: len(detections_cam1)={n_frames} vs len(detections_cam2)={len(detections_cam2)}"
        )

    if board_width_m is None:
        sq_est = float(np.min(board_corners_3d[:, 0]))
        board_width_m = float(np.max(board_corners_3d[:, 0])) + sq_est

    # Transform mapping 3D corners of Back-Face ChArUco into Front-Face Board Frame:
    # Back print sits at Z_front = +board_thickness_m (since front face is viewed from -Z_front),
    # rotated 180 deg around +Y_front centered at X = board_width_m / 2 so right-handed chirality is preserved!
    T_front_back_nom = np.eye(4, dtype=np.float64)
    if cam2_sees_back_face:
        T_front_back_nom[0, 0] = -1.0
        T_front_back_nom[2, 2] = -1.0
        T_front_back_nom[0, 3] = board_width_m
        T_front_back_nom[2, 3] = board_thickness_m
    board_corners_cam2_in_front = (
        board_corners_3d @ T_front_back_nom[:3, :3].T + T_front_back_nom[:3, 3]
        if cam2_sees_back_face
        else board_corners_3d
    )

    cam1_local = replace(cam1_template, T_w_c=np.eye(4))
    cam2_local = replace(cam2_template, T_w_c=np.eye(4))

    valid_frames = []
    T_c1_b_inits = []
    T_c2_c1_candidates = []

    for f_idx in range(n_frames):
        uv1, id1 = detections_cam1[f_idx]
        uv2, id2 = detections_cam2[f_idx]
        T_c1_b = _solve_board_pose_in_cam(cam1_local, board_corners_3d, uv1, id1)
        T_c2_b_face2 = _solve_board_pose_in_cam(cam2_local, board_corners_3d, uv2, id2)
        T_c2_b = (T_c2_b_face2 @ np.linalg.inv(T_front_back_nom)) if T_c2_b_face2 is not None else None
        if T_c1_b is not None or T_c2_b is not None:
            valid_frames.append((f_idx, T_c1_b, T_c2_b))
        if T_c1_b is not None and T_c2_b is not None:
            T_c2_c1_candidates.append(T_c2_b @ np.linalg.inv(T_c1_b))

    if not T_c2_c1_candidates:
        raise RuntimeError("Need at least 1 synchronized frame where both cameras observe >=6 ChArUco corners!")

    # Robust average of initial T_{C2 <- C1}
    rots = Rotation.from_matrix([T[:3, :3] for T in T_c2_c1_candidates])
    R_21_init = rots.mean().as_matrix()
    t_21_init = np.median(np.array([T[:3, 3] for T in T_c2_c1_candidates]), axis=0)
    T_21_init = np.eye(4, dtype=np.float64)
    T_21_init[:3, :3] = R_21_init
    T_21_init[:3, 3] = t_21_init
    T_12_init = np.linalg.inv(T_21_init)

    used_indices = []
    for f_idx, T_c1_b, T_c2_b in valid_frames:
        if T_c1_b is None and T_c2_b is not None:
            T_c1_b = T_12_init @ T_c2_b
        if T_c1_b is not None:
            used_indices.append(f_idx)
            T_c1_b_inits.append(T_c1_b)

    est_fb = bool(estimate_front_back and cam2_sees_back_face)

    # Parameter layout:
    #   [0:6]           : rvec_21(3), tvec_21(3)
    #   [opt d_port]    : d_port1, d_port2 (2)
    #   [opt tilt]      : tilt1_x, tilt1_y, tilt2_x, tilt2_y (4, radians, bounded ±3 deg)
    #   [opt front_back]: drvec_fb(3), dtvec_fb(3) (6, perturbation around T_front_back_nom)
    #   [boards]        : rvec_b_0..M-1, tvec_b_0..M-1 (6*M)
    rig_param_names: List[str] = ["r21_x", "r21_y", "r21_z", "t21_x", "t21_y", "t21_z"]
    params0 = [Rotation.from_matrix(T_21_init[:3, :3]).as_rotvec(), T_21_init[:3, 3]]
    lb_parts = [np.full(6, -np.inf)]
    ub_parts = [np.full(6, np.inf)]

    idx_dport = None
    if optimize_port_distance:
        idx_dport = sum(len(p) for p in params0)
        params0.append(np.array([cam1_local.port_distance_m, cam2_local.port_distance_m], dtype=np.float64))
        lb_parts.append(np.array([0.002, 0.002]))
        ub_parts.append(np.array([0.080, 0.080]))
        rig_param_names.extend(["d_port1", "d_port2"])

    idx_tilt = None
    tilt_bound_rad = float(np.radians(3.0))
    if optimize_port_tilt:
        idx_tilt = sum(len(p) for p in params0)
        params0.append(np.zeros(4, dtype=np.float64))
        lb_parts.append(np.full(4, -tilt_bound_rad))
        ub_parts.append(np.full(4, tilt_bound_rad))
        rig_param_names.extend(["tilt1_x", "tilt1_y", "tilt2_x", "tilt2_y"])

    idx_fb = None
    if est_fb:
        idx_fb = sum(len(p) for p in params0)
        params0.append(np.zeros(6, dtype=np.float64))
        lb_parts.append(np.full(6, -np.inf))
        ub_parts.append(np.full(6, np.inf))
        rig_param_names.extend(["fb_rx", "fb_ry", "fb_rz", "fb_tx", "fb_ty", "fb_tz"])

    offset = sum(len(p) for p in params0)
    for Tb in T_c1_b_inits:
        params0.extend([Rotation.from_matrix(Tb[:3, :3]).as_rotvec(), Tb[:3, 3]])
        lb_parts.append(np.full(6, -np.inf))
        ub_parts.append(np.full(6, np.inf))
    x0 = np.concatenate(params0)
    lb = np.concatenate(lb_parts)
    ub = np.concatenate(ub_parts)

    sigma_px_prior = 0.25  # typical sub-pixel corner noise scale for Gaussian MAP priors

    def _tilt_normal(rx: float, ry: float) -> np.ndarray:
        return Rotation.from_euler("xy", [rx, ry], degrees=False).as_matrix() @ np.array([0.0, 0.0, 1.0])

    def _unpack_rig(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, SubmergedCamera, SubmergedCamera, np.ndarray]:
        R_21 = Rotation.from_rotvec(x[0:3]).as_matrix()
        t_21 = x[3:6]
        d1 = float(np.clip(x[idx_dport], 0.002, 0.08)) if idx_dport is not None else cam1_local.port_distance_m
        d2 = float(np.clip(x[idx_dport + 1], 0.002, 0.08)) if idx_dport is not None else cam2_local.port_distance_m
        n1 = _tilt_normal(float(x[idx_tilt]), float(x[idx_tilt + 1])) if idx_tilt is not None else cam1_local.port_normal_cam
        n2 = _tilt_normal(float(x[idx_tilt + 2]), float(x[idx_tilt + 3])) if idx_tilt is not None else cam2_local.port_normal_cam
        c1_curr = (
            replace(cam1_local, port_distance_m=d1, port_normal_cam=n1)
            if (idx_dport is not None or idx_tilt is not None)
            else cam1_local
        )
        c2_curr = (
            replace(cam2_local, port_distance_m=d2, port_normal_cam=n2)
            if (idx_dport is not None or idx_tilt is not None)
            else cam2_local
        )
        if idx_fb is not None:
            T_delta = np.eye(4, dtype=np.float64)
            T_delta[:3, :3] = Rotation.from_rotvec(x[idx_fb : idx_fb + 3]).as_matrix()
            T_delta[:3, 3] = x[idx_fb + 3 : idx_fb + 6]
            T_fb_cur = T_front_back_nom @ T_delta
            pts2_in_front = board_corners_3d @ T_fb_cur[:3, :3].T + T_fb_cur[:3, 3]
        else:
            pts2_in_front = board_corners_cam2_in_front
        return R_21, t_21, c1_curr, c2_curr, pts2_in_front

    def ba_residuals(x: np.ndarray) -> np.ndarray:
        R_21, t_21, c1_curr, c2_curr, pts2_in_front = _unpack_rig(x)
        res = []
        for m_idx, f_idx in enumerate(used_indices):
            idx_base = offset + 6 * m_idx
            R_1b = Rotation.from_rotvec(x[idx_base : idx_base + 3]).as_matrix()
            t_1b = x[idx_base + 3 : idx_base + 6]

            uv1, id1 = detections_cam1[f_idx]
            if len(id1) > 0:
                pts_c1 = board_corners_3d[id1] @ R_1b.T + t_1b
                r1 = np.nan_to_num(c1_curr.project_cam_point(pts_c1) - uv1, nan=1e3, posinf=1e3, neginf=-1e3)
                res.append(r1.ravel())

            uv2, id2 = detections_cam2[f_idx]
            if len(id2) > 0:
                pts_c1_for2 = pts2_in_front[id2] @ R_1b.T + t_1b
                pts_c2 = pts_c1_for2 @ R_21.T + t_21
                r2 = np.nan_to_num(c2_curr.project_cam_point(pts_c2) - uv2, nan=1e3, posinf=1e3, neginf=-1e3)
                res.append(r2.ravel())

        # Weak Gaussian priors for optional physical nuisance parameters
        if idx_tilt is not None:
            res.append(sigma_px_prior * x[idx_tilt : idx_tilt + 4] / float(np.radians(1.0)))
        if idx_fb is not None:
            res.append(sigma_px_prior * x[idx_fb : idx_fb + 3] / float(np.radians(0.5)))
            res.append(sigma_px_prior * x[idx_fb + 3 : idx_fb + 6] / 0.002)
        return np.concatenate(res)

    has_bounds = bool(optimize_port_distance or optimize_port_tilt)
    sol = least_squares(
        ba_residuals,
        x0,
        bounds=(lb, ub) if has_bounds else (-np.inf, np.inf),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        xtol=1e-10,
        ftol=1e-10,
    )
    if not sol.success or not np.all(np.isfinite(sol.x)):
        raise RuntimeError(f"Refractive bundle adjustment failed to converge: {sol.message}")

    R_21_opt, t_21_opt, c1_opt_local, c2_opt_local, _ = _unpack_rig(sol.x)
    T_c2_c1_opt = np.eye(4, dtype=np.float64)
    T_c2_c1_opt[:3, :3] = R_21_opt
    T_c2_c1_opt[:3, 3] = t_21_opt
    d1_opt, d2_opt = c1_opt_local.port_distance_m, c2_opt_local.port_distance_m

    T_front_back_est = T_front_back_nom.copy()
    fb_delta_mm = 0.0
    fb_delta_deg = 0.0
    if idx_fb is not None:
        T_delta_opt = np.eye(4, dtype=np.float64)
        T_delta_opt[:3, :3] = Rotation.from_rotvec(sol.x[idx_fb : idx_fb + 3]).as_matrix()
        T_delta_opt[:3, 3] = sol.x[idx_fb + 3 : idx_fb + 6]
        T_front_back_est = T_front_back_nom @ T_delta_opt
        fb_delta_mm = float(np.linalg.norm(sol.x[idx_fb + 3 : idx_fb + 6]) * 1000.0)
        fb_delta_deg = float(np.degrees(np.linalg.norm(sol.x[idx_fb : idx_fb + 3])))

    tilt1_deg = [0.0, 0.0]
    tilt2_deg = [0.0, 0.0]
    if idx_tilt is not None:
        tilt1_deg = [float(np.degrees(sol.x[idx_tilt])), float(np.degrees(sol.x[idx_tilt + 1]))]
        tilt2_deg = [float(np.degrees(sol.x[idx_tilt + 2])), float(np.degrees(sol.x[idx_tilt + 3]))]

    # Parameter correlation analysis for rig parameters (WP5.6)
    rig_param_corr: Optional[np.ndarray] = None
    high_corr_pairs: List[Tuple[str, str, float]] = []
    if optimize_port_tilt and sol.jac is not None:
        J = np.asarray(sol.jac, dtype=np.float64)
        try:
            JTJ = J.T @ J
            cov_full = np.linalg.pinv(JTJ, rcond=1e-12)
            cov_rig = cov_full[:offset, :offset]
            stds = np.sqrt(np.clip(np.diag(cov_rig), 1e-24, None))
            corr = cov_rig / np.outer(stds, stds)
            corr = np.clip(corr, -1.0, 1.0)
            rig_param_corr = corr
            for i in range(offset):
                for j in range(i + 1, offset):
                    c_ij = float(corr[i, j])
                    if abs(c_ij) > 0.95:
                        high_corr_pairs.append((rig_param_names[i], rig_param_names[j], round(c_ij, 4)))
            if high_corr_pairs:
                warnings.warn(
                    f"Strong parameter correlation (>0.95) detected during port-tilt calibration: {high_corr_pairs}",
                    UserWarning,
                    stacklevel=2,
                )
        except Exception:
            pass

    # World alignment using specified anchor frame board pose T_{W <- B_anchor} if supplied
    if T_w_board0 is not None:
        if anchor_frame_idx not in used_indices:
            raise RuntimeError(
                f"World anchor frame {anchor_frame_idx} had insufficient ChArUco detections; "
                "refusing to silently fall back to Cam 1 optical frame!"
            )
        m_anchor = used_indices.index(anchor_frame_idx)
        idx_a = offset + 6 * m_anchor
        T_c1_ba = np.eye(4, dtype=np.float64)
        T_c1_ba[:3, :3] = Rotation.from_rotvec(sol.x[idx_a : idx_a + 3]).as_matrix()
        T_c1_ba[:3, 3] = sol.x[idx_a + 3 : idx_a + 6]
        T_w_c1 = np.asarray(T_w_board0, dtype=np.float64) @ np.linalg.inv(T_c1_ba)
        world_frame = "tank_world"
    else:
        T_w_c1 = np.eye(4, dtype=np.float64)
        world_frame = "cam1_optical_unanchored"

    T_w_c2 = T_w_c1 @ np.linalg.inv(T_c2_c1_opt)

    cam1_opt = replace(cam1_template, T_w_c=T_w_c1, port_distance_m=d1_opt, port_normal_cam=c1_opt_local.port_normal_cam)
    cam2_opt = replace(cam2_template, T_w_c=T_w_c2, port_distance_m=d2_opt, port_normal_cam=c2_opt_local.port_normal_cam)

    # Compute pure pixel reprojection RMSE (excluding optional prior terms)
    n_prior_res = (4 if idx_tilt is not None else 0) + (6 if idx_fb is not None else 0)
    pix_fun = sol.fun[: len(sol.fun) - n_prior_res] if n_prior_res > 0 else sol.fun
    rmse_px = float(np.sqrt(np.mean(pix_fun**2)))

    board_poses_w: Dict[int, np.ndarray] = {}
    for m_idx, f_idx in enumerate(used_indices):
        idx_base = offset + 6 * m_idx
        T_c1_b = np.eye(4, dtype=np.float64)
        T_c1_b[:3, :3] = Rotation.from_rotvec(sol.x[idx_base : idx_base + 3]).as_matrix()
        T_c1_b[:3, 3] = sol.x[idx_base + 3 : idx_base + 6]
        board_poses_w[f_idx] = T_w_c1 @ T_c1_b

    return {
        "world_frame": world_frame,
        "ba_converged": bool(sol.success),
        "T_c2_c1": T_c2_c1_opt,
        "T_w_c1": T_w_c1,
        "T_w_c2": T_w_c2,
        "port_distance_cam1_m": d1_opt,
        "port_distance_cam2_m": d2_opt,
        "port_tilt_cam1_deg": tilt1_deg,
        "port_tilt_cam2_deg": tilt2_deg,
        "T_front_back_est": T_front_back_est,
        "front_back_delta_mm": fb_delta_mm,
        "front_back_delta_deg": fb_delta_deg,
        "rig_param_names": rig_param_names,
        "rig_param_corr": rig_param_corr,
        "high_corr_pairs": high_corr_pairs,
        "reproj_rmse_px": rmse_px,
        "num_frames_used": len(used_indices),
        "board_poses_w": board_poses_w,
        "cam1_opt": cam1_opt,
        "cam2_opt": cam2_opt,
    }


def evaluate_dual_calibration_diagnostics(
    cam1_template: SubmergedCamera,
    cam2_template: SubmergedCamera,
    cam1_opt: SubmergedCamera,
    cam2_opt: SubmergedCamera,
    board_corners_3d: np.ndarray,
    detections_cam1: List[Tuple[np.ndarray, np.ndarray]],
    detections_cam2: List[Tuple[np.ndarray, np.ndarray]],
    squares_x: int,
    squares_y: int,
    square_len_m: float,
    board_poses_w: Dict[int, np.ndarray],
    cam2_sees_back_face: bool = False,
    T_front_back: Optional[np.ndarray] = None,
    board_thickness_m: float = 0.005,
    board_width_m: Optional[float] = None,
    optimize_port_distance: bool = False,
    estimate_front_back: bool = False,
    optimize_port_tilt: bool = False,
    holdout_fraction: float = 0.20,
) -> Dict[str, Any]:
    """
    WP5.4 post-calibration verification diagnostics:
      1. 20% holdout reprojection RMS (fits rig on 80% of frames, evaluates frozen rig on 20% holdout).
      2. Dual-camera triangulated adjacent-corner spacing error vs physical `square_len_m`
         (median scale bias + MAD in mm).
    """
    n_frames = len(detections_cam1)
    if board_width_m is None:
        board_width_m = float(squares_x) * float(square_len_m)

    if T_front_back is None:
        T_front_back = np.eye(4, dtype=np.float64)
        if cam2_sees_back_face:
            T_front_back[0, 0] = -1.0
            T_front_back[2, 2] = -1.0
            T_front_back[0, 3] = board_width_m
            T_front_back[2, 3] = board_thickness_m

    board_corners_cam2_in_front = (
        board_corners_3d @ T_front_back[:3, :3].T + T_front_back[:3, 3]
        if cam2_sees_back_face
        else board_corners_3d
    )

    # --- 1. 20% Holdout Reprojection RMS ---
    both_indices = [i for i in range(n_frames) if len(detections_cam1[i][1]) >= 6 and len(detections_cam2[i][1]) >= 6]
    holdout_rms_px = float("nan")
    holdout_indices: List[int] = []
    if len(both_indices) >= 5:
        n_hold = max(1, int(round(len(both_indices) * holdout_fraction)))
        step = max(1, len(both_indices) // n_hold)
        holdout_indices = [both_indices[k] for k in range(step - 1, len(both_indices), step)][:n_hold]
        train_indices = [i for i in range(n_frames) if i not in set(holdout_indices)]
        try:
            tr_res = calibrate_dual_submerged_rig(
                cam1_template,
                cam2_template,
                board_corners_3d,
                [detections_cam1[i] for i in train_indices],
                [detections_cam2[i] for i in train_indices],
                optimize_port_distance=optimize_port_distance,
                cam2_sees_back_face=cam2_sees_back_face,
                board_thickness_m=board_thickness_m,
                board_width_m=board_width_m,
                estimate_front_back=estimate_front_back,
                optimize_port_tilt=optimize_port_tilt,
            )
            c1_tr, c2_tr = tr_res["cam1_opt"], tr_res["cam2_opt"]
            T_fb_tr = tr_res["T_front_back_est"]
            pts2_tr = (
                board_corners_3d @ T_fb_tr[:3, :3].T + T_fb_tr[:3, 3]
                if cam2_sees_back_face
                else board_corners_3d
            )
            hold_res_all = []
            for h_idx in holdout_indices:
                uv1, id1 = detections_cam1[h_idx]
                uv2, id2 = detections_cam2[h_idx]
                T_c1_b = _solve_board_pose_in_cam(replace(c1_tr, T_w_c=np.eye(4)), board_corners_3d, uv1, id1)
                if T_c1_b is None:
                    continue
                T_w_b_init = c1_tr.T_w_c @ T_c1_b
                x_h0 = np.concatenate([Rotation.from_matrix(T_w_b_init[:3, :3]).as_rotvec(), T_w_b_init[:3, 3]])

                def _h_res(x_h: np.ndarray) -> np.ndarray:
                    Rh = Rotation.from_rotvec(x_h[:3]).as_matrix()
                    th = x_h[3:6]
                    r1 = c1_tr.project_world_point(board_corners_3d[id1] @ Rh.T + th) - uv1
                    r2 = c2_tr.project_world_point(pts2_tr[id2] @ Rh.T + th) - uv2
                    return np.nan_to_num(np.concatenate([r1.ravel(), r2.ravel()]), nan=1e3)

                sol_h = least_squares(_h_res, x_h0, method="lm")
                hold_res_all.append(sol_h.fun)
            if hold_res_all:
                holdout_rms_px = float(np.sqrt(np.mean(np.concatenate(hold_res_all) ** 2)))
        except Exception:
            holdout_rms_px = float("nan")

    # --- 2. Triangulated Adjacent-Corner Scale Check ---
    nx, ny = int(squares_x) - 1, int(squares_y) - 1
    # Map each front corner k to its matching back corner index k_back (exact same x,y on opposite face)
    if cam2_sees_back_face:
        back_match: Dict[int, int] = {}
        for k_f in range(len(board_corners_3d)):
            dxy = np.linalg.norm(board_corners_cam2_in_front[:, :2] - board_corners_3d[k_f, :2], axis=1)
            k_b = int(np.argmin(dxy))
            if dxy[k_b] < 0.01 * square_len_m + 0.005:
                back_match[k_f] = k_b
    else:
        back_match = {k: k for k in range(len(board_corners_3d))}

    scale_errs_mm: List[float] = []
    for f_idx, T_wb in board_poses_w.items():
        uv1, id1 = detections_cam1[f_idx]
        uv2, id2 = detections_cam2[f_idx]
        if len(id1) < 2 or len(id2) < 2:
            continue
        map1 = {int(cid): uv1[i] for i, cid in enumerate(id1)}
        map2 = {int(cid): uv2[i] for i, cid in enumerate(id2)}
        R_wb = T_wb[:3, :3]
        tri_pts: Dict[int, np.ndarray] = {}
        for k_f, u1 in map1.items():
            k_b = back_match.get(k_f)
            if k_b is None or k_b not in map2:
                continue
            u2 = map2[k_b]
            o1, d1 = cam1_opt.pixel_to_water_ray_world(u1[None, :])
            o2, d2 = cam2_opt.pixel_to_water_ray_world(u2[None, :])
            # Align back-face corner to front-face corner using known T_front_back offset in world frame
            offset_b = board_corners_cam2_in_front[k_b] - board_corners_3d[k_f]
            o2_aligned = o2[0] - (R_wb @ offset_b)
            p_tri, _ = triangulate_rays_midpoint(
                np.vstack([o1[0], o2_aligned]), np.vstack([d1[0], d2[0]])
            )
            if np.all(np.isfinite(p_tri)):
                tri_pts[k_f] = p_tri

        # Adjacent chessboard corners on (nx, ny) grid
        for iy in range(ny):
            for ix in range(nx):
                k0 = iy * nx + ix
                if k0 not in tri_pts:
                    continue
                if ix + 1 < nx and (k0 + 1) in tri_pts:
                    dist_m = float(np.linalg.norm(tri_pts[k0 + 1] - tri_pts[k0]))
                    scale_errs_mm.append((dist_m - square_len_m) * 1000.0)
                if iy + 1 < ny and (k0 + nx) in tri_pts:
                    dist_m = float(np.linalg.norm(tri_pts[k0 + nx] - tri_pts[k0]))
                    scale_errs_mm.append((dist_m - square_len_m) * 1000.0)

    if scale_errs_mm:
        arr = np.asarray(scale_errs_mm, dtype=np.float64)
        med_bias = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med_bias)))
    else:
        med_bias, mad = float("nan"), float("nan")

    return {
        "holdout_frame_indices": holdout_indices,
        "holdout_reproj_rmse_px": round(holdout_rms_px, 4) if np.isfinite(holdout_rms_px) else None,
        "adjacent_corner_scale_check": {
            "n_adjacent_pairs": len(scale_errs_mm),
            "median_bias_mm": round(med_bias, 4) if np.isfinite(med_bias) else None,
            "mad_mm": round(mad, 4) if np.isfinite(mad) else None,
            "expected_square_len_mm": round(square_len_m * 1000.0, 3),
        },
    }
