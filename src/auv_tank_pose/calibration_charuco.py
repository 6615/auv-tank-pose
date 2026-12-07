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
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .refractive_stereo import SubmergedCamera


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
) -> Dict[str, object]:
    """
    Joint Refractive Bundle Adjustment for Dual Submerged Cameras.
    Supports both:
      - Single-sided ChArUco board (`cam2_sees_back_face=False`, placed at off-diagonal locations where both cameras see front face)
      - Double-sided back-to-back ChArUco board (`cam2_sees_back_face=True`, where a second identical ChArUco print is mounted on
        the back of a rigid plate of thickness `board_thickness_m`: T_{B_front <- B_back} rotates 180 deg around Y at X=board_width_m/2!).
    """
    n_frames = len(detections_cam1)
    assert len(detections_cam2) == n_frames

    if board_width_m is None:
        sq_est = float(np.min(board_corners_3d[:, 0]))
        board_width_m = float(np.max(board_corners_3d[:, 0])) + sq_est

    # Transform mapping 3D corners of Back-Face ChArUco into Front-Face Board Frame:
    # Back print sits at Z_front = +board_thickness_m (since front face is viewed from -Z_front),
    # rotated 180 deg around +Y_front centered at X = board_width_m / 2 so right-handed chirality is preserved!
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
        T_c2_b = (T_c2_b_face2 @ np.linalg.inv(T_front_back)) if T_c2_b_face2 is not None else None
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

    # Parameter vector: [rvec_21(3), tvec_21(3), (optional d_port1, d_port2), rvec_b_0..M-1, tvec_b_0..M-1]
    params0 = [Rotation.from_matrix(T_21_init[:3, :3]).as_rotvec(), T_21_init[:3, 3]]
    if optimize_port_distance:
        params0.append(np.array([cam1_local.port_distance_m, cam2_local.port_distance_m]))
    for Tb in T_c1_b_inits:
        params0.extend([Rotation.from_matrix(Tb[:3, :3]).as_rotvec(), Tb[:3, 3]])
    x0 = np.concatenate(params0)

    def ba_residuals(x: np.ndarray) -> np.ndarray:
        R_21 = Rotation.from_rotvec(x[0:3]).as_matrix()
        t_21 = x[3:6]
        offset = 6
        c1_curr, c2_curr = cam1_local, cam2_local
        if optimize_port_distance:
            d1, d2 = float(np.clip(x[6], 0.002, 0.08)), float(np.clip(x[7], 0.002, 0.08))
            c1_curr = replace(cam1_local, port_distance_m=d1)
            c2_curr = replace(cam2_local, port_distance_m=d2)
            offset = 8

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
                pts_c1_for2 = board_corners_cam2_in_front[id2] @ R_1b.T + t_1b
                pts_c2 = pts_c1_for2 @ R_21.T + t_21
                r2 = np.nan_to_num(c2_curr.project_cam_point(pts_c2) - uv2, nan=1e3, posinf=1e3, neginf=-1e3)
                res.append(r2.ravel())
        return np.concatenate(res)

    sol = least_squares(ba_residuals, x0, method="trf", loss="soft_l1", f_scale=2.0, xtol=1e-10, ftol=1e-10)
    if not sol.success or not np.all(np.isfinite(sol.x)):
        raise RuntimeError(f"Refractive bundle adjustment failed to converge: {sol.message}")

    T_c2_c1_opt = np.eye(4, dtype=np.float64)
    T_c2_c1_opt[:3, :3] = Rotation.from_rotvec(sol.x[0:3]).as_matrix()
    T_c2_c1_opt[:3, 3] = sol.x[3:6]

    offset = 6
    d1_opt, d2_opt = cam1_local.port_distance_m, cam2_local.port_distance_m
    if optimize_port_distance:
        d1_opt, d2_opt = float(np.clip(sol.x[6], 0.002, 0.08)), float(np.clip(sol.x[7], 0.002, 0.08))
        offset = 8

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

    cam1_opt = replace(cam1_template, T_w_c=T_w_c1, port_distance_m=d1_opt)
    cam2_opt = replace(cam2_template, T_w_c=T_w_c2, port_distance_m=d2_opt)

    rmse_px = float(np.sqrt(np.mean(sol.fun**2)))
    return {
        "world_frame": world_frame,
        "ba_converged": bool(sol.success),
        "T_c2_c1": T_c2_c1_opt,
        "T_w_c1": T_w_c1,
        "T_w_c2": T_w_c2,
        "port_distance_cam1_m": d1_opt,
        "port_distance_cam2_m": d2_opt,
        "reproj_rmse_px": rmse_px,
        "num_frames_used": len(used_indices),
        "cam1_opt": cam1_opt,
        "cam2_opt": cam2_opt,
    }
