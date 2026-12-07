"""Piecewise-homography flat-port/distorted planar target synthetic renderer (WP5.5)."""

from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np

from .refractive_stereo import SubmergedCamera


def render_planar_target(
    cam: SubmergedCamera,
    texture: np.ndarray,
    width_m: float,
    height_m: float,
    pad_m: float,
    T_w_target: np.ndarray,
    img_w: int,
    img_h: int,
    grid: Tuple[int, int] = (8, 6),
    background_bgr: Tuple[int, int, int] = (58, 44, 24),
) -> np.ndarray:
    """
    Render a physical planar target (e.g., ChArUco board) into a flat-port camera image
    using piecewise homographies across a `grid=(gx, gy)` subdivision of the target plane.

    For `grid == (8, 6)`, preserves bit-exact parity with the original calibration self-test.
    For finer grids (e.g., `(32, 24)` for high-distortion air calibration), warps each cell
    within its tight pixel bounding box for ~50x speedup while achieving sub-0.1 px fidelity.
    """
    canvas = np.full((img_h, img_w, 3), background_bgr, dtype=np.uint8)
    bh, bw = texture.shape[:2]
    x_min, x_max = -float(pad_m), float(width_m) + float(pad_m)
    y_min, y_max = -float(pad_m), float(height_m) + float(pad_m)

    quad_3d_b = np.array(
        [[x_min, y_min, 0.0], [x_max, y_min, 0.0], [x_max, y_max, 0.0], [x_min, y_max, 0.0]],
        dtype=np.float64,
    )
    quad_3d_w = quad_3d_b @ T_w_target[:3, :3].T + T_w_target[:3, 3]
    pts_c = (quad_3d_w - cam.T_w_c[:3, 3]) @ cam.T_w_c[:3, :3]
    if np.any(pts_c[:, 2] <= 0.2):
        return canvas

    gx, gy = int(grid[0]), int(grid[1])
    use_full_frame = (gx == 8 and gy == 6)
    xs = np.linspace(x_min, x_max, gx + 1)
    ys = np.linspace(y_min, y_max, gy + 1)
    if use_full_frame:
        us_tex = np.linspace(0.0, bw - 1.0, gx + 1)
        vs_tex = np.linspace(0.0, bh - 1.0, gy + 1)
    else:
        # Pixel-edge mapping [-0.5, bw - 0.5] aligns OpenCV's subpixel corner boundary (k*px - 0.5) exactly
        us_tex = np.linspace(-0.5, bw - 0.5, gx + 1)
        vs_tex = np.linspace(-0.5, bh - 0.5, gy + 1)

    grid_x, grid_y = np.meshgrid(xs, ys)
    pts_b = np.stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)], axis=-1)
    pts_w = pts_b @ T_w_target[:3, :3].T + T_w_target[:3, 3]
    uv_img = cam.project_world_point(pts_w)
    if not np.all(np.isfinite(uv_img)):
        return canvas
    uv_img = uv_img.reshape(gy + 1, gx + 1, 2)

    tex_src = texture if use_full_frame else cv2.GaussianBlur(texture, (3, 3), 0.7)
    for iy in range(gy):
        for ix in range(gx):
            src_q = np.array(
                [
                    [us_tex[ix], vs_tex[iy]],
                    [us_tex[ix + 1], vs_tex[iy]],
                    [us_tex[ix + 1], vs_tex[iy + 1]],
                    [us_tex[ix], vs_tex[iy + 1]],
                ],
                dtype=np.float32,
            )
            dst_q = np.array(
                [uv_img[iy, ix], uv_img[iy, ix + 1], uv_img[iy + 1, ix + 1], uv_img[iy + 1, ix]],
                dtype=np.float32,
            )
            if use_full_frame:
                H_mat = cv2.getPerspectiveTransform(src_q, dst_q)
                warped = cv2.warpPerspective(tex_src, H_mat, (img_w, img_h))
                mask = np.zeros((img_h, img_w), dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.round(dst_q).astype(np.int32), 255)
                canvas[mask > 0] = warped[mask > 0]
            else:
                x0 = max(0, int(np.floor(np.min(dst_q[:, 0]))) - 1)
                y0 = max(0, int(np.floor(np.min(dst_q[:, 1]))) - 1)
                x1 = min(img_w, int(np.ceil(np.max(dst_q[:, 0]))) + 2)
                y1 = min(img_h, int(np.ceil(np.max(dst_q[:, 1]))) + 2)
                if x1 <= x0 or y1 <= y0:
                    continue
                dst_local = dst_q - np.array([[x0, y0]], dtype=np.float32)
                H_mat = cv2.getPerspectiveTransform(src_q, dst_local)
                rw, rh = x1 - x0, y1 - y0
                warped = cv2.warpPerspective(tex_src, H_mat, (rw, rh), flags=cv2.INTER_AREA)
                mask = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.round(dst_local).astype(np.int32), 255)
                roi = canvas[y0:y1, x0:x1]
                roi[mask > 0] = warped[mask > 0]
    return canvas
