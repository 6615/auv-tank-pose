"""Aspect-preserving 2:1 torpedo ROI crop & exact sub-pixel coordinate transforms."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple
import cv2
import numpy as np


def extract_torpedo_roi(
    img_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    out_w: int = 384,
    out_h: int = 192,
    pad_scale: float = 1.38,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Crop an isotropic aspect-preserving 2:1 window around bbox_xyxy = [x0, y0, x1, y1]
    and resize to (out_w, out_h) = (384, 192).
    """
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    bw = max(x1 - x0, 24.0)
    bh = max(y1 - y0, 12.0)

    aspect = float(out_w) / float(out_h)  # 2.0
    span_w = max(bw, aspect * bh, 56.0) * pad_scale
    span_h = span_w / aspect

    left = cx - 0.5 * span_w
    top = cy - 0.5 * span_h
    sx = float(out_w) / span_w
    sy = float(out_h) / span_h

    M = np.array(
        [
            [sx, 0.0, sx * (0.5 - left) - 0.5],
            [0.0, sy, sy * (0.5 - top) - 0.5],
        ],
        dtype=np.float32,
    )
    crop = cv2.warpAffine(
        img_bgr,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(64, 64, 64),
    )
    meta = {
        "left": left,
        "top": top,
        "span_w": span_w,
        "span_h": span_h,
        "out_w": float(out_w),
        "out_h": float(out_h),
    }
    return crop, meta


def full_uv_to_roi_norm(uv_full: np.ndarray, meta: Dict[str, float]) -> np.ndarray:
    uv = np.asarray(uv_full, dtype=np.float64)
    u_n = (uv[..., 0] + 0.5 - meta["left"]) / meta["span_w"]
    v_n = (uv[..., 1] + 0.5 - meta["top"]) / meta["span_h"]
    return np.stack([u_n, v_n], axis=-1)


def roi_norm_to_full_uv(uv_norm: np.ndarray, meta: Dict[str, float]) -> np.ndarray:
    un = np.asarray(uv_norm, dtype=np.float64)
    u_f = un[..., 0] * meta["span_w"] + meta["left"] - 0.5
    v_f = un[..., 1] * meta["span_h"] + meta["top"] - 0.5
    return np.stack([u_f, v_f], axis=-1)
