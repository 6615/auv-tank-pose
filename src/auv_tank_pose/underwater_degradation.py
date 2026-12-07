"""Parametric synthetic underwater optical degradation models (in-family & OOD)."""

from __future__ import annotations

import cv2
import numpy as np


def degrade_underwater_image(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    severity: float = 1.0,
) -> np.ndarray:
    """
    Parametric image-space underwater optical corruption (channel-dependent attenuation,
    vertical veiling backscatter, micro-bubble speckles, blur, gamma & sensor noise).
    Note: Used for domain-randomization training and synthetic corruption robustness tests.
    """
    img = img_bgr.astype(np.float32) / 255.0
    H, W = img.shape[:2]

    t_b = float(rng.uniform(0.62, 0.94) ** severity)
    t_g = float(rng.uniform(0.68, 0.96) ** severity)
    t_r = float(rng.uniform(0.35, 0.78) ** severity)
    trans = np.array([t_b, t_g, t_r], dtype=np.float32).reshape(1, 1, 3)

    b_inf = np.array(
        [rng.uniform(0.18, 0.42), rng.uniform(0.26, 0.52), rng.uniform(0.08, 0.24)],
        dtype=np.float32,
    ).reshape(1, 1, 3)

    grad_y = np.linspace(1.08, 0.88, H, dtype=np.float32).reshape(H, 1, 1)
    out = img * trans + (1.0 - trans) * (b_inf * grad_y)

    n_specks = int(round(rng.uniform(18, 65) * severity))
    for _ in range(n_specks):
        sx = int(rng.integers(0, max(1, W)))
        sy = int(rng.integers(0, max(1, H)))
        rad = int(rng.integers(1, 4))
        val = float(rng.uniform(0.45, 0.88))
        cv2.circle(out, (sx, sy), rad, (val, val, val * 0.9), -1)

    if rng.random() < min(0.85, 0.55 * severity):
        ksize = 3 if severity <= 1.0 else 5
        sigma = float(rng.uniform(0.5, 1.15 * severity))
        out = cv2.GaussianBlur(out, (ksize, ksize), sigma)

    gamma = float(rng.uniform(0.82, 1.22))
    out = np.clip(out, 1e-4, 1.0) ** gamma
    noise_std = float(rng.uniform(0.006, 0.022) * severity)
    out = out + rng.standard_normal(out.shape, dtype=np.float32) * noise_std

    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def degrade_ood_camera_stream(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Out-of-Distribution (OOD) visual corruption NEVER used during training:
      - Yellow-brown sediment scattering + radial lens vignetting + off-axis spotlight glare
      - Directional horizontal motion blur (5x1 kernel) + heavy JPEG/H.264 block quantization (Q=28).
    """
    img = img_bgr.astype(np.float32) / 255.0
    H, W = img.shape[:2]

    # Warm turbid yellow-brown cast (opposite of training cyan-green cast)
    trans = np.array([0.52, 0.74, 0.78], dtype=np.float32).reshape(1, 1, 3)
    sediment = np.array([0.14, 0.28, 0.31], dtype=np.float32).reshape(1, 1, 3)
    out = img * trans + (1.0 - trans) * sediment

    # Radial vignetting + off-center surface glare glow
    yy, xx = np.meshgrid(
        np.linspace(-1, 1, H, dtype=np.float32),
        np.linspace(-1, 1, W, dtype=np.float32),
        indexing="ij",
    )
    vig = np.clip(1.0 - 0.28 * (xx * xx + yy * yy), 0.55, 1.0)[..., None]
    gx0, gy0 = float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.8, -0.3))
    glare = (0.18 * np.exp(-((xx - gx0) ** 2 + (yy - gy0) ** 2) / 0.18))[..., None]
    out = np.clip(out * vig + glare, 0.0, 1.0)

    # Directional horizontal motion blur
    k_mb = np.zeros((5, 5), dtype=np.float32)
    k_mb[2, :] = 0.20
    out_u8 = np.clip(cv2.filter2D(out, -1, k_mb) * 255.0, 0, 255).astype(np.uint8)

    # Heavy lossy block compression artifact
    ok, enc = cv2.imencode(".jpg", out_u8, [int(cv2.IMWRITE_JPEG_QUALITY), 28])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else out_u8
