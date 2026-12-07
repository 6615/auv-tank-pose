"""
IEEE T-RO & ZUPose-Inspired Markerless Underwater 6D Pose Estimation Pipeline (Hardened Edition):
  - Stage 1: Coarse 2D Torpedo Bounding-Box Proposal (YOLO11n + optional murky contrast fallback)
  - Stage 2: High-Resolution Aspect-Preserving ROI-Zoom (384x192 -> 192x96 stride-2 FPN)
             Differentiable Spatial-Softmax (DSNT) Sub-Pixel Keypoint & Anisotropic (u,v) Spread Network,
             with strict current-image evidence gating (heatmap peak probability, spatial spread bound,
             and ROI gradient energy) rejecting blank, frozen, occluded, or noise frames.
  - Stage 3: Anisotropic-Weighted Multi-View Snell-Refractive 6D PnP with Exact Vectorized
             Möller-Trumbore 3D Ray-Hull Self-Occlusion Testing + Z-Buffered Front-Surface
             3D CAD Occluding-Silhouette Normal-Line Refinement (exposed sting-mount mask).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torchvision.models as tvm

from .refractive_stereo import (
    SubmergedCamera,
    estimate_pose_monocular_refractive,
    estimate_pose_multiview_refractive,
)


# ---------------------------------------------------------------------------
# 1. Parametric Synthetic Underwater Optical Degradation (In-Family & OOD)
# ---------------------------------------------------------------------------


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
    yy, xx = np.meshgrid(np.linspace(-1, 1, H, dtype=np.float32), np.linspace(-1, 1, W, dtype=np.float32), indexing="ij")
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


# ---------------------------------------------------------------------------
# 2. Aspect-Preserving 2:1 ROI-Zoom Crop & Exact Sub-Pixel Coordinate Transform
# ---------------------------------------------------------------------------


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
    meta = {"left": left, "top": top, "span_w": span_w, "span_h": span_h, "out_w": float(out_w), "out_h": float(out_h)}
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


# ---------------------------------------------------------------------------
# 3. Stage 2: High-Resolution ResNet34-FPN Spatial-Softmax (DSNT) + Anisotropic Spread
# ---------------------------------------------------------------------------


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ROIZoomDSNTNet(nn.Module):
    """
    High-Resolution Stride-2 FPN Keypoint & Anisotropic Spread Network (384x192 -> 192x96 heatmap).
    Outputs:
      - uv_norm: (B, K, 2) sub-pixel coordinates in [0, 1]^2
      - std_uv_norm: (B, K, 2) separate horizontal & vertical spatial spread (relative weight proxy)
      - prob: (B, K, 96, 192) spatial probability distribution
      - peak_prob: (B, K) maximum cell probability (sharpness / presence evidence!)
    """

    def __init__(self, num_keypoints: int = 7, pretrained: bool = True, temperature: float = 16.0) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.temperature = temperature

        weights = tvm.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = tvm.resnet34(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.up3 = _UpBlock(512, 256, 192)
        self.up2 = _UpBlock(192, 128, 128)
        self.up1 = _UpBlock(128, 64, 96)
        self.up0 = _UpBlock(96, 64, 64)

        self.head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, num_keypoints, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s2 = self.stem(x)
        s4 = self.layer1(self.pool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        d16 = self.up3(s32, s16)
        d8 = self.up2(d16, s8)
        d4 = self.up1(d8, s4)
        d2 = self.up0(d4, s2)

        logits = self.head(d2)
        B, K, Hh, Wh = logits.shape
        prob = F.softmax((logits * self.temperature).view(B, K, -1), dim=-1).view(B, K, Hh, Wh)
        peak_prob = prob.amax(dim=(-2, -1))  # (B, K)

        gx = (torch.arange(Wh, device=x.device, dtype=x.dtype) + 0.5) / float(Wh)
        gy = (torch.arange(Hh, device=x.device, dtype=x.dtype) + 0.5) / float(Hh)

        px = prob.sum(dim=2)
        py = prob.sum(dim=3)

        exp_x = (px * gx.view(1, 1, Wh)).sum(dim=-1)
        exp_y = (py * gy.view(1, 1, Hh)).sum(dim=-1)
        uv_norm = torch.stack([exp_x, exp_y], dim=-1)

        var_x = (px * ((gx.view(1, 1, Wh) - exp_x.unsqueeze(-1)) ** 2)).sum(dim=-1)
        var_y = (py * ((gy.view(1, 1, Hh) - exp_y.unsqueeze(-1)) ** 2)).sum(dim=-1)
        std_uv_norm = torch.stack([torch.sqrt(var_x + 1e-6), torch.sqrt(var_y + 1e-6)], dim=-1)  # (B, K, 2)

        return uv_norm, std_uv_norm, prob, peak_prob


# ---------------------------------------------------------------------------
# 4. Vectorized Möller-Trumbore Ray-Mesh Visibility & Z-Buffered Front-Surface CAD Refiner
# ---------------------------------------------------------------------------


def ray_triangles_first_hit(
    ray_origins: np.ndarray,
    ray_dirs: np.ndarray,
    tri_v0: np.ndarray,
    tri_e1: np.ndarray,
    tri_e2: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Vectorized Möller-Trumbore ray-triangle first-intersection distance t_min (M,)
    for M rays against F triangles in pure NumPy (~0.08 ms for 7 rays x 900 faces!).
    Returns np.inf for rays with no forward intersection.
    """
    # Shapes: origins/dirs (M, 1, 3), tri_* (1, F, 3)
    O = ray_origins[:, None, :]
    D = ray_dirs[:, None, :]
    h = np.cross(D, tri_e2[None, :, :])
    a = np.sum(tri_e1[None, :, :] * h, axis=-1)  # (M, F)
    valid = np.abs(a) > eps
    f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)

    s = O - tri_v0[None, :, :]
    u = f * np.sum(s * h, axis=-1)
    valid &= (u >= 0.0) & (u <= 1.0)

    q = np.cross(s, tri_e1[None, :, :])
    v = f * np.sum(D * q, axis=-1)
    valid &= (v >= 0.0) & (u + v <= 1.0)

    t = f * np.sum(tri_e2[None, :, :] * q, axis=-1)
    valid &= t > 1e-4
    t_masked = np.where(valid, t, np.inf)
    return np.min(t_masked, axis=1)


class RefractiveCADContourRefiner:
    """
    Refines 6-DoF pose T_{W <- B} by aligning VISIBLE FRONT-SURFACE 3D CAD occluding silhouette
    vertices against image gradient edges across dual underwater flat-port cameras.
    Uses a triangle-ID Z-buffer (`cv2.fillConvexPoly` sorted back-to-front on front-facing triangles)
    so back-facing hidden surfaces can NEVER be matched to 2D silhouette edges!
    """

    def __init__(self, cad_mesh_path: str | Path, target_faces: int = 900) -> None:
        mesh = trimesh.load_mesh(str(cad_mesh_path))
        if len(mesh.faces) > target_faces:
            try:
                import open3d as o3d

                o3m = o3d.geometry.TriangleMesh(
                    o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
                    o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
                )
                o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=target_faces)
                o3m.compute_triangle_normals()
                self.verts_b = np.asarray(o3m.vertices, dtype=np.float64)
                self.faces = np.asarray(o3m.triangles, dtype=np.int32)
                self.face_normals_b = np.asarray(o3m.triangle_normals, dtype=np.float64)
            except Exception:
                step = max(1, len(mesh.faces) // target_faces)
                self.faces = np.asarray(mesh.faces[::step], dtype=np.int32)
                used_v, inv = np.unique(self.faces.ravel(), return_inverse=True)
                self.verts_b = np.asarray(mesh.vertices[used_v], dtype=np.float64)
                self.faces = inv.reshape(-1, 3)
                sub_m = trimesh.Trimesh(vertices=self.verts_b, faces=self.faces, process=False)
                self.face_normals_b = np.asarray(sub_m.face_normals, dtype=np.float64)
        else:
            self.verts_b = np.asarray(mesh.vertices, dtype=np.float64)
            self.faces = np.asarray(mesh.faces, dtype=np.int32)
            self.face_normals_b = np.asarray(mesh.face_normals, dtype=np.float64)

        self.tri_v0_b = self.verts_b[self.faces[:, 0]]
        self.tri_e1_b = self.verts_b[self.faces[:, 1]] - self.tri_v0_b
        self.tri_e2_b = self.verts_b[self.faces[:, 2]] - self.tri_v0_b

    def check_keypoints_3d_visibility(
        self,
        cam: SubmergedCamera,
        T_w_b: np.ndarray,
        kpts_body: np.ndarray,
        occlusion_tol_m: float = 0.008,
    ) -> np.ndarray:
        """
        Test whether each 3D surface keypoint is truly visible from `cam` or occluded by the opaque
        3D-printed hull/tail sections (excluding the translucent acrylic mid-tube |x_body| <= 0.240 m).
        """
        R_wb = T_w_b[:3, :3]
        t_wb = T_w_b[:3, 3]
        kpts_w = kpts_body @ R_wb.T + t_wb
        uv_k, ok_k = cam.project_world_point(kpts_w, return_valid=True)
        vis_3d = ok_k.copy()
        idx_ok = np.where(ok_k)[0]
        if len(idx_ok) == 0:
            return vis_3d

        o_w, d_w = cam.pixel_to_water_ray_world(uv_k[idx_ok])
        # Transform water rays into REMUS body frame!
        o_b = (o_w - t_wb) @ R_wb
        d_b = d_w @ R_wb
        d_b = d_b / np.clip(np.linalg.norm(d_b, axis=1, keepdims=True), 1e-12, None)
        dist_kpt = np.linalg.norm(kpts_body[idx_ok] - o_b, axis=1)

        # Only opaque 3D-printed nose/tail faces (|x_center| > 0.235 m) block light completely!
        tri_cx = (self.verts_b[self.faces[:, 0], 0] + self.verts_b[self.faces[:, 1], 0] + self.verts_b[self.faces[:, 2], 0]) / 3.0
        opaque = np.abs(tri_cx) > 0.235
        t_first = ray_triangles_first_hit(
            o_b,
            d_b,
            self.tri_v0_b[opaque],
            self.tri_e1_b[opaque],
            self.tri_e2_b[opaque],
        )
        unoccluded = t_first >= (dist_kpt - occlusion_tol_m)
        vis_3d[idx_ok] = unoccluded
        return vis_3d

    def _extract_contour_correspondences(
        self,
        cam: SubmergedCamera,
        img_gray: np.ndarray,
        T_w_b: np.ndarray,
        max_samples: int = 56,
        search_radius_px: int = 5,
        min_grad_thresh: float = 16.0,
        ignore_dorsal_sting_mount: bool = False,
        sting_x_range_body_m: Tuple[float, float] = (-0.015, 0.085),
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Z-buffer front-facing triangles -> outer silhouette -> exact visible front-surface 3D vertex attribution.
        """
        H, W = img_gray.shape[:2]
        R_wb, t_wb = T_w_b[:3, :3], T_w_b[:3, 3]
        verts_w = self.verts_b @ R_wb.T + t_wb
        uv_verts, ok_v = cam.project_world_point(verts_w, force_pinhole=False, return_valid=True)
        if not np.all(ok_v):
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        u_min = int(max(10, np.floor(uv_verts[:, 0].min()) - 16))
        u_max = int(min(W - 10, np.ceil(uv_verts[:, 0].max()) + 16))
        v_min = int(max(10, np.floor(uv_verts[:, 1].min()) - 16))
        v_max = int(min(H - 10, np.ceil(uv_verts[:, 1].max()) + 16))
        rw, rh = u_max - u_min, v_max - v_min
        if rw < 24 or rh < 14 or rw > W or rh > H:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        # Front-face culling: keep only triangles whose outward normal faces toward the camera!
        tri_centers_w = verts_w[self.faces].mean(axis=1)
        normals_w = self.face_normals_b @ R_wb.T
        view_vecs_w = tri_centers_w - cam.T_w_c[:3, 3]
        front_mask = np.sum(normals_w * view_vecs_w, axis=1) < 1e-4
        front_ids = np.where(front_mask)[0]
        if len(front_ids) < 10:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        # Back-to-front painter's Z-buffer painting (tri_idx + 1) with fillConvexPoly (no XOR holes!)
        tri_depths = np.linalg.norm(view_vecs_w[front_ids], axis=1)
        paint_order = front_ids[np.argsort(-tri_depths)]

        tri_id_buf = np.zeros((rh, rw), dtype=np.int32)
        uv_local = np.round(uv_verts - np.array([[u_min, v_min]])).astype(np.int32)
        for f_id in paint_order:
            cv2.fillConvexPoly(tri_id_buf, uv_local[self.faces[f_id]], int(f_id) + 1)

        mask = (tri_id_buf > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))
        cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        if len(cnt) < 20:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        step = max(1, len(cnt) // max_samples)
        idxs = np.arange(0, len(cnt), step)[:max_samples]

        roi_gray = cv2.GaussianBlur(img_gray[v_min:v_max, u_min:u_max], (3, 3), 0.7)
        gx = cv2.Scharr(roi_gray, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(roi_gray, cv2.CV_32F, 0, 1) / 16.0

        # Vectorized inward-ray Möller-Trumbore first-hit on visible silhouette points!
        cand_ploc, cand_ncand, cand_uv_in1, cand_uv_in2 = [], [], [], []
        for k_i in idxs:
            p_loc = cnt[k_i]
            p_prev = cnt[(k_i - 3) % len(cnt)]
            p_next = cnt[(k_i + 3) % len(cnt)]
            tang = p_next - p_prev
            tn = np.linalg.norm(tang)
            if tn < 1e-4:
                continue
            tang /= tn
            n_cand = np.array([tang[1], -tang[0]], dtype=np.float64)
            probe_out = np.round(p_loc + 2.0 * n_cand).astype(int)
            if 0 <= probe_out[0] < rw and 0 <= probe_out[1] < rh and mask[probe_out[1], probe_out[0]] > 0:
                n_cand = -n_cand
            cand_ploc.append(p_loc)
            cand_ncand.append(n_cand)
            cand_uv_in1.append(p_loc - 1.25 * n_cand + np.array([u_min, v_min], dtype=np.float64))
            cand_uv_in2.append(p_loc - 2.50 * n_cand + np.array([u_min, v_min], dtype=np.float64))

        if not cand_ploc:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))

        uv1 = np.asarray(cand_uv_in1, dtype=np.float64)
        uv2 = np.asarray(cand_uv_in2, dtype=np.float64)
        ow1, dw1 = cam.pixel_to_water_ray_world(uv1)
        ob1 = (ow1 - t_wb) @ R_wb
        db1 = dw1 @ R_wb
        db1 /= np.clip(np.linalg.norm(db1, axis=1, keepdims=True), 1e-12, None)
        t1 = ray_triangles_first_hit(ob1, db1, self.tri_v0_b, self.tri_e1_b, self.tri_e2_b)

        miss = (~np.isfinite(t1)) | (t1 <= 0.05)
        if np.any(miss):
            ow2, dw2 = cam.pixel_to_water_ray_world(uv2[miss])
            ob2 = (ow2 - t_wb) @ R_wb
            db2 = dw2 @ R_wb
            db2 /= np.clip(np.linalg.norm(db2, axis=1, keepdims=True), 1e-12, None)
            t2 = ray_triangles_first_hit(ob2, db2, self.tri_v0_b, self.tri_e1_b, self.tri_e2_b)
            ob1[miss] = ob2
            db1[miss] = db2
            t1[miss] = t2

        matched_vb, matched_n2d, matched_euv = [], [], []
        for idx_c, (p_loc, n_cand) in enumerate(zip(cand_ploc, cand_ncand)):
            t_hit = float(t1[idx_c])
            if not np.isfinite(t_hit) or t_hit <= 0.05:
                continue
            vb = ob1[idx_c] + t_hit * db1[idx_c]
            p_full = p_loc + np.array([u_min, v_min], dtype=np.float64)

            # Optional dorsal towing strut exclusion on upper fore-mid hull
            if ignore_dorsal_sting_mount and (sting_x_range_body_m[0] <= vb[0] <= sting_x_range_body_m[1]) and vb[2] > 0.03:
                continue

            best_score = -1.0
            best_s = 0.0
            for s in range(-search_radius_px, search_radius_px + 1):
                sx = int(round(p_loc[0] + s * n_cand[0]))
                sy = int(round(p_loc[1] + s * n_cand[1]))
                if 2 <= sx < rw - 2 and 2 <= sy < rh - 2:
                    g_proj = abs(float(gx[sy, sx]) * n_cand[0] + float(gy[sy, sx]) * n_cand[1])
                    score = g_proj * (1.0 - 0.04 * abs(s))
                    if g_proj >= min_grad_thresh and score > best_score:
                        best_score = score
                        best_s = float(s)

            if best_score > 0.0:
                matched_vb.append(vb)
                matched_n2d.append(n_cand)
                matched_euv.append(p_full + best_s * n_cand)

        if not matched_vb:
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2))
        return np.array(matched_vb), np.array(matched_n2d), np.array(matched_euv)

    def refine_pose(
        self,
        cameras: List[SubmergedCamera],
        images_bgr: List[np.ndarray],
        T_init: np.ndarray,
        kpts_body: np.ndarray,
        uv_kpts_list: List[np.ndarray],
        vis_list: List[np.ndarray],
        sigma_uv_px_list: List[np.ndarray],
        contour_weight: float = 0.16,
        n_outer_iters: int = 2,
        ignore_dorsal_sting_mount: bool = False,
        sting_x_range_body_m: Tuple[float, float] = (-0.015, 0.085),
    ) -> np.ndarray:
        """Jointly optimize Anisotropic Sub-Pixel Keypoints + Visible Front-Surface CAD Silhouette Normals."""
        grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im for im in images_bgr]
        T_curr = T_init.copy()

        for _ in range(n_outer_iters):
            corr_per_cam = [
                self._extract_contour_correspondences(
                    cam,
                    gr,
                    T_curr,
                    ignore_dorsal_sting_mount=ignore_dorsal_sting_mount,
                    sting_x_range_body_m=sting_x_range_body_m,
                )
                for cam, gr in zip(cameras, grays)
            ]
            if sum(len(c[0]) for c in corr_per_cam) < 8:
                break

            rvec0 = Rotation.from_matrix(T_curr[:3, :3]).as_rotvec()
            x0 = np.concatenate([rvec0, T_curr[:3, 3]])

            def residuals(x: np.ndarray) -> np.ndarray:
                Rm = Rotation.from_rotvec(x[:3]).as_matrix()
                tm = x[3:6]
                res_parts = []

                kw = kpts_body @ Rm.T + tm
                for cam, uv_obs, vis, sig_uv in zip(cameras, uv_kpts_list, vis_list, sigma_uv_px_list):
                    idx = np.where(vis)[0]
                    if len(idx) > 0:
                        uv_p = cam.project_world_point(kw[idx], force_pinhole=False)
                        w_inv_uv = 10.0 / np.clip(sig_uv[idx], 3.0, 50.0)
                        diff = np.nan_to_num(uv_p - uv_obs[idx], nan=500.0, posinf=500.0, neginf=-500.0) * w_inv_uv
                        res_parts.append(diff.ravel())

                for cam, (vb, n2d, euv) in zip(cameras, corr_per_cam):
                    if len(vb) > 0:
                        vw = vb @ Rm.T + tm
                        uv_v = cam.project_world_point(vw, force_pinhole=False)
                        diff_v = np.nan_to_num(uv_v - euv, nan=500.0, posinf=500.0, neginf=-500.0)
                        n_err = np.sum(diff_v * n2d, axis=1) * contour_weight
                        res_parts.append(n_err)

                return np.concatenate(res_parts)

            cost_before = float(np.sum(residuals(x0) ** 2))
            sol = least_squares(
                residuals,
                x0,
                bounds=(
                    x0 - np.array([0.30, 0.30, 0.30, 0.10, 0.10, 0.10]),
                    x0 + np.array([0.30, 0.30, 0.30, 0.10, 0.10, 0.10]),
                ),
                method="trf",
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=30,
            )
            cost_after = float(np.sum(residuals(sol.x) ** 2))
            if sol.success and np.all(np.isfinite(sol.x)) and cost_after <= cost_before:
                R_new = Rotation.from_rotvec(sol.x[:3]).as_matrix()
                if np.all(np.isfinite(R_new)) and abs(np.linalg.det(R_new) - 1.0) < 1e-3:
                    T_curr = np.eye(4, dtype=np.float64)
                    T_curr[:3, :3] = R_new
                    T_curr[:3, 3] = sol.x[3:6]

        return T_curr


# ---------------------------------------------------------------------------
# 5. End-to-End Hardened T-RO Markerless Estimator
# ---------------------------------------------------------------------------


class TROMarkerlessEstimator:
    """
    Hardened Markerless 6D Pose Estimator with strict current-image evidence gating:
      - Rejects blank/constant images, random noise images, and missing-target prior crops!
      - Uses anisotropic (u, v) ROI spread weights and 3D ray-mesh self-occlusion testing.
    """

    def __init__(
        self,
        yolo_weights: str | Path,
        roi_dsnt_weights: str | Path,
        cad_mesh_path: str | Path,
        kpts_body_m: np.ndarray,
        device: str = "cuda:0",
        min_peak_prob: float = 0.011,
        max_std_norm_xy: Tuple[float, float] = (0.135, 0.165),
        max_reproj_rmse_px: float = 16.0,
    ) -> None:
        from ultralytics import YOLO

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.yolo = YOLO(str(yolo_weights))
        self.kpts_body = np.asarray(kpts_body_m, dtype=np.float64)
        self.min_peak_prob = min_peak_prob
        self.max_std_norm_xy = max_std_norm_xy
        self.max_reproj_rmse_px = max_reproj_rmse_px

        self.roi_net = ROIZoomDSNTNet(num_keypoints=len(self.kpts_body), pretrained=False).to(self.device)
        ckpt = torch.load(str(roi_dsnt_weights), map_location=self.device, weights_only=True)
        self.roi_net.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        self.roi_net.eval()

        self.cad_refiner = RefractiveCADContourRefiner(cad_mesh_path, target_faces=2500)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @staticmethod
    def _enhance_murky_for_coarse_box(img_bgr: np.ndarray) -> np.ndarray:
        f = img_bgr.astype(np.float32)
        means = f.mean(axis=(0, 1), keepdims=True) + 1e-4
        balanced = np.clip(f * (means.mean() / means), 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    @torch.no_grad()
    def detect_keypoints_and_uncertainty(
        self,
        img_bgr: np.ndarray,
        fallback_T_w_b: Optional[np.ndarray] = None,
        cam: Optional[SubmergedCamera] = None,
        allow_prior_box: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], str, np.ndarray]:
        """
        Return (uv_full (K,2), vis (K,), sigma_uv_px (K,2), bbox_xyxy (4,) or None, box_source, peak_prob (K,)).
        """
        K = len(self.kpts_body)
        empty_ret = (
            np.zeros((K, 2)),
            np.zeros(K, dtype=bool),
            np.full((K, 2), 100.0),
            None,
            "none",
            np.zeros(K),
        )
        if img_bgr is None or img_bgr.size == 0:
            return empty_ret

        H, W = img_bgr.shape[:2]
        bbox = None
        box_source = "none"

        res = self.yolo.predict(img_bgr, imgsz=960, conf=0.25, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            best_i = int(np.argmax(res.boxes.conf.detach().cpu().numpy()))
            bbox = res.boxes.xyxy[best_i].detach().cpu().numpy().astype(np.float64)
            box_source = "yolo_raw"
        else:
            enh = self._enhance_murky_for_coarse_box(img_bgr)
            res2 = self.yolo.predict(enh, imgsz=960, conf=0.22, verbose=False)[0]
            if res2.boxes is not None and len(res2.boxes) > 0:
                best_i = int(np.argmax(res2.boxes.conf.detach().cpu().numpy()))
                bbox = res2.boxes.xyxy[best_i].detach().cpu().numpy().astype(np.float64)
                box_source = "yolo_enhanced"
            elif allow_prior_box and fallback_T_w_b is not None and cam is not None and np.all(np.isfinite(fallback_T_w_b)):
                pts_w = self.kpts_body @ fallback_T_w_b[:3, :3].T + fallback_T_w_b[:3, 3]
                uv_p, ok_p = cam.project_world_point(pts_w, force_pinhole=False, return_valid=True)
                if np.sum(ok_p) >= 4:
                    uv_v = uv_p[ok_p]
                    in_frame = (uv_v[:, 0].max() > 15) and (uv_v[:, 0].min() < W - 15) and (uv_v[:, 1].max() > 15) and (uv_v[:, 1].min() < H - 15)
                    if in_frame:
                        bbox = np.array([uv_v[:, 0].min() - 18, uv_v[:, 1].min() - 18, uv_v[:, 0].max() + 18, uv_v[:, 1].max() + 18])
                        box_source = "prior_proj"

        if bbox is None:
            return empty_ret

        crop_bgr, meta = extract_torpedo_roi(img_bgr, bbox, out_w=384, out_h=192, pad_scale=1.38)

        # Evidence Gate 1: Reject blank / constant / frozen-black crops via 95th-percentile
        # edge energy & intensity std (handles smooth-water backgrounds around distant targets!).
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Scharr(crop_gray, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(crop_gray, cv2.CV_32F, 0, 1) / 16.0
        grad_p95 = float(np.percentile(np.hypot(gx, gy), 95))
        gray_std = float(np.std(crop_gray))
        if grad_p95 < 2.0 or gray_std < 2.0:
            return (np.zeros((K, 2)), np.zeros(K, dtype=bool), np.full((K, 2), 100.0), bbox, f"rejected_blank_{box_source}", np.zeros(K))

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = (torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device) - self.mean) / self.std

        uv_norm, std_uv_norm, _, peak_prob = self.roi_net(inp)
        uv_n = uv_norm[0].detach().cpu().numpy()
        std_n = std_uv_norm[0].detach().cpu().numpy()   # (K, 2)
        peaks = peak_prob[0].detach().cpu().numpy()     # (K,)

        uv_full = roi_norm_to_full_uv(uv_n, meta)
        sigma_uv_px = np.column_stack([
            np.clip(std_n[:, 0] * meta["span_w"], 1.5, 100.0),
            np.clip(std_n[:, 1] * meta["span_h"], 1.5, 100.0),
        ])

        # Evidence Gate 2: Current-image heatmap peak sharpness & normalized spatial spread bound!
        in_img = (uv_full[:, 0] >= 2.0) & (uv_full[:, 0] < W - 2.0) & (uv_full[:, 1] >= 2.0) & (uv_full[:, 1] < H - 2.0)
        in_roi = (uv_n[:, 0] >= 0.02) & (uv_n[:, 0] <= 0.98) & (uv_n[:, 1] >= 0.02) & (uv_n[:, 1] <= 0.98)
        sharp_enough = (peaks >= self.min_peak_prob) & (std_n[:, 0] <= self.max_std_norm_xy[0]) & (std_n[:, 1] <= self.max_std_norm_xy[1])
        vis = in_img & in_roi & sharp_enough

        # Evidence Gate 3: Require both fore (idx 0 or 2) and aft (idx 1,3,4,5,6) evidence & >= 4 sharp points!
        has_fore = bool(np.any(vis[[0, 2]])) if K >= 3 else True
        has_aft = bool(np.any(vis[[1, 3, 4, 5, 6]])) if K >= 7 else True
        # Stricter threshold when ROI box came purely from prior projection without YOLO confirmation!
        min_req_pts = 5 if box_source == "prior_proj" else 4
        min_mean_peak = (self.min_peak_prob * 1.6) if box_source == "prior_proj" else self.min_peak_prob

        if int(np.sum(vis)) < min_req_pts or not (has_fore and has_aft) or float(np.mean(peaks[vis])) < min_mean_peak:
            vis[:] = False
            return uv_full, vis, sigma_uv_px, bbox, f"rejected_evidence_{box_source}", peaks

        return uv_full, vis, sigma_uv_px, bbox, box_source, peaks

    def estimate_pose(
        self,
        cameras: List[SubmergedCamera],
        images_bgr: List[np.ndarray],
        T_init_guess: Optional[np.ndarray] = None,
        use_cad_contour_refinement: bool = True,
        allow_prior_box: bool = True,
        allow_monocular_fallback: bool = True,
        ignore_dorsal_sting_mount: bool = False,
        sting_x_range_body_m: Tuple[float, float] = (-0.015, 0.085),
    ) -> Dict[str, object]:
        uvs, viss, sigmas_uv, weights_uv, bboxes, box_sources, peaks_list = [], [], [], [], [], [], []
        for cam, img in zip(cameras, images_bgr):
            uv, vis, sig_uv, bb, bsrc, pks = self.detect_keypoints_and_uncertainty(
                img, fallback_T_w_b=T_init_guess, cam=cam, allow_prior_box=allow_prior_box
            )
            uvs.append(uv)
            viss.append(vis)
            sigmas_uv.append(sig_uv)
            bboxes.append(bb)
            box_sources.append(bsrc)
            peaks_list.append(pks)
            w_uv = np.clip((10.0 / np.clip(sig_uv, 2.0, 60.0)) ** 2, 0.02, 4.0)
            weights_uv.append(w_uv)

        active_cam_indices = [i for i, v in enumerate(viss) if int(np.sum(v)) >= 4]
        active_views = len(active_cam_indices)
        telemetry = {
            "num_active_views": active_views,
            "active_cam_idx": active_cam_indices[0] if active_views == 1 else (0 if active_views >= 2 else -1),
            "box_sources": box_sources,
            "bboxes": bboxes,
            "uvs": uvs,
            "viss": viss,
            "sigmas_uv_px": sigmas_uv,
            "mean_peak_prob": float(np.mean([np.mean(p[v]) for p, v in zip(peaks_list, viss) if np.any(v)])) if active_views > 0 else 0.0,
        }

        if active_views == 0 or (active_views == 1 and not allow_monocular_fallback):
            return {**telemetry, "success": False, "failure_reason": "insufficient_active_views"}

        if active_views >= 2:
            try:
                res1 = estimate_pose_multiview_refractive(
                    cameras,
                    self.kpts_body,
                    uvs,
                    viss,
                    weights_uv,
                    T_init_guess=T_init_guess,
                    robust_loss="soft_l1",
                    force_pinhole=False,
                    max_reproj_rmse_px=self.max_reproj_rmse_px * 1.5,
                )
            except Exception as exc:
                return {**telemetry, "success": False, "failure_reason": f"pass1_multiview_error: {exc}"}

            if not res1.get("success", False) or not np.all(np.isfinite(res1["T_w_b"])):
                return {**telemetry, "success": False, "failure_reason": "pass1_unobservable_or_high_rmse", "reproj_rmse_px": res1.get("reproj_rmse_px", float("inf"))}

            T_est = res1["T_w_b"]

            # Pass 2: Exact 3D Möller-Trumbore Ray-Hull Self-Occlusion Check (only drops truly occluded keypoints!)
            viss_occ = []
            sigmas_occ = []
            for c_idx, cam in enumerate(cameras):
                true_vis_3d = self.cad_refiner.check_keypoints_3d_visibility(cam, T_est, self.kpts_body)
                v_new = viss[c_idx] & true_vis_3d
                # Keep original view if ray check drops below 4 points due to slight initial angle error
                if int(np.sum(v_new)) >= 4:
                    viss_occ.append(v_new)
                    s_new = sigmas_uv[c_idx].copy()
                    s_new[~true_vis_3d] = 100.0
                    sigmas_occ.append(s_new)
                else:
                    viss_occ.append(viss[c_idx])
                    sigmas_occ.append(sigmas_uv[c_idx])

            weights_occ = [np.clip((10.0 / np.clip(s, 2.0, 60.0)) ** 2, 0.02, 4.0) for s in sigmas_occ]
            try:
                res2 = estimate_pose_multiview_refractive(
                    cameras,
                    self.kpts_body,
                    uvs,
                    viss_occ,
                    weights_occ,
                    T_init_guess=T_est,
                    robust_loss="soft_l1",
                    force_pinhole=False,
                    max_reproj_rmse_px=self.max_reproj_rmse_px,
                )
            except Exception as exc:
                return {**telemetry, "success": False, "failure_reason": f"pass2_multiview_error: {exc}"}

            if not res2.get("success", False) or not np.all(np.isfinite(res2["T_w_b"])):
                return {**telemetry, "success": False, "failure_reason": "pass2_high_reproj_rmse", "reproj_rmse_px": res2.get("reproj_rmse_px", float("inf"))}

            T_est = res2["T_w_b"]
            reproj_rmse = float(res2["reproj_rmse_px"])
            jac_cond = float(res2.get("jacobian_cond", float("inf")))
            viss = viss_occ
            sigmas_uv = sigmas_occ

            if use_cad_contour_refinement:
                T_cad = self.cad_refiner.refine_pose(
                    cameras,
                    images_bgr,
                    T_est,
                    self.kpts_body,
                    uvs,
                    viss,
                    sigmas_uv,
                    ignore_dorsal_sting_mount=ignore_dorsal_sting_mount,
                    sting_x_range_body_m=sting_x_range_body_m,
                )
                # Verify CAD-refined pose maintains valid keypoint reprojection bound
                kw_cad = self.kpts_body @ T_cad[:3, :3].T + T_cad[:3, 3]
                sq_cad = []
                ok_all = True
                for cam, uvo, vo in zip(cameras, uvs, viss):
                    if np.any(vo):
                        uvp, okp = cam.project_world_point(kw_cad[vo], return_valid=True)
                        if not np.all(okp):
                            ok_all = False
                            break
                        sq_cad.append(((uvp - uvo[vo]) ** 2).ravel())
                rmse_cad = float(np.sqrt(np.mean(np.concatenate(sq_cad)))) if (sq_cad and ok_all) else float("inf")
                if ok_all and rmse_cad <= max(self.max_reproj_rmse_px, reproj_rmse * 1.25):
                    T_est = T_cad
                    reproj_rmse = rmse_cad
        else:
            valid_c = active_cam_indices[0]
            try:
                res_m = estimate_pose_monocular_refractive(
                    cameras[valid_c],
                    self.kpts_body,
                    uvs[valid_c],
                    viss[valid_c],
                    weights_uv[valid_c],
                    force_pinhole=False,
                    max_reproj_rmse_px=self.max_reproj_rmse_px,
                )
            except Exception as exc:
                return {**telemetry, "success": False, "failure_reason": f"mono_pnp_error: {exc}"}
            if not res_m.get("success", False) or not np.all(np.isfinite(res_m["T_w_b"])):
                return {**telemetry, "success": False, "failure_reason": "mono_high_rmse_or_degenerate"}
            T_est = res_m["T_w_b"]
            reproj_rmse = float(res_m["reproj_rmse_px"])
            jac_cond = float("inf")

        telemetry.update({
            "success": True,
            "failure_reason": "",
            "T_w_b": T_est,
            "viss": viss,
            "sigmas_uv_px": sigmas_uv,
            "reproj_rmse_px": reproj_rmse,
            "jacobian_cond": jac_cond,
        })
        return telemetry
