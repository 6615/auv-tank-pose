"""
End-to-End Hardened Markerless Underwater 6D Pose Estimation Pipeline.

Re-exports split utilities (`degrade_underwater_image`, `degrade_ood_camera_stream`,
`extract_torpedo_roi`, `full_uv_to_roi_norm`, `roi_norm_to_full_uv`,
`ray_triangles_first_hit`, `RefractiveCADContourRefiner`, `ROIZoomDSNTNet`) for full
backwards compatibility.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .cad_refiner import RefractiveCADContourRefiner, ray_triangles_first_hit
from .refractive_stereo import (
    SubmergedCamera,
    estimate_pose_monocular_refractive,
    estimate_pose_multiview_refractive,
)
from .roi import extract_torpedo_roi, full_uv_to_roi_norm, roi_norm_to_full_uv
from .roi_dsnt_net import ROIZoomDSNTNet, _UpBlock
from .underwater_degradation import degrade_ood_camera_stream, degrade_underwater_image

__all__ = [
    "degrade_underwater_image",
    "degrade_ood_camera_stream",
    "extract_torpedo_roi",
    "full_uv_to_roi_norm",
    "roi_norm_to_full_uv",
    "_UpBlock",
    "ROIZoomDSNTNet",
    "ray_triangles_first_hit",
    "RefractiveCADContourRefiner",
    "TROMarkerlessEstimator",
]


class TROMarkerlessEstimator:
    """
    Hardened Markerless 6D Pose Estimator with strict current-image evidence gating:
      - Rejects blank/constant images, random noise images, and missing-target prior crops.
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
        cad_decimation: str = "auto",
        acrylic_half_length_m: float = 0.235,
    ) -> None:
        from ultralytics import YOLO

        if device == "cpu" or not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.yolo = YOLO(str(yolo_weights))
        self.kpts_body = np.asarray(kpts_body_m, dtype=np.float64)
        self.min_peak_prob = min_peak_prob
        self.max_std_norm_xy = max_std_norm_xy
        self.max_reproj_rmse_px = max_reproj_rmse_px

        self.roi_net = ROIZoomDSNTNet(num_keypoints=len(self.kpts_body), pretrained=False).to(self.device)
        ckpt = torch.load(str(roi_dsnt_weights), map_location=self.device, weights_only=True)
        self.roi_net.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        self.roi_net.eval()

        self.cad_refiner = RefractiveCADContourRefiner(
            cad_mesh_path,
            target_faces=2500,
            decimation=cad_decimation,
            acrylic_half_length_m=acrylic_half_length_m,
        )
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

        yolo_dev = "cpu" if self.device.type == "cpu" else str(self.device)
        res = self.yolo.predict(img_bgr, imgsz=960, conf=0.25, device=yolo_dev, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            best_i = int(np.argmax(res.boxes.conf.detach().cpu().numpy()))
            bbox = res.boxes.xyxy[best_i].detach().cpu().numpy().astype(np.float64)
            box_source = "yolo_raw"
        else:
            enh = self._enhance_murky_for_coarse_box(img_bgr)
            res2 = self.yolo.predict(enh, imgsz=960, conf=0.22, device=yolo_dev, verbose=False)[0]
            if res2.boxes is not None and len(res2.boxes) > 0:
                best_i = int(np.argmax(res2.boxes.conf.detach().cpu().numpy()))
                bbox = res2.boxes.xyxy[best_i].detach().cpu().numpy().astype(np.float64)
                box_source = "yolo_enhanced"
            elif allow_prior_box and fallback_T_w_b is not None and cam is not None and np.all(np.isfinite(fallback_T_w_b)):
                pts_w = self.kpts_body @ fallback_T_w_b[:3, :3].T + fallback_T_w_b[:3, 3]
                uv_p, ok_p = cam.project_world_point(pts_w, force_pinhole=False, return_valid=True)
                if np.sum(ok_p) >= 4:
                    uv_v = uv_p[ok_p]
                    in_frame = (
                        (uv_v[:, 0].max() > 15)
                        and (uv_v[:, 0].min() < W - 15)
                        and (uv_v[:, 1].max() > 15)
                        and (uv_v[:, 1].min() < H - 15)
                    )
                    if in_frame:
                        bbox = np.array(
                            [uv_v[:, 0].min() - 18, uv_v[:, 1].min() - 18, uv_v[:, 0].max() + 18, uv_v[:, 1].max() + 18]
                        )
                        box_source = "prior_proj"

        if bbox is None:
            return empty_ret

        crop_bgr, meta = extract_torpedo_roi(img_bgr, bbox, out_w=384, out_h=192, pad_scale=1.38)

        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Scharr(crop_gray, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(crop_gray, cv2.CV_32F, 0, 1) / 16.0
        grad_p95 = float(np.percentile(np.hypot(gx, gy), 95))
        gray_std = float(np.std(crop_gray))
        if grad_p95 < 2.0 or gray_std < 2.0:
            return (
                np.zeros((K, 2)),
                np.zeros(K, dtype=bool),
                np.full((K, 2), 100.0),
                bbox,
                f"rejected_blank_{box_source}",
                np.zeros(K),
            )

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = (torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device) - self.mean) / self.std

        uv_norm, std_uv_norm, _, peak_prob = self.roi_net(inp)
        uv_n = uv_norm[0].detach().cpu().numpy()
        std_n = std_uv_norm[0].detach().cpu().numpy()
        peaks = peak_prob[0].detach().cpu().numpy()

        uv_full = roi_norm_to_full_uv(uv_n, meta)
        sigma_uv_px = np.column_stack(
            [
                np.clip(std_n[:, 0] * meta["span_w"], 1.5, 100.0),
                np.clip(std_n[:, 1] * meta["span_h"], 1.5, 100.0),
            ]
        )

        in_img = (uv_full[:, 0] >= 2.0) & (uv_full[:, 0] < W - 2.0) & (uv_full[:, 1] >= 2.0) & (uv_full[:, 1] < H - 2.0)
        in_roi = (uv_n[:, 0] >= 0.02) & (uv_n[:, 0] <= 0.98) & (uv_n[:, 1] >= 0.02) & (uv_n[:, 1] <= 0.98)
        sharp_enough = (
            (peaks >= self.min_peak_prob)
            & (std_n[:, 0] <= self.max_std_norm_xy[0])
            & (std_n[:, 1] <= self.max_std_norm_xy[1])
        )
        vis = in_img & in_roi & sharp_enough

        has_fore = bool(np.any(vis[[0, 2]])) if K >= 3 else True
        has_aft = bool(np.any(vis[[1, 3, 4, 5, 6]])) if K >= 7 else True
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
                return {
                    **telemetry,
                    "success": False,
                    "failure_reason": "pass1_unobservable_or_high_rmse",
                    "reproj_rmse_px": res1.get("reproj_rmse_px", float("inf")),
                }

            T_est = res1["T_w_b"]

            viss_occ = []
            sigmas_occ = []
            for c_idx, cam in enumerate(cameras):
                true_vis_3d = self.cad_refiner.check_keypoints_3d_visibility(cam, T_est, self.kpts_body)
                v_new = viss[c_idx] & true_vis_3d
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
                return {
                    **telemetry,
                    "success": False,
                    "failure_reason": "pass2_high_reproj_rmse",
                    "reproj_rmse_px": res2.get("reproj_rmse_px", float("inf")),
                }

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

        telemetry.update(
            {
                "success": True,
                "failure_reason": "",
                "T_w_b": T_est,
                "viss": viss,
                "sigmas_uv_px": sigmas_uv,
                "reproj_rmse_px": reproj_rmse,
                "jacobian_cond": jac_cond,
            }
        )
        return telemetry
