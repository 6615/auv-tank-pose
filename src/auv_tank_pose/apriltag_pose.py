"""
Waterproof Multi-AprilTag Fiducial Collar & Dual-Camera Refractive 6D Pose Solver
for the REMUS Torpedo AUV.

Supports:
  - Explicit `tag_source` ("opencv" vs "apriltag_official") handling the 180-deg bit rotation
    between OpenCV `DICT_APRILTAG_36h11` markers and official AprilRobotics PNGs (WP4.1).
  - Lazy `pupil_apriltags.Detector` creation so corner-level solving works without pupil-apriltags.
  - Multi-candidate IPPE planar ambiguity resolution (`init_strategy="refine_all"`, WP4.2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .refractive_stereo import (
    SubmergedCamera,
    estimate_pose_monocular_refractive,
    estimate_pose_multiview_refractive,
)

_TAG_CORNER_PERMS: Dict[str, List[int]] = {
    "opencv": [0, 1, 2, 3],
    "apriltag_official": [2, 3, 0, 1],
}


@dataclass
class PlanarTagSpec:
    """3D placement of a square AprilTag on the REMUS AUV body frame."""

    tag_id: int
    center_body_m: np.ndarray      # (3,) tag center in REMUS body frame (+X fwd, +Y port, +Z up)
    x_right_body: np.ndarray       # (3,) unit vector along tag's local +X (bottom-left -> bottom-right)
    y_up_body: np.ndarray          # (3,) unit vector along tag's local +Y (bottom-left -> top-left)
    tag_size_m: float = 0.052      # active black-border square width

    def corners_body_3d(self) -> np.ndarray:
        """
        Return (4, 3) corners in [TR, TL, BL, BR] order:
          0: top-right    (+h*xr + h*yu)
          1: top-left     (-h*xr + h*yu)
          2: bottom-left  (-h*xr - h*yu)
          3: bottom-right (+h*xr - h*yu)
        NOTE: This matches `pupil_apriltags` detection order directly ONLY for OpenCV
        `DICT_APRILTAG_36h11` textures (`tag_source="opencv"`). Official AprilRobotics PNGs
        are rotated 180 deg relative to OpenCV textures and require `tag_source="apriltag_official"`.
        """
        h = 0.5 * self.tag_size_m
        xr = self.x_right_body / np.linalg.norm(self.x_right_body)
        yu = self.y_up_body / np.linalg.norm(self.y_up_body)
        c = self.center_body_m
        return np.array(
            [
                c + h * xr + h * yu,
                c - h * xr + h * yu,
                c - h * xr - h * yu,
                c + h * xr - h * yu,
            ],
            dtype=np.float64,
        )

    def body_from_tag_transform(self) -> np.ndarray:
        """Return 4x4 T_{B <- tag} where tag frame has +X=xr, +Y=yu, +Z=xr x yu (outward normal)."""
        xr = self.x_right_body / np.linalg.norm(self.x_right_body)
        yu = self.y_up_body / np.linalg.norm(self.y_up_body)
        zn = np.cross(xr, yu)
        zn = zn / np.linalg.norm(zn)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = xr
        T[:3, 1] = yu
        T[:3, 2] = zn
        T[:3, 3] = self.center_body_m
        return T


def default_remus_apriltag_collar(tag_size_m: float = 0.076) -> List[PlanarTagSpec]:
    """
    4 waterproof AprilTags mounted vertically on flat mounting pads on the fore & aft sides of REMUS:
      - Tag 0: Fore Port side (+Y outward normal), X = +0.245 m, Y = +0.066 m
      - Tag 1: Fore Starboard side (-Y outward normal), X = +0.245 m, Y = -0.066 m
      - Tag 2: Aft Port side (+Y outward normal), X = -0.235 m, Y = +0.066 m
      - Tag 3: Aft Starboard side (-Y outward normal), X = -0.235 m, Y = -0.066 m
    Note: For physical deployment, measure exact installed centers/standoffs on hardware and update
    the tag layout (see docs/APRILTAG_PRINTING.md).
    """
    return [
        PlanarTagSpec(
            tag_id=0,
            center_body_m=np.array([0.245, 0.066, 0.000]),
            x_right_body=np.array([-1.0, 0.0, 0.0]),
            y_up_body=np.array([0.0, 0.0, 1.0]),
            tag_size_m=tag_size_m,
        ),
        PlanarTagSpec(
            tag_id=1,
            center_body_m=np.array([0.245, -0.066, 0.000]),
            x_right_body=np.array([1.0, 0.0, 0.0]),
            y_up_body=np.array([0.0, 0.0, 1.0]),
            tag_size_m=tag_size_m,
        ),
        PlanarTagSpec(
            tag_id=2,
            center_body_m=np.array([-0.235, 0.066, 0.000]),
            x_right_body=np.array([-1.0, 0.0, 0.0]),
            y_up_body=np.array([0.0, 0.0, 1.0]),
            tag_size_m=tag_size_m,
        ),
        PlanarTagSpec(
            tag_id=3,
            center_body_m=np.array([-0.235, -0.066, 0.000]),
            x_right_body=np.array([1.0, 0.0, 0.0]),
            y_up_body=np.array([0.0, 0.0, 1.0]),
            tag_size_m=tag_size_m,
        ),
    ]


def generate_tag36h11_texture(tag_id: int, total_px: int = 256) -> np.ndarray:
    """
    Render a crisp OpenCV DICT_APRILTAG_36h11 RGB texture with a 1-cell white quiet border
    surrounding the 8x8 black-bordered tag grid (total 10x10 cells; active black square = 8/10).
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    inner_px = int(round(total_px * 0.8))
    tag_gray = cv2.aruco.generateImageMarker(aruco_dict, tag_id, inner_px, borderBits=1)
    pad = (total_px - inner_px) // 2
    canvas = np.full((total_px, total_px), 255, dtype=np.uint8)
    canvas[pad : pad + inner_px, pad : pad + inner_px] = tag_gray
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


def _tag_ippe_candidates(
    tags: List[PlanarTagSpec],
    cameras: List[SubmergedCamera],
    uvs: List[np.ndarray],
    viss: List[np.ndarray],
    force_pinhole: bool = False,
) -> List[np.ndarray]:
    """
    Generate dual planar pose candidates (T_{W <- B}) via SOLVEPNP_IPPE for every fully visible
    tag in every camera, using virtual-pinhole water-ray coordinates for refraction awareness.
    """
    cands: List[np.ndarray] = []
    K_eye = np.eye(3, dtype=np.float64)
    for cam, uv_c, vis_c in zip(cameras, uvs, viss):
        for t_idx, tag in enumerate(tags):
            slot = t_idx * 4
            if not np.all(vis_c[slot : slot + 4]):
                continue
            uv4 = np.asarray(uv_c[slot : slot + 4], dtype=np.float64)
            _, d_cam = cam.pixel_to_water_ray_cam(uv4, force_pinhole=force_pinhole)
            if not np.all(np.isfinite(d_cam)) or np.any(d_cam[:, 2] <= 1e-4):
                continue
            uv_eq = np.ascontiguousarray(d_cam[:, :2] / d_cam[:, 2:3], dtype=np.float64)

            h = 0.5 * tag.tag_size_m
            obj_tag = np.array(
                [[h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]],
                dtype=np.float64,
            )
            try:
                n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    obj_tag, uv_eq, K_eye, None, flags=cv2.SOLVEPNP_IPPE
                )
            except cv2.error:
                continue
            T_tag_b = np.linalg.inv(tag.body_from_tag_transform())
            for k in range(int(n_sol)):
                tvec = np.asarray(tvecs[k], dtype=np.float64).reshape(3)
                if not np.all(np.isfinite(tvec)) or tvec[2] <= 0.05:
                    continue
                R_ct, _ = cv2.Rodrigues(np.asarray(rvecs[k], dtype=np.float64).reshape(3))
                T_c_tag = np.eye(4, dtype=np.float64)
                T_c_tag[:3, :3] = R_ct
                T_c_tag[:3, 3] = tvec
                T_w_b = cam.T_w_c @ T_c_tag @ T_tag_b
                if np.all(np.isfinite(T_w_b)):
                    cands.append(T_w_b)
    return cands


class UnderwaterAprilTagEstimator:
    """Detect waterproof AprilTags across dual submerged cameras and solve refractive 6D pose."""

    def __init__(
        self,
        tags: Optional[List[PlanarTagSpec]] = None,
        tag_source: str = "opencv",
        init_strategy: str = "legacy",
        ambiguity_ratio: float = 1.5,
    ) -> None:
        if tag_source not in _TAG_CORNER_PERMS:
            raise ValueError(f"Unsupported tag_source='{tag_source}'; expected 'opencv' or 'apriltag_official'.")
        if init_strategy not in ("legacy", "refine_all"):
            raise ValueError(f"Unsupported init_strategy='{init_strategy}'; expected 'legacy' or 'refine_all'.")

        self.tags = default_remus_apriltag_collar() if tags is None else tags
        self.tag_source = tag_source
        self._corner_perm = _TAG_CORNER_PERMS[tag_source]
        self.init_strategy = init_strategy
        self.ambiguity_ratio = float(ambiguity_ratio)
        self.tag_map: Dict[int, PlanarTagSpec] = {t.tag_id: t for t in self.tags}
        self._detector = None  # Lazy-loaded on first detect_image() call
        self.ordered_ids = [t.tag_id for t in self.tags]
        self.all_corners_body = np.vstack([t.corners_body_3d() for t in self.tags])

    def _get_detector(self):
        if self._detector is None:
            from pupil_apriltags import Detector

            self._detector = Detector(
                families="tag36h11",
                nthreads=4,
                quad_decimate=1.0,
                quad_sigma=0.0,
                refine_edges=1,
                decode_sharpening=0.25,
            )
        return self._detector

    def detect_image(self, image_bgr_or_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (uv_obs (4*N_tags, 2), vis_mask (4*N_tags,), conf (4*N_tags,)) for one image."""
        gray = cv2.cvtColor(image_bgr_or_rgb, cv2.COLOR_BGR2GRAY) if image_bgr_or_rgb.ndim == 3 else image_bgr_or_rgb
        dets = self._get_detector().detect(gray)

        n_pts = len(self.all_corners_body)
        uv = np.zeros((n_pts, 2), dtype=np.float64)
        vis = np.zeros(n_pts, dtype=bool)
        conf = np.zeros(n_pts, dtype=np.float64)

        for d in dets:
            if d.tag_id in self.tag_map and d.hamming == 0 and d.decision_margin >= 15.0:
                slot = self.ordered_ids.index(d.tag_id) * 4
                # For tag_source="opencv", pupil_apriltags order is already [TR, TL, BL, BR].
                # For tag_source="apriltag_official", official PNGs are rotated 180 deg -> permute [2, 3, 0, 1].
                uv[slot : slot + 4] = d.corners.astype(np.float64)[self._corner_perm]
                vis[slot : slot + 4] = True
                conf[slot : slot + 4] = min(1.0, float(d.decision_margin) / 50.0)
        return uv, vis, conf

    def estimate_pose_from_corners(
        self,
        cameras: List[SubmergedCamera],
        uvs: List[np.ndarray],
        viss: List[np.ndarray],
        confs: List[np.ndarray],
        T_init_guess: Optional[np.ndarray] = None,
        force_pinhole: bool = False,
    ) -> Dict[str, object]:
        """Solve 6-DoF pose directly from pre-detected/synthetic corner arrays (no pupil-apriltags needed)."""
        total_tags_seen = int(sum(int(np.sum(v) // 4) for v in viss))
        if total_tags_seen == 0:
            return {"success": False, "num_tags_detections": 0, "ambiguous": False}

        if self.init_strategy == "refine_all":
            ippe_cands = _tag_ippe_candidates(self.tags, cameras, uvs, viss, force_pinhole=force_pinhole)
            try:
                res = estimate_pose_multiview_refractive(
                    cameras,
                    self.all_corners_body,
                    uvs,
                    viss,
                    confs,
                    T_init_guess=T_init_guess,
                    robust_loss="soft_l1",
                    force_pinhole=force_pinhole,
                    extra_init_candidates=ippe_cands,
                    init_strategy="refine_all",
                    ambiguity_ratio=self.ambiguity_ratio,
                )
                res["num_tags_detections"] = total_tags_seen
                return res
            except Exception as exc:
                return {"success": False, "error": str(exc), "num_tags_detections": total_tags_seen, "ambiguous": False}

        # Legacy strategy (exact backwards compatibility with committed A1 results)
        shared = np.sum(np.stack(viss, axis=0), axis=0) >= 2
        try:
            if np.sum(shared) >= 3 or T_init_guess is not None:
                res = estimate_pose_multiview_refractive(
                    cameras,
                    self.all_corners_body,
                    uvs,
                    viss,
                    confs,
                    T_init_guess=T_init_guess,
                    robust_loss="soft_l1",
                    force_pinhole=force_pinhole,
                )
                res["num_tags_detections"] = total_tags_seen
                return res

            best_c = int(np.argmax([np.sum(v) for v in viss]))
            if np.sum(viss[best_c]) >= 4:
                mono = estimate_pose_monocular_refractive(
                    cameras[best_c],
                    self.all_corners_body,
                    uvs[best_c],
                    viss[best_c],
                    confs[best_c],
                    force_pinhole=force_pinhole,
                )
                res = estimate_pose_multiview_refractive(
                    cameras,
                    self.all_corners_body,
                    uvs,
                    viss,
                    confs,
                    T_init_guess=mono["T_w_b"],
                    robust_loss="soft_l1",
                    force_pinhole=force_pinhole,
                )
                res["num_tags_detections"] = total_tags_seen
                return res
        except Exception as exc:
            return {"success": False, "error": str(exc), "num_tags_detections": total_tags_seen, "ambiguous": False}

        return {"success": False, "num_tags_detections": total_tags_seen, "ambiguous": False}

    def estimate_pose(
        self,
        cameras: List[SubmergedCamera],
        images: List[np.ndarray],
        T_init_guess: Optional[np.ndarray] = None,
        force_pinhole: bool = False,
    ) -> Dict[str, object]:
        """Estimate 6-DoF REMUS pose from 1 or 2 synchronized underwater camera images."""
        uvs, viss, confs = [], [], []
        for img in images:
            uv, vis, cf = self.detect_image(img)
            uvs.append(uv)
            viss.append(vis)
            confs.append(cf)
        return self.estimate_pose_from_corners(
            cameras, uvs, viss, confs, T_init_guess=T_init_guess, force_pinhole=force_pinhole
        )
