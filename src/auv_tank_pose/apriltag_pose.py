"""
Waterproof Multi-AprilTag Fiducial Collar & Dual-Camera Refractive 6D Pose Solver
for the REMUS Torpedo AUV.

Places 4 small waterproof AprilTags (tag36h11, IDs 0..3) on the opaque gray
3D-printed nose & aft ring (avoiding the transparent acrylic middle tube!) so
from any viewing angle / roll angle, at least 1-2 tags (4-8 corners) are visible.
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


@dataclass
class PlanarTagSpec:
    """3D placement of a square AprilTag on the REMUS AUV body frame."""

    tag_id: int
    center_body_m: np.ndarray      # (3,) tag center in REMUS body frame (+X fwd, +Y port, +Z up)
    x_right_body: np.ndarray       # (3,) unit vector along tag's local +X (bottom-left -> bottom-right)
    y_up_body: np.ndarray          # (3,) unit vector along tag's local +Y (bottom-left -> top-left)
    tag_size_m: float = 0.052      # active black-border square width (52 mm)

    def corners_body_3d(self) -> np.ndarray:
        """
        Return (4, 3) corners matching pupil-apriltags detection order on
        OpenCV DICT_APRILTAG_36h11 texture where texture top-left=(-xr, +yu),
        top-right=(+xr, +yu), bottom-left=(-xr, -yu), bottom-right=(+xr, -yu):
          0: top-right    (+h*xr + h*yu)
          1: top-left     (-h*xr + h*yu)
          2: bottom-left  (-h*xr - h*yu)
          3: bottom-right (+h*xr - h*yu)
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


def default_remus_apriltag_collar(tag_size_m: float = 0.076) -> List[PlanarTagSpec]:
    """
    4 waterproof AprilTags mounted vertically on flat mounting pads on the gray 3D-printed
    fore & aft sections of REMUS (facing horizontally toward the underwater diagonal cameras!):
      - Tag 0: Fore Port side (+Y outward normal = cross([-1,0,0], [0,0,1])), X = +0.245 m
      - Tag 1: Fore Starboard side (-Y outward normal = cross([+1,0,0], [0,0,1])), X = +0.245 m
      - Tag 2: Aft Port side (+Y outward normal = cross([-1,0,0], [0,0,1])), X = -0.235 m
      - Tag 3: Aft Starboard side (-Y outward normal = cross([+1,0,0], [0,0,1])), X = -0.235 m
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
    Render a crisp tag36h11 RGB texture with a 1-cell white quiet border surrounding
    the 8x8 black-bordered tag36h11 grid (total 10x10 cells; active black square = 8/10 of quad!).
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    # OpenCV draws the 8x8 black-bordered AprilTag
    inner_px = int(round(total_px * 0.8))
    tag_gray = cv2.aruco.generateImageMarker(aruco_dict, tag_id, inner_px, borderBits=1)
    # Note: pupil-apriltags orders corners around the 8x8 black border. Check orientation match!
    pad = (total_px - inner_px) // 2
    canvas = np.full((total_px, total_px), 255, dtype=np.uint8)
    canvas[pad : pad + inner_px, pad : pad + inner_px] = tag_gray
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


class UnderwaterAprilTagEstimator:
    """Detect waterproof AprilTags across dual submerged cameras and solve refractive 6D pose."""

    def __init__(self, tags: Optional[List[PlanarTagSpec]] = None) -> None:
        from pupil_apriltags import Detector

        self.tags = default_remus_apriltag_collar() if tags is None else tags
        self.tag_map: Dict[int, PlanarTagSpec] = {t.tag_id: t for t in self.tags}
        self.detector = Detector(
            families="tag36h11",
            nthreads=4,
            quad_decimate=1.0,
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
        )
        # Stack all (4 * N_tags, 3) 3D corners in fixed order
        self.ordered_ids = [t.tag_id for t in self.tags]
        self.all_corners_body = np.vstack([t.corners_body_3d() for t in self.tags])

    def detect_image(self, image_bgr_or_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (uv_obs (4*N_tags, 2), vis_mask (4*N_tags,), conf (4*N_tags,)) for one image."""
        gray = cv2.cvtColor(image_bgr_or_rgb, cv2.COLOR_BGR2GRAY) if image_bgr_or_rgb.ndim == 3 else image_bgr_or_rgb
        dets = self.detector.detect(gray)

        n_pts = len(self.all_corners_body)
        uv = np.zeros((n_pts, 2), dtype=np.float64)
        vis = np.zeros(n_pts, dtype=bool)
        conf = np.zeros(n_pts, dtype=np.float64)

        for d in dets:
            if d.tag_id in self.tag_map and d.hamming == 0 and d.decision_margin >= 15.0:
                slot = self.ordered_ids.index(d.tag_id) * 4
                # pupil_apriltags returns corners [top-right, top-left, bottom-left, bottom-right] in image coords,
                # matching PlanarTagSpec.corners_body_3d() order [0..3]!
                uv[slot : slot + 4] = d.corners.astype(np.float64)
                vis[slot : slot + 4] = True
                conf[slot : slot + 4] = min(1.0, float(d.decision_margin) / 50.0)
        return uv, vis, conf

    def estimate_pose(
        self,
        cameras: List[SubmergedCamera],
        images: List[np.ndarray],
        T_init_guess: Optional[np.ndarray] = None,
        force_pinhole: bool = False,
    ) -> Dict[str, object]:
        """Estimate 6-DoF REMUS pose from 1 or 2 synchronized underwater camera images."""
        uvs, viss, confs = [], [], []
        total_tags_seen = 0
        for img in images:
            uv, vis, cf = self.detect_image(img)
            uvs.append(uv)
            viss.append(vis)
            confs.append(cf)
            total_tags_seen += int(np.sum(vis) // 4)

        if total_tags_seen == 0:
            return {"success": False, "num_tags_detections": 0}

        # Check if >=3 corners are visible in >=2 views for multi-view triangulation; otherwise use multi-view with mono init
        shared = np.sum(np.stack(viss, axis=0), axis=0) >= 2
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

        # If Camera 1 sees tags on one side and Camera 2 sees different tags on the other side (0 shared tags,
        # e.g. Port tag in Cam1 + Starboard tag in Cam2!!), initialize from best single view then jointly refine BOTH views!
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

        return {"success": False, "num_tags_detections": total_tags_seen}
