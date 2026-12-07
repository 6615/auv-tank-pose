"""Submerged dual-camera refractive geometry, calibration, AprilTag, & 6D pose estimation."""

from .refractive_stereo import (
    SubmergedCamera,
    compute_relative_extrinsics,
    look_at_extrinsics,
    triangulate_rays_midpoint,
    estimate_pose_monocular_refractive,
    estimate_pose_multiview_refractive,
)
from .calibration_charuco import (
    create_charuco_board,
    render_charuco_board_png,
    detect_charuco_corners,
    calibrate_dual_submerged_rig,
)
from .apriltag_pose import (
    PlanarTagSpec,
    default_remus_apriltag_collar,
    generate_tag36h11_texture,
    UnderwaterAprilTagEstimator,
)
from .hydro_ekf import (
    RemusHydroParams,
    TorpedoHydroEKF,
)
from .tro_markerless_pose import (
    degrade_underwater_image,
    extract_torpedo_roi,
    ROIZoomDSNTNet,
    RefractiveCADContourRefiner,
    TROMarkerlessEstimator,
)

__all__ = [
    "SubmergedCamera",
    "compute_relative_extrinsics",
    "look_at_extrinsics",
    "triangulate_rays_midpoint",
    "estimate_pose_monocular_refractive",
    "estimate_pose_multiview_refractive",
    "create_charuco_board",
    "render_charuco_board_png",
    "detect_charuco_corners",
    "calibrate_dual_submerged_rig",
    "PlanarTagSpec",
    "default_remus_apriltag_collar",
    "generate_tag36h11_texture",
    "UnderwaterAprilTagEstimator",
    "RemusHydroParams",
    "TorpedoHydroEKF",
    "degrade_underwater_image",
    "extract_torpedo_roi",
    "ROIZoomDSNTNet",
    "RefractiveCADContourRefiner",
    "TROMarkerlessEstimator",
]
