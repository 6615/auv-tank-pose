"""Submerged dual-camera refractive geometry, calibration, AprilTag, & 6D pose estimation."""

from __future__ import annotations

import importlib

from .apriltag_pose import (
    PlanarTagSpec,
    UnderwaterAprilTagEstimator,
    default_remus_apriltag_collar,
    generate_tag36h11_texture,
)
from .cad_refiner import RefractiveCADContourRefiner
from .calibration_charuco import (
    calibrate_dual_submerged_rig,
    create_charuco_board,
    detect_charuco_corners,
    render_charuco_board_png,
)
from .hydro_ekf import (
    RemusHydroParams,
    TorpedoHydroEKF,
)
from .refractive_stereo import (
    SubmergedCamera,
    compute_relative_extrinsics,
    estimate_pose_monocular_refractive,
    estimate_pose_multiview_refractive,
    look_at_extrinsics,
    triangulate_rays_midpoint,
)
from .roi import extract_torpedo_roi
from .underwater_degradation import degrade_underwater_image

_LAZY_ATTRS = {
    "ROIZoomDSNTNet": ".roi_dsnt_net",
    "TROMarkerlessEstimator": ".tro_markerless_pose",
}


def __getattr__(name: str):
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(module_name, __name__)
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"auv_tank_pose.{name} needs the optional vision dependencies "
            f"(missing module: {exc.name}). Install them with: pip install -e '.[vision]'"
        ) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRS))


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
