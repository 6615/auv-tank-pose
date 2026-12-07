"""Runtime compatibility helpers (OpenCV distribution checks & metadata collection)."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import platform
import sys
import warnings
from typing import Dict, List, Optional

_OPENCV_DISTS = (
    "opencv-python",
    "opencv-contrib-python",
    "opencv-python-headless",
    "opencv-contrib-python-headless",
)


def installed_opencv_distributions() -> List[str]:
    """Return all installed PyPI OpenCV distribution names found in the active environment."""
    found: List[str] = []
    for dist_name in _OPENCV_DISTS:
        try:
            importlib_metadata.version(dist_name)
            found.append(dist_name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return found


def warn_if_multiple_opencv() -> List[str]:
    """Emit a RuntimeWarning if multiple conflicting OpenCV distributions share cv2."""
    found = installed_opencv_distributions()
    if len(found) > 1:
        warnings.warn(
            f"Multiple OpenCV distributions installed simultaneously ({found}). "
            "They write to the same 'cv2' package and can conflict. "
            "Uninstall all variants and install only 'opencv-python>=4.7'.",
            RuntimeWarning,
            stacklevel=2,
        )
    return found


def _safe_pkg_version(module_name: str, dist_name: Optional[str] = None) -> Optional[str]:
    if dist_name is not None:
        try:
            return importlib_metadata.version(dist_name)
        except importlib_metadata.PackageNotFoundError:
            pass
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "installed")
    except Exception:
        return None


def collect_runtime_metadata(extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Collect package versions and environment info for *.meta.json sidecar files."""
    meta: Dict[str, object] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "opencv_distributions": installed_opencv_distributions(),
        "packages": {
            "numpy": _safe_pkg_version("numpy"),
            "scipy": _safe_pkg_version("scipy"),
            "cv2": _safe_pkg_version("cv2"),
            "torch": _safe_pkg_version("torch"),
            "torchvision": _safe_pkg_version("torchvision"),
            "ultralytics": _safe_pkg_version("ultralytics"),
            "trimesh": _safe_pkg_version("trimesh"),
            "open3d": _safe_pkg_version("open3d"),
            "pupil_apriltags": _safe_pkg_version("pupil_apriltags", "pupil-apriltags"),
        },
    }
    if extra:
        meta.update(extra)
    return meta
