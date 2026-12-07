"""AprilTag corner-ordering contract (OpenCV vs Official 180-deg PNG) and A4 PDF sheet test (WP4.1)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np
import pytest
from conftest import require_or_skip

from auv_tank_pose import (
    UnderwaterAprilTagEstimator,
    default_remus_apriltag_collar,
    generate_tag36h11_texture,
)


def _label_corners(corners: np.ndarray) -> list[str]:
    c = corners.mean(axis=0)
    return [("T" if y < c[1] else "B") + ("L" if x < c[0] else "R") for x, y in corners]


@pytest.mark.apriltag
def test_apriltag_corner_order_opencv_vs_official() -> None:
    try:
        import pupil_apriltags  # noqa: F401
    except ModuleNotFoundError as exc:
        require_or_skip("apriltag", False, f"Optional apriltag dependency missing: {exc.name}")
        return

    collar = default_remus_apriltag_collar(tag_size_m=0.076)
    est_cv = UnderwaterAprilTagEstimator(collar, tag_source="opencv")
    est_off = UnderwaterAprilTagEstimator(collar, tag_source="apriltag_official")

    for tag_id in range(4):
        slot = tag_id * 4
        tex_cv = generate_tag36h11_texture(tag_id, total_px=320)
        tex_off = np.ascontiguousarray(np.rot90(tex_cv, 2))  # official PNG == OpenCV rotated 180 deg

        # 1. OpenCV upright texture + tag_source="opencv" -> [TR, TL, BL, BR]
        uv1, vis1, _ = est_cv.detect_image(tex_cv)
        assert np.all(vis1[slot : slot + 4])
        assert _label_corners(uv1[slot : slot + 4]) == ["TR", "TL", "BL", "BR"]

        # 2. Official (180-deg rotated) texture + tag_source="apriltag_official" -> [TR, TL, BL, BR]
        uv2, vis2, _ = est_off.detect_image(tex_off)
        assert np.all(vis2[slot : slot + 4])
        assert _label_corners(uv2[slot : slot + 4]) == ["TR", "TL", "BL", "BR"]

        # 3. Mismatched cross-check: official texture + tag_source="opencv" -> [BL, BR, TR, TL]
        uv3, vis3, _ = est_cv.detect_image(tex_off)
        assert np.all(vis3[slot : slot + 4])
        assert _label_corners(uv3[slot : slot + 4]) == ["BL", "BR", "TR", "TL"]


def test_make_apriltag_sheet_pdf_geometry(proj_root: Path, tmp_path: Path) -> None:
    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError:
        pytest.skip("Optional viz dependency (matplotlib) not installed")

    spec = importlib.util.spec_from_file_location("make_apriltag_sheet", proj_root / "scripts/make_apriltag_sheet.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_pdf = tmp_path / "tags_a4.pdf"
    info = mod.generate_apriltag_a4_pdf(out_pdf, black_size_mm=76.0)
    assert out_pdf.is_file() and out_pdf.stat().st_size > 1000
    assert info["page_size_mm"] == [210.0, 297.0]
    assert abs(info["black_outer_size_mm"] - 76.0) < 1e-6
    assert abs(info["total_quad_size_mm"] - 95.0) < 1e-6
    assert len(info["tags"]) == 4
    for tb in info["tags"]:
        bx0, by0, bx1, by1 = tb["black_bbox_mm"]
        tx0, ty0, tx1, ty1 = tb["total_bbox_mm"]
        assert abs((bx1 - bx0) - 76.0) < 1e-6 and abs((by1 - by0) - 76.0) < 1e-6
        assert abs((tx1 - tx0) - 95.0) < 1e-6 and abs((ty1 - ty0) - 95.0) < 1e-6
