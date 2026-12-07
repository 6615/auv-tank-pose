"""Asset-backed regression checks (checks 1, 5, 6, 9; E2 environment)."""

from __future__ import annotations

import pytest
from conftest import require_or_skip

from auv_tank_pose.regression import (
    SkipCheck,
    check_01_raw_inputs_and_keypoints,
    check_05_markerless_evidence_gate,
    check_06_cad_contour_front_surface,
    check_09_dataset_split_isolation,
)


def _run_asset_check(fn, proj_root) -> None:
    try:
        fn(proj_root)
    except SkipCheck as exc:
        require_or_skip("assets", False, str(exc))


@pytest.mark.assets
def test_asset_check_01_raw_inputs_and_keypoints(proj_root) -> None:
    _run_asset_check(check_01_raw_inputs_and_keypoints, proj_root)


@pytest.mark.assets
def test_asset_check_05_markerless_evidence_gate(proj_root) -> None:
    _run_asset_check(check_05_markerless_evidence_gate, proj_root)


@pytest.mark.assets
def test_asset_check_06_cad_contour_front_surface(proj_root) -> None:
    _run_asset_check(check_06_cad_contour_front_surface, proj_root)


@pytest.mark.assets
def test_asset_check_09_dataset_split_isolation(proj_root) -> None:
    _run_asset_check(check_09_dataset_split_isolation, proj_root)
