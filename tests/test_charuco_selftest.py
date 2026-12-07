"""Dual-camera underwater ChArUco calibration self-test (marked slow)."""

from __future__ import annotations

import subprocess
import sys
import yaml
import pytest


@pytest.mark.slow
def test_dual_charuco_selftest_isolated_output(proj_root, tmp_path) -> None:
    out_yaml = tmp_path / "selftest_rig.yaml"
    proc = subprocess.run(
        [sys.executable, str(proj_root / "scripts/calibrate_dual_charuco.py"), "--self_test", "--out", str(out_yaml)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[PASS]" in proc.stdout
    assert out_yaml.is_file()
    data = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert data["world_frame"] == "tank_world"
    # Measured RMSE ~0.213 px -> threshold max(2 * 0.213, 0.3) = 0.5 px
    assert float(data["reproj_rmse_px"]) < 0.5
