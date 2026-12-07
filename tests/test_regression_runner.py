"""Regression runner behavior without external assets (5 PASS / 4 SKIP / 0 FAIL)."""

from __future__ import annotations

import shutil
import subprocess
import sys


def test_regression_runner_without_assets(proj_root, tmp_path) -> None:
    # Build minimal project directory with only configs/ (zero datasets/weights/raw_inputs)
    (tmp_path / "configs").mkdir()
    shutil.copyfile(proj_root / "configs/tank_and_cameras.yaml", tmp_path / "configs/tank_and_cameras.yaml")

    proc = subprocess.run(
        [sys.executable, str(proj_root / "scripts/run_regression_tests.py"), "--proj", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected failure:\n{proc.stdout}\n{proc.stderr}"
    assert "SUMMARY: 5 PASS, 4 SKIP, 0 FAIL" in proc.stdout

    proc_req = subprocess.run(
        [sys.executable, str(proj_root / "scripts/run_regression_tests.py"), "--proj", str(tmp_path), "--require-all"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_req.returncode == 1
    assert "SUMMARY: 5 PASS, 0 SKIP, 4 FAIL" in proc_req.stdout
