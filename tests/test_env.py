"""Environment & lazy-import invariants (WP1 / WP2)."""

from __future__ import annotations

import subprocess
import sys

from auv_tank_pose._compat import installed_opencv_distributions


def test_core_import_does_not_load_heavy_deps() -> None:
    code = (
        "import sys, auv_tank_pose as m; "
        "assert len(m.__all__) == 21; "
        "loaded = {'torch', 'torchvision', 'trimesh', 'ultralytics'} & set(sys.modules); "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_single_opencv_distribution() -> None:
    dists = installed_opencv_distributions()
    assert len(dists) <= 1, f"Conflicting OpenCV distributions installed: {dists}"
