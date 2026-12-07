"""WP3 asset packaging & verified fetch tests (reproducible tar.gz, corruption & traversal defense)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tarfile
import pytest


def test_reproducible_targz_and_fetch_verify_idempotent_and_corruption_detection(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[1]
    src_dir = tmp_path / "src_data"
    (src_dir / "sub").mkdir(parents=True)
    (src_dir / "a.txt").write_text("hello auv\n", encoding="utf-8")
    (src_dir / "sub" / "b.bin").write_bytes(b"\x01\x02\x03\x04" * 100)

    arc1 = tmp_path / "pkg1.tar.gz"
    arc2 = tmp_path / "pkg2.tar.gz"
    manifest = tmp_path / "manifest.json"

    for arc in (arc1, arc2):
        proc = subprocess.run(
            [
                sys.executable,
                str(proj / "scripts" / "make_asset_manifest.py"),
                "--name", "demo_pkg",
                "--src", str(src_dir),
                "--out_archive", str(arc),
                "--url", arc.as_uri(),
                "--extract_to", "datasets/",
                "--manifest", str(manifest),
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Reproducibility: two independent runs produce byte-identical archives
    assert arc1.read_bytes() == arc2.read_bytes()

    dest = tmp_path / "clean_clone"
    dest.mkdir()
    # 1st fetch: downloads, verifies, extracts
    p1 = subprocess.run(
        [sys.executable, str(proj / "scripts" / "fetch_assets.py"), "--manifest", str(manifest), "--dest", str(dest)],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 0, p1.stderr
    assert "[OK] demo_pkg" in p1.stdout
    extracted = dest / "datasets" / "src_data" / "a.txt"
    assert extracted.read_text(encoding="utf-8") == "hello auv\n"

    # 2nd fetch: idempotent skip
    p2 = subprocess.run(
        [sys.executable, str(proj / "scripts" / "fetch_assets.py"), "--manifest", str(manifest), "--dest", str(dest)],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 0, p2.stderr
    assert "[SKIP] demo_pkg" in p2.stdout

    # Corrupt 1 byte -> must detect and exit non-zero!
    extracted.write_text("hello Auv\n", encoding="utf-8")
    p3 = subprocess.run(
        [sys.executable, str(proj / "scripts" / "fetch_assets.py"), "--manifest", str(manifest), "--dest", str(dest)],
        capture_output=True, text=True, check=False,
    )
    assert p3.returncode != 0
    assert "Corrupted" in p3.stderr


def test_fetch_assets_rejects_path_traversal_tarball(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[1]
    bad_tar = tmp_path / "evil.tar.gz"
    payload = tmp_path / "p.txt"
    payload.write_text("escape", encoding="utf-8")
    with tarfile.open(bad_tar, "w:gz") as tf:
        tf.add(payload, arcname="../escaped.txt")

    import hashlib
    sha = hashlib.sha256(bad_tar.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "assets": [
                    {
                        "name": "evil",
                        "url": bad_tar.as_uri(),
                        "sha256": sha,
                        "size_bytes": bad_tar.stat().st_size,
                        "archive": "tar.gz",
                        "extract_to": "datasets/",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dest = tmp_path / "clone"
    dest.mkdir()
    proc = subprocess.run(
        [sys.executable, str(proj / "scripts" / "fetch_assets.py"), "--manifest", str(manifest), "--dest", str(dest)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    assert not (dest / "escaped.txt").exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_fetch_assets_stdlib_only_imports() -> None:
    """WP3: scripts/fetch_assets.py must run with only Python stdlib (no third-party imports)."""
    import ast
    proj = Path(__file__).resolve().parents[1]
    tree = ast.parse((proj / "scripts" / "fetch_assets.py").read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib, f"Non-stdlib import in fetch_assets.py: {top}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib, f"Non-stdlib import in fetch_assets.py: {top}"
    assert pytest is not None
