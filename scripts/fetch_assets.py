#!/usr/bin/env python3
"""
Standard-Library-Only Verified Asset Fetcher & Safe Archive Extractor (WP3).

Downloads datasets, meshes, and weights defined in `assets/manifest.json` into a temporary file,
verifies SHA-256 before moving or extracting, uses safe tar extraction (`filter="data"` on
Python 3.10.12+/3.11.4+/3.12+ with explicit path-traversal & link validation fallback), and skips
already-verified assets on repeat runs unless `--force` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from typing import Any, Dict, List, Optional


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract tar archive blocking absolute paths, `..`, and escaping symlinks/hardlinks."""
    dest_resolved = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tf:
        # Always pre-validate member paths & link targets even on Python >=3.12 for defense in depth
        for member in tf.getmembers():
            mpath = Path(member.name)
            if mpath.is_absolute() or ".." in mpath.parts:
                raise ValueError(f"Refusing unsafe tar member path: {member.name!r}")
            target = (dest_resolved / mpath).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"Tar member escapes destination directory: {member.name!r}")
            if member.issym() or member.islnk():
                link_p = Path(member.linkname)
                if link_p.is_absolute():
                    raise ValueError(f"Refusing absolute link in tar archive: {member.name!r} -> {member.linkname!r}")
                link_target = (target.parent / link_p).resolve()
                if link_target != dest_resolved and dest_resolved not in link_target.parents:
                    raise ValueError(f"Tar link escapes destination directory: {member.name!r} -> {member.linkname!r}")

        sig = inspect.signature(tf.extractall)
        if "filter" in sig.parameters:
            tf.extractall(path=dest_resolved, filter="data")
        else:
            tf.extractall(path=dest_resolved)


def _stamp_path(dest_root: Path, name: str) -> Path:
    return dest_root / ".asset_stamps" / f"{name}.sha256"


def _is_already_verified(asset: Dict[str, Any], dest_root: Path) -> bool:
    expected = str(asset["sha256"]).lower()
    if asset.get("archive", "none") == "none":
        target = dest_root / asset["extract_to"]
        if not target.is_file():
            return False
        actual = sha256_file(target).lower()
        if actual != expected:
            raise ValueError(
                f"Checksum mismatch on existing asset '{asset['name']}' at {target}: "
                f"expected {expected}, got {actual}!"
            )
        return True

    stamp = _stamp_path(dest_root, asset["name"])
    extract_dir = dest_root / asset["extract_to"]
    if not (stamp.is_file() and extract_dir.exists()):
        return False
    rec = json.loads(stamp.read_text(encoding="utf-8"))
    if rec.get("archive_sha256", "").lower() != expected:
        raise ValueError(f"Archive stamp mismatch for '{asset['name']}' (expected {expected}, found {rec.get('archive_sha256')})")
    for rel_file, f_sha in rec.get("files", {}).items():
        fp = extract_dir / rel_file
        if not fp.is_file():
            raise ValueError(f"Extracted file missing for '{asset['name']}': {fp}")
        if sha256_file(fp).lower() != f_sha.lower():
            raise ValueError(f"Corrupted extracted file for '{asset['name']}': {fp}")
    return True


def fetch_assets(
    manifest_path: Path,
    dest_root: Path,
    only: Optional[List[str]] = None,
    force: bool = False,
) -> Dict[str, str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets = manifest.get("assets", [])
    if only:
        wanted = set(only)
        assets = [a for a in assets if a["name"] in wanted]
        missing = wanted - {a["name"] for a in assets}
        if missing:
            raise KeyError(f"Unknown asset names in --only: {sorted(missing)}")

    statuses: Dict[str, str] = {}
    for asset in assets:
        name = asset["name"]
        url = str(asset["url"])
        expected_sha = str(asset["sha256"]).lower()
        if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
            raise ValueError(f"Asset '{name}' has unpopulated or invalid sha256 in manifest: {expected_sha!r}")
        if url.startswith("<"):
            raise ValueError(f"Asset '{name}' URL is still a placeholder ({url!r}); configure a release mirror first.")

        if not force and _is_already_verified(asset, dest_root):
            print(f"[SKIP] {name}: already present and SHA-256 verified.")
            statuses[name] = "skipped"
            continue

        print(f"[FETCH] {name} from {url} ...")
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f"auv_asset_{name}_")
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            with urllib.request.urlopen(url) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1 << 20)
            actual_sha = sha256_file(tmp_path).lower()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 verification failed for '{name}': expected {expected_sha}, got {actual_sha}"
                )

            arch = asset.get("archive", "none")
            if arch == "none":
                target = dest_root / asset["extract_to"]
                if target.exists() and not force:
                    raise FileExistsError(f"Refusing to overwrite existing {target} without --force")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(tmp_path), str(target))
            elif arch in ("tar.gz", "tgz", "tar"):
                extract_dir = dest_root / asset["extract_to"]
                # Record extracted file hashes to detect later corruption on repeat runs
                with tarfile.open(tmp_path, "r:*") as tf:
                    file_members = [m.name for m in tf.getmembers() if m.isfile()]
                _safe_extract_tar(tmp_path, extract_dir)
                file_hashes = {rel: sha256_file(extract_dir / rel) for rel in sorted(file_members)}
                stamp = _stamp_path(dest_root, name)
                stamp.parent.mkdir(parents=True, exist_ok=True)
                stamp.write_text(
                    json.dumps({"archive_sha256": expected_sha, "files": file_hashes}, indent=2),
                    encoding="utf-8",
                )
            else:
                raise ValueError(f"Unsupported archive type '{arch}' for asset '{name}'")
            print(f"[OK] {name}: verified SHA-256 ({expected_sha[:12]}...).")
            statuses[name] = "fetched"
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    return statuses


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Fetch and SHA-256-verify external assets (WP3)")
    parser.add_argument("--manifest", type=str, default=str(proj / "assets" / "manifest.json"))
    parser.add_argument("--dest", type=str, default=str(proj), help="Destination repo root directory")
    parser.add_argument("--only", action="append", default=[], help="Asset name(s) to fetch (repeatable or comma-separated)")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing files")
    args = parser.parse_args()

    only_list: List[str] = []
    for item in args.only:
        only_list.extend(x.strip() for x in item.split(",") if x.strip())

    try:
        fetch_assets(Path(args.manifest), Path(args.dest), only=only_list or None, force=args.force)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
