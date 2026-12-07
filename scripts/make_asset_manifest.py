#!/usr/bin/env python3
"""
Reproducible Asset Archive Packager & Manifest Updater (Owner Tool, WP3).

Packages target directories into bit-reproducible `.tar.gz` archives (sorted members,
mtime=0, uid=gid=0, empty uname/gname, gzip header mtime=0), computes SHA-256 and byte sizes,
and writes/updates `assets/manifest.json`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any, Dict


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_reproducible_targz(src_dir: Path, out_targz: Path, arc_prefix: str | None = None) -> Dict[str, Any]:
    """Create a bit-for-bit deterministic `.tar.gz` archive of `src_dir`."""
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        raise NotADirectoryError(f"Expected directory to package: {src_dir}")
    prefix = src_dir.name if arc_prefix is None else arc_prefix
    out_targz.parent.mkdir(parents=True, exist_ok=True)

    all_entries = sorted(src_dir.rglob("*"), key=lambda p: p.relative_to(src_dir).as_posix())

    def _reset_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
        ti.mtime = 0
        ti.uid = 0
        ti.gid = 0
        ti.uname = ""
        ti.gname = ""
        ti.mode = 0o755 if ti.isdir() else 0o644
        return ti

    with open(out_targz, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
            with tarfile.open(fileobj=gz_f, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for p in all_entries:
                    rel = p.relative_to(src_dir).as_posix()
                    arcname = f"{prefix}/{rel}" if prefix else rel
                    ti = tf.gettarinfo(str(p), arcname=arcname)
                    ti = _reset_tarinfo(ti)
                    if p.is_file():
                        with open(p, "rb") as src_f:
                            tf.addfile(ti, src_f)
                    elif p.is_dir():
                        tf.addfile(ti)

    return {
        "path": str(out_targz),
        "sha256": sha256_file(out_targz),
        "size_bytes": out_targz.stat().st_size,
    }


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Package reproducible tar.gz asset & update manifest.json (WP3)")
    parser.add_argument("--name", type=str, required=True, help="Asset name in manifest.json")
    parser.add_argument("--src", type=str, required=True, help="Source file or directory")
    parser.add_argument("--out_archive", type=str, default="", help="Output .tar.gz path (required if --src is a directory)")
    parser.add_argument("--url", type=str, required=True, help="Download URL to record in manifest.json")
    parser.add_argument("--extract_to", type=str, required=True, help="Target repo-relative path or directory")
    parser.add_argument("--license", type=str, default="<OWNER_TO_CONFIRM>")
    parser.add_argument("--manifest", type=str, default=str(proj / "assets" / "manifest.json"))
    args = parser.parse_args()

    src_p = Path(args.src)
    if src_p.is_dir():
        if not args.out_archive:
            raise ValueError("--out_archive is required when packaging a directory.")
        info = pack_reproducible_targz(src_p, Path(args.out_archive))
        archive_type = "tar.gz"
    elif src_p.is_file():
        info = {"path": str(src_p), "sha256": sha256_file(src_p), "size_bytes": src_p.stat().st_size}
        archive_type = "none"
    else:
        raise FileNotFoundError(f"Source does not exist: {src_p}")

    mpath = Path(args.manifest)
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    else:
        manifest = {"version": 1, "assets": []}

    entry = {
        "name": args.name,
        "url": args.url,
        "sha256": info["sha256"],
        "size_bytes": info["size_bytes"],
        "archive": archive_type,
        "extract_to": args.extract_to,
        "license": args.license,
    }
    assets = manifest.setdefault("assets", [])
    replaced = False
    for i, a in enumerate(assets):
        if a.get("name") == args.name:
            entry["required_for"] = a.get("required_for", [])
            assets[i] = entry
            replaced = True
            break
    if not replaced:
        entry["required_for"] = []
        assets.append(entry)

    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] Updated manifest '{args.name}': sha256={info['sha256']} size={info['size_bytes']} B -> {mpath}")


if __name__ == "__main__":
    main()
