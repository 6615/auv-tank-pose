#!/usr/bin/env python3
"""
Recursive JSON result comparator with metric-suffix tolerances (WP1.4).

Usage:
    python scripts/compare_results.py A.json B.json [--atol-mm 0.5] [--atol-deg 0.05]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List


def _tol_for_key(key: str, atol_mm: float, atol_deg: float, atol_pct: float, atol_px: float) -> float:
    k = key.lower()
    if k.endswith("_mm"):
        return atol_mm
    if k.endswith("_deg"):
        return atol_deg
    if k.endswith("_pct"):
        return atol_pct
    if k.endswith("_px"):
        return atol_px
    if k.endswith("_m"):
        return atol_mm / 1000.0
    return 1e-9


def compare_objects(
    a: object,
    b: object,
    path: str,
    last_key: str,
    atol_mm: float,
    atol_deg: float,
    atol_pct: float,
    atol_px: float,
    diffs: List[str],
) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        keys_a, keys_b = set(a.keys()), set(b.keys())
        for k in sorted(keys_a - keys_b):
            diffs.append(f"{path}.{k}: only in A ({a[k]!r})")
        for k in sorted(keys_b - keys_a):
            diffs.append(f"{path}.{k}: only in B ({b[k]!r})")
        for k in sorted(keys_a & keys_b):
            compare_objects(a[k], b[k], f"{path}.{k}", k, atol_mm, atol_deg, atol_pct, atol_px, diffs)
        return

    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list length mismatch ({len(a)} vs {len(b)})")
            return
        for idx, (va, vb) in enumerate(zip(a, b)):
            compare_objects(va, vb, f"{path}[{idx}]", last_key, atol_mm, atol_deg, atol_pct, atol_px, diffs)
        return

    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs.append(f"{path}: bool mismatch ({a!r} vs {b!r})")
        return

    if isinstance(a, int) and isinstance(b, int):
        if a != b:
            diffs.append(f"{path}: int mismatch ({a} vs {b})")
        return

    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return
        tol = _tol_for_key(last_key, atol_mm, atol_deg, atol_pct, atol_px)
        if abs(fa - fb) > tol:
            diffs.append(f"{path}: {fa} vs {fb} (diff={abs(fa - fb):.6g} > tol={tol})")
        return

    if a != b:
        diffs.append(f"{path}: value mismatch ({a!r} vs {b!r})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two benchmark JSON files with metric-suffix tolerances.")
    parser.add_argument("file_a", type=Path)
    parser.add_argument("file_b", type=Path)
    parser.add_argument("--atol-mm", type=float, default=0.5)
    parser.add_argument("--atol-deg", type=float, default=0.05)
    parser.add_argument("--atol-pct", type=float, default=0.1)
    parser.add_argument("--atol-px", type=float, default=0.05)
    args = parser.parse_args()

    data_a = json.loads(args.file_a.read_text(encoding="utf-8"))
    data_b = json.loads(args.file_b.read_text(encoding="utf-8"))

    diffs: List[str] = []
    compare_objects(data_a, data_b, "$", "", args.atol_mm, args.atol_deg, args.atol_pct, args.atol_px, diffs)
    if diffs:
        print(f"[DIFF] {len(diffs)} difference(s) between {args.file_a} and {args.file_b}:")
        for line in diffs:
            print(f"  - {line}")
        sys.exit(1)
    print(f"[OK] {args.file_a} matches {args.file_b} within tolerances (mm={args.atol_mm}, deg={args.atol_deg}).")


if __name__ == "__main__":
    main()
