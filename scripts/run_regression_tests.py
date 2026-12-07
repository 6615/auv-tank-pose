#!/usr/bin/env python3
"""
CLI runner for the 9-item independent regression suite (WP2).

Usage:
    python scripts/run_regression_tests.py
    python scripts/run_regression_tests.py --only 2,3,7
    python scripts/run_regression_tests.py --require-all
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from auv_tank_pose.regression import run_all_checks


def main() -> None:
    proj_default = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run independent auv_tank_pose regression checks.")
    parser.add_argument("--proj", type=Path, default=proj_default, help="Repository root containing configs/ and optional assets")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated check indices (e.g. 2,3,4,7,8)")
    parser.add_argument("--require-all", action="store_true", help="Treat SKIP as FAIL (for full E2 asset verification)")
    args = parser.parse_args()

    only_ids = None
    if args.only:
        only_ids = [int(tok.strip()) for tok in args.only.split(",") if tok.strip()]

    counts = run_all_checks(args.proj.resolve(), only=only_ids, require_all=args.require_all)
    if counts["FAIL"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
