"""Shared pytest fixtures and AUV_REQUIRE non-silent skip guard."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

PROJ_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def proj_root() -> Path:
    return PROJ_ROOT


def require_or_skip(group: str, condition: bool, reason: str) -> None:
    """Fail if `group` is listed in AUV_REQUIRE env var; otherwise skip."""
    if condition:
        return
    req_raw = os.environ.get("AUV_REQUIRE", "")
    required = {tok.strip() for tok in req_raw.split(",") if tok.strip()}
    if group in required or "all" in required:
        pytest.fail(f"[AUV_REQUIRE={group}] Required condition failed: {reason}")
    pytest.skip(reason)
