"""Direct unit tests of StereoPairGate freeze deduplication and skew/staleness gating."""

from __future__ import annotations

import time
import numpy as np

from auv_tank_pose.capture import FramePacket, StereoPairGate, freeze_self_test


def test_freeze_self_test_direct() -> None:
    assert freeze_self_test(verbose=False) is True


def test_stereo_pair_gate_skew_and_staleness() -> None:
    gate = StereoPairGate(max_skew_ms=20.0, max_stale_ms=200.0, cam2_offset_ms=5.0)
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    t0 = time.monotonic()

    # Exact offset compensated: (t0) vs (t0 + 5ms - 5ms) -> 0 ms skew
    p1 = FramePacket(img, t0, time.time(), 10.0, seq=1)
    p2 = FramePacket(img, t0 + 0.005, time.time(), 15.0, seq=1)
    ok, reason, skew = gate.check_pair(p1, p2, now_mono_s=t0 + 0.02)
    assert ok and reason == "ok" and skew < 1e-6
    gate.mark_saved(p1, p2)

    # Frozen seq rejected
    ok2, reason2, _ = gate.check_pair(p1, p2, now_mono_s=t0 + 0.03)
    assert not ok2 and reason2 == "duplicate_or_frozen_seq"

    # Stale stream rejected
    p1_new = FramePacket(img, t0, time.time(), 20.0, seq=2)
    p2_new = FramePacket(img, t0 + 0.005, time.time(), 25.0, seq=2)
    ok3, reason3, _ = gate.check_pair(p1_new, p2_new, now_mono_s=t0 + 0.5)
    assert not ok3 and reason3.startswith("stale_stream")
