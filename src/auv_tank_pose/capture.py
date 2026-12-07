"""Stateful dual-camera stereo pairing & freeze-deduplication primitives."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class FramePacket:
    image: np.ndarray
    t_mono_s: float
    t_wall_s: float
    stream_pts_ms: float
    seq: int


class StereoPairGate:
    """
    Stateful stereo pairing filter enforcing:
      1) Strictly increasing frame sequence numbers on BOTH cameras (zero duplicate saves on frozen streams)
      2) Maximum frame age `max_stale_ms` relative to current monotonic clock
      3) Maximum inter-camera arrival skew `max_skew_ms` (after applying measured `cam2_offset_ms`).
    """

    def __init__(
        self,
        max_skew_ms: float = 22.0,
        max_stale_ms: float = 400.0,
        cam2_offset_ms: float = 0.0,
    ) -> None:
        self.max_skew_ms = float(max_skew_ms)
        self.max_stale_ms = float(max_stale_ms)
        self.cam2_offset_s = float(cam2_offset_ms) * 1e-3
        self.last_saved_seq1: int = 0
        self.last_saved_seq2: int = 0

    def check_pair(
        self,
        p1: Optional[FramePacket],
        p2: Optional[FramePacket],
        now_mono_s: float,
    ) -> Tuple[bool, str, float]:
        if p1 is None or p2 is None:
            return False, "waiting_for_first_frame", float("inf")
        if p1.seq <= self.last_saved_seq1 or p2.seq <= self.last_saved_seq2:
            return (
                False,
                "duplicate_or_frozen_seq",
                abs((p1.t_mono_s - (p2.t_mono_s - self.cam2_offset_s)) * 1000.0),
            )
        age1_ms = (now_mono_s - p1.t_mono_s) * 1000.0
        age2_ms = (now_mono_s - p2.t_mono_s) * 1000.0
        skew_ms = abs((p1.t_mono_s - (p2.t_mono_s - self.cam2_offset_s)) * 1000.0)
        if max(age1_ms, age2_ms) > self.max_stale_ms:
            return False, f"stale_stream(age={max(age1_ms, age2_ms):.0f}ms)", skew_ms
        if skew_ms > self.max_skew_ms:
            return False, f"skew_exceeded({skew_ms:.1f}ms)", skew_ms
        return True, "ok", skew_ms

    def mark_saved(self, p1: FramePacket, p2: FramePacket) -> None:
        self.last_saved_seq1 = p1.seq
        self.last_saved_seq2 = p2.seq


def freeze_self_test(verbose: bool = True) -> bool:
    """
    Fault-injection self-test: two streams emit 1 frame 4 ms apart then freeze across 5 polls.
    Must accept exactly 1 pair (0 duplicates). Returns True on pass.
    """
    gate = StereoPairGate(max_skew_ms=22.0, max_stale_ms=500.0)
    t0 = time.monotonic()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    p1 = FramePacket(img, t0, time.time(), 100.0, seq=1)
    p2 = FramePacket(img, t0 + 0.004, time.time(), 104.0, seq=1)
    saved = 0
    reasons: List[str] = []
    for step in range(5):
        ok, reason, _ = gate.check_pair(p1, p2, now_mono_s=t0 + 0.01 * step)
        reasons.append(reason)
        if ok:
            gate.mark_saved(p1, p2)
            saved += 1
    if saved != 1:
        raise AssertionError(f"Expected 1 saved pair on frozen stream, got {saved} ({reasons})")
    if verbose:
        print(f"[PASS] Freeze fault-injection self-test: saved={saved}/5 polls | reasons={reasons}")
    return True
