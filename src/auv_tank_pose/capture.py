"""Stateful dual-camera stereo pairing & freeze-deduplication primitives."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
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


def append_timestamp_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one JSON record as a single line and flush + fsync to survive crashes/power loss (WP6.2)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_timestamps_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load a JSONL timestamp log line-by-line (tolerating an incomplete final line after crash)."""
    if not path.is_file():
        return []
    records: List[Dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            # Tolerate truncated final line if power was lost mid-write
            break
    return records


def fit_pts_to_host_time(t_host_s: np.ndarray, pts_ms: np.ndarray, window: int = 31) -> np.ndarray:
    """Sliding-window linear fit `t_host ≈ a + b * pts` to suppress network/decoder arrival jitter."""
    t_h = np.asarray(t_host_s, dtype=np.float64)
    pts = np.asarray(pts_ms, dtype=np.float64)
    n = len(t_h)
    if n < 3 or not np.all(np.isfinite(pts)) or float(np.ptp(pts)) < 1e-6:
        return t_h.copy()
    half = max(2, int(window) // 2)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        x = pts[lo:hi] - pts[i]
        y = t_h[lo:hi]
        if float(np.std(x)) < 1e-9:
            out[i] = t_h[i]
        else:
            slope, intercept = np.polyfit(x, y, 1)
            out[i] = float(intercept)
    return out


def detect_flash_onsets(
    timestamps_s: np.ndarray,
    brightness: np.ndarray,
    mad_k: float = 6.0,
    min_gap_s: float = 1.5,
    subframe_interp: bool = True,
) -> np.ndarray:
    """
    Detect strobe/LED flash onset timestamps using robust median + k * MAD thresholding (WP6.2).
    When `subframe_interp=True`, interpolates partial rising-edge frame brightness (`t[i] - frac * dt`)
    to achieve sub-frame onset resolution whenever flash duration >= 1 frame exposure.
    """
    t = np.asarray(timestamps_s, dtype=np.float64)
    b = np.asarray(brightness, dtype=np.float64)
    n = len(t)
    if n < 5:
        return np.zeros((0,), dtype=np.float64)

    base = float(np.median(b))
    mad = float(1.4826 * np.median(np.abs(b - base)))
    sigma = max(mad, 1e-3)
    thresh = base + float(mad_k) * sigma

    above = b > thresh
    if not np.any(above):
        return np.zeros((0,), dtype=np.float64)

    dts = np.diff(t)
    dt_med = float(np.median(dts[dts > 0])) if np.any(dts > 0) else (1.0 / 30.0)

    # Collect contiguous supra-threshold flash events separated by >= min_gap_s
    events: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            if not events or (t[i] - t[events[-1][0]]) >= float(min_gap_s):
                events.append((i, j))
            i = j + 1
        else:
            i += 1

    # Use median peak across all detected flashes as full-exposure reference amplitude
    peaks = [float(np.max(b[i0 : j0 + 1])) for i0, j0 in events]
    global_peak = float(np.median(peaks)) if peaks else base + 1.0

    onsets: List[float] = []
    for i0, j0 in events:
        if not subframe_interp:
            onsets.append(float(t[i0]))
            continue
        ev_peak = max(float(np.max(b[i0 : j0 + 1])), global_peak)
        amp = max(ev_peak - base, 1e-6)
        # Check if frame (i0 - 1) already captured a smaller partial rise above noise floor
        rise_idx = i0
        if i0 > 0 and (b[i0 - 1] - base) > max(2.5 * sigma, 0.05 * amp):
            rise_idx = i0 - 1
        frac = float(np.clip((b[rise_idx] - base) / amp, 0.0, 1.0))
        dt_loc = float(t[rise_idx] - t[rise_idx - 1]) if rise_idx > 0 else dt_med
        if dt_loc <= 0.0 or dt_loc > 3.0 * dt_med:
            dt_loc = dt_med
        onsets.append(float(t[rise_idx] - frac * dt_loc))
    return np.asarray(onsets, dtype=np.float64)


def estimate_flash_offset(
    t1_s: np.ndarray,
    b1: np.ndarray,
    t2_s: np.ndarray,
    b2: np.ndarray,
    mad_k: float = 6.0,
    min_gap_s: float = 1.5,
    max_pair_diff_s: float = 0.5,
    subframe_interp: bool = True,
) -> Dict[str, Any]:
    """
    Estimate `cam2_offset_ms = median(t2_onset - t1_onset) * 1000` across paired flashes (WP6.2).
    """
    o1 = detect_flash_onsets(t1_s, b1, mad_k=mad_k, min_gap_s=min_gap_s, subframe_interp=subframe_interp)
    o2 = detect_flash_onsets(t2_s, b2, mad_k=mad_k, min_gap_s=min_gap_s, subframe_interp=subframe_interp)
    if len(o1) == 0 or len(o2) == 0:
        raise RuntimeError(f"Insufficient flash events detected: cam1={len(o1)}, cam2={len(o2)}")

    diffs_ms: List[float] = []
    used2 = set()
    for t_a in o1:
        dists = np.abs(o2 - t_a)
        k = int(np.argmin(dists))
        if dists[k] <= float(max_pair_diff_s) and k not in used2:
            used2.add(k)
            diffs_ms.append(float((o2[k] - t_a) * 1000.0))

    if not diffs_ms:
        raise RuntimeError("No flash events could be paired between cam1 and cam2 within max_pair_diff_s!")

    arr = np.asarray(diffs_ms, dtype=np.float64)
    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "cam2_offset_ms": round(float(q50), 3),
        "iqr_ms": round(float(q75 - q25), 3),
        "n_flashes": len(diffs_ms),
        "per_flash_offsets_ms": [round(float(v), 3) for v in diffs_ms],
        "subframe_interp": bool(subframe_interp),
    }
