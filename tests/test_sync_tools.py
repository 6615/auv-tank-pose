"""WP6.2 sync tools tests: flash-offset estimator (subframe & quantized) and JSONL crash-safe logs."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from auv_tank_pose.capture import (
    append_timestamp_jsonl,
    estimate_flash_offset,
    fit_pts_to_host_time,
    load_timestamps_jsonl,
)


def _synth_flash_brightness(
    t_host_s: np.ndarray,
    true_flash_starts_s: np.ndarray,
    flash_dur_s: float,
    host_offset_s: float,
    dt_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Simulate camera frame mean brightness integrating exposure over `(t_true - dt, t_true]`,
    where `t_host = t_true + host_offset_s + jitter`.
    """
    b = 40.0 + rng.normal(0.0, 0.8, size=len(t_host_s))
    amp = 180.0
    for idx, th in enumerate(t_host_s):
        t_end_true = th - host_offset_s
        t_start_true = t_end_true - dt_s
        overlap = 0.0
        for tf in true_flash_starts_s:
            ov = min(t_end_true, tf + flash_dur_s) - max(t_start_true, tf)
            if ov > 0.0:
                overlap += ov
        b[idx] += amp * min(1.0, overlap / dt_s)
    return b


def test_flash_offset_estimator_30fps_23ms_subframe_and_quantized() -> None:
    """WP6.2: 30 fps, 23 ms true offset, 12 flashes, 3 ms jitter -> <= 5 ms with subframe interpolation."""
    rng = np.random.default_rng(20260602)
    fps = 30.0
    dt = 1.0 / fps
    n_frames = int(32.0 * fps)
    true_offset_ms = 23.0

    # True camera exposure end times + 3 ms host-arrival jitter
    t_true_1 = np.arange(n_frames, dtype=np.float64) * dt
    t_true_2 = np.arange(n_frames, dtype=np.float64) * dt + 0.007  # arbitrary phase offset between free-running cameras
    t_host_1 = t_true_1 + rng.normal(0.0, 0.003, size=n_frames)
    t_host_2 = t_true_2 + (true_offset_ms * 1e-3) + rng.normal(0.0, 0.003, size=n_frames)

    # 12 flashes spaced ~2.2 s apart (with varied sub-frame phase), duration 60 ms (~1.8 frames)
    flash_starts = np.array([1.5 + 2.3 * k + rng.uniform(0.0, dt) for k in range(12)], dtype=np.float64)

    b1 = _synth_flash_brightness(t_true_1, flash_starts, flash_dur_s=0.060, host_offset_s=0.0, dt_s=dt, rng=rng)
    b2 = _synth_flash_brightness(t_true_2, flash_starts, flash_dur_s=0.060, host_offset_s=0.0, dt_s=dt, rng=rng)

    res_sub = estimate_flash_offset(t_host_1, b1, t_host_2, b2, subframe_interp=True)
    err_sub_ms = abs(res_sub["cam2_offset_ms"] - true_offset_ms)
    assert res_sub["n_flashes"] == 12
    assert err_sub_ms <= 5.0, f"Expected sub-frame offset err <= 5 ms, got {err_sub_ms:.2f} ms ({res_sub})"

    # Without sub-frame interpolation, ±1 frame (33.3 ms) quantization applies
    res_raw = estimate_flash_offset(t_host_1, b1, t_host_2, b2, subframe_interp=False)
    err_raw_ms = abs(res_raw["cam2_offset_ms"] - true_offset_ms)
    assert res_raw["n_flashes"] == 12
    assert err_raw_ms <= 34.0, f"Expected quantized offset err <= 1 frame (34 ms), got {err_raw_ms:.2f} ms"

    # PTS sliding-window regression reduces jitter on synthetic timestamps
    t_fit = fit_pts_to_host_time(t_host_1, t_true_1 * 1000.0, window=31)
    assert float(np.std(t_fit - t_true_1)) < float(np.std(t_host_1 - t_true_1))


def test_sync_timestamps_jsonl_append_and_line_independent_parsing(tmp_path: Path) -> None:
    """WP6.2: every appended JSONL line parses independently and survives a truncated trailing line."""
    p = tmp_path / "sync_timestamps.jsonl"
    for idx in range(5):
        append_timestamp_jsonl(p, {"idx": idx, "t1_mono_s": 10.0 + idx * 0.1, "t2_mono_s": 10.02 + idx * 0.1})

    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    for idx, line in enumerate(lines):
        parsed = json.loads(line)
        assert parsed["idx"] == idx

    # Simulate power-loss truncated trailing line
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"idx": 5, "t1_mono_s": 10.5')
    loaded = load_timestamps_jsonl(p)
    assert len(loaded) == 5
    assert [r["idx"] for r in loaded] == [0, 1, 2, 3, 4]
