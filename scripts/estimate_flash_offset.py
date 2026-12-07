#!/usr/bin/env python3
"""
Inter-Camera Flash-Sync Exposure Offset Estimator for Dual RTSP Cameras (WP6.2).

Given a synchronized dual-camera recording containing >= 10 LED/strobe flashes (>= 2 s apart)
visible to both cameras, extracts per-frame ROI mean brightness, detects flash onsets via
median + k * MAD thresholding (with optional sub-frame rising-edge interpolation and optional
sliding-window PTS->host clock regression), and outputs `cam2_offset_ms` YAML for
`capture_rtsp_dual_fduac01.py --cam2_offset_ms`.

Resolution Note:
  Host-arrival timestamps without sub-frame rising-edge interpolation are quantized to ±1 frame
  (33-40 ms at 25-30 fps). Averaging multiple flashes only partially reduces frame quantization.
  Use flashes spanning >= 1.5 frame exposures so rising-edge sub-frame interpolation can recover
  sub-5 ms inter-camera offsets.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
import yaml

from auv_tank_pose.capture import (
    estimate_flash_offset,
    fit_pts_to_host_time,
    load_timestamps_jsonl,
)


def _extract_brightness_series(
    img_paths: List[Path],
    roi: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Compute per-frame mean grayscale intensity in `roi=(x,y,w,h)` or auto-selected max-variance 8x6 block."""
    if roi is not None:
        x, y, w, h = roi
        vals = []
        for p in img_paths:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is None:
                vals.append(float("nan"))
            else:
                vals.append(float(np.mean(g[y : y + h, x : x + w])))
        return np.asarray(vals, dtype=np.float64), roi

    # Auto-select highest temporal variance block on an 8x6 grid
    grid_vals = []
    H = W = 0
    for p in img_paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        H, W = g.shape[:2]
        small = cv2.resize(g, (8, 6), interpolation=cv2.INTER_AREA).astype(np.float64)
        grid_vals.append(small)
    if not grid_vals:
        raise FileNotFoundError("Could not read any images for brightness extraction!")
    stack = np.stack(grid_vals, axis=0)  # (N, 6, 8)
    var_map = np.var(stack, axis=0)
    by, bx = np.unravel_index(int(np.argmax(var_map)), var_map.shape)
    bw, bh = max(1, W // 8), max(1, H // 6)
    auto_roi = (int(bx * bw), int(by * bh), int(bw), int(bh))
    return stack[:, by, bx], auto_roi


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate Dual-RTSP Cam2 Exposure Offset from Flash Events (WP6.2)")
    parser.add_argument("--recording", type=str, required=True, help="Recording dir containing cam1/, cam2/, and sync_timestamps.jsonl")
    parser.add_argument("--roi", type=str, default="", help="Optional fixed ROI as 'x,y,w,h' (default: auto max-variance block)")
    parser.add_argument("--mad_k", type=float, default=6.0, help="MAD threshold multiplier for flash detection")
    parser.add_argument("--min_gap_s", type=float, default=1.5, help="Minimum gap between distinct flash events (s)")
    parser.add_argument("--no_subframe", action="store_true", help="Disable sub-frame rising-edge brightness interpolation")
    parser.add_argument("--use_pts_fit", action="store_true", help="Fit sliding-window t_host ≈ a + b * pts to suppress arrival jitter")
    parser.add_argument("--out", type=str, default="", help="Output YAML path (defaults to <recording>/flash_sync_offset.yaml)")
    args = parser.parse_args()

    rec_dir = Path(args.recording)
    jsonl_p = rec_dir / "sync_timestamps.jsonl"
    json_p = rec_dir / "sync_timestamps.json"
    if jsonl_p.is_file():
        records = load_timestamps_jsonl(jsonl_p)
    elif json_p.is_file():
        records = json.loads(json_p.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Neither sync_timestamps.jsonl nor sync_timestamps.json found in {rec_dir}")

    t1 = np.array([float(r["t1_mono_s"]) for r in records], dtype=np.float64)
    t2 = np.array([float(r["t2_mono_s"]) for r in records], dtype=np.float64)
    if args.use_pts_fit and all("pts1_ms" in r and "pts2_ms" in r for r in records):
        pts1 = np.array([float(r["pts1_ms"]) for r in records], dtype=np.float64)
        pts2 = np.array([float(r["pts2_ms"]) for r in records], dtype=np.float64)
        t1 = fit_pts_to_host_time(t1, pts1)
        t2 = fit_pts_to_host_time(t2, pts2)

    img1_paths = [rec_dir / "cam1" / f"pair_{int(r['idx']):04d}.png" for r in records]
    img2_paths = [rec_dir / "cam2" / f"pair_{int(r['idx']):04d}.png" for r in records]
    roi_tuple = tuple(int(v) for v in args.roi.split(",")) if args.roi else None

    b1, roi1 = _extract_brightness_series(img1_paths, roi=roi_tuple)
    b2, roi2 = _extract_brightness_series(img2_paths, roi=roi_tuple)

    res = estimate_flash_offset(
        t1, b1, t2, b2,
        mad_k=args.mad_k,
        min_gap_s=args.min_gap_s,
        subframe_interp=not args.no_subframe,
    )
    payload = {
        "recording_dir": str(rec_dir),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cam1_roi_xywh": list(roi1),
        "cam2_roi_xywh": list(roi2),
        "use_pts_fit": bool(args.use_pts_fit),
        **res,
        "resolution_note": (
            "Host-arrival timestamps without sub-frame rising-edge interpolation have ±1 frame "
            "(33-40 ms at 25-30 fps) quantization error; use >=10 flashes spaced >=2 s apart with "
            "sub-frame interpolation enabled for <5 ms offset estimation."
        ),
    }
    out_path = Path(args.out) if args.out else (rec_dir / "flash_sync_offset.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    print(
        f"[PASS] Estimated cam2_offset_ms = {res['cam2_offset_ms']:.3f} ms "
        f"(IQR = {res['iqr_ms']:.3f} ms, n_flashes = {res['n_flashes']}, subframe={res['subframe_interp']}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
