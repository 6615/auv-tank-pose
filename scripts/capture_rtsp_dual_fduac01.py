#!/usr/bin/env python3
"""
Dual-RTSP Low-Latency Recorder for FOUNDER FD-UAC-01 IP Cameras with Strict Frame-Sequence
Deduplication, Monotonic Staleness Governance, & Flash-Sync Offset Support.

Important Metrology Notice:
  FD-UAC-01 is an ONVIF/RTSP network camera without a hardware GPIO trigger wire.
  `t_grab_mono_s` measures host packet-arrival monotonic time (NOT sensor exposure time!).
  Before dynamic experiments, fire an independent LED/strobe flash visible to both cameras
  to measure and pass `--cam2_exposure_offset_ms` and quantify residual exposure jitter!
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class FramePacket:
    image: np.ndarray
    t_mono_s: float
    t_wall_s: float
    stream_pts_ms: float
    seq: int


class LowLatencyRTSPReader:
    """Background frame-draining RTSP reader with monotonic timestamping, sequence counting, and auto-reconnect."""

    def __init__(self, url: str, name: str, reconnect_timeout_s: float = 2.0) -> None:
        self.url = url
        self.name = name
        self.reconnect_timeout_s = reconnect_timeout_s
        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None
        self._seq: int = 0
        self._reconnects: int = 0
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> "LowLatencyRTSPReader":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=2.5)

    def latest(self) -> Optional[FramePacket]:
        with self._lock:
            if self._latest is None:
                return None
            return FramePacket(
                image=self._latest.image.copy(),
                t_mono_s=self._latest.t_mono_s,
                t_wall_s=self._latest.t_wall_s,
                stream_pts_ms=self._latest.stream_pts_ms,
                seq=self._latest.seq,
            )

    def inject_test_packet(self, pkt: FramePacket) -> None:
        """Used for deterministic fault-injection unit testing of freeze/deduplication logic."""
        with self._lock:
            self._latest = pkt

    def _open_cap(self) -> cv2.VideoCapture:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self) -> None:
        cap = self._open_cap()
        last_ok_mono = time.monotonic()
        while not self._stop:
            ok = cap.grab()
            t_mono = time.monotonic()
            t_wall = time.time()
            if not ok:
                if (t_mono - last_ok_mono) > self.reconnect_timeout_s:
                    cap.release()
                    time.sleep(0.2)
                    cap = self._open_cap()
                    self._reconnects += 1
                    last_ok_mono = time.monotonic()
                else:
                    time.sleep(0.005)
                continue

            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            ok_r, img = cap.retrieve()
            if ok_r and img is not None and img.size > 0:
                last_ok_mono = t_mono
                with self._lock:
                    self._seq += 1
                    self._latest = FramePacket(
                        image=img,
                        t_mono_s=t_mono,
                        t_wall_s=t_wall,
                        stream_pts_ms=pts_ms,
                        seq=self._seq,
                    )
        cap.release()


class StereoPairGate:
    """
    Stateful stereo pairing filter enforcing:
      1) Strictly increasing frame sequence numbers on BOTH cameras (zero duplicate saves on frozen streams!)
      2) Maximum frame age `max_stale_ms` relative to current monotonic clock
      3) Maximum inter-camera arrival skew `max_skew_ms` (after applying measured `cam2_offset_ms`).
    """

    def __init__(self, max_skew_ms: float = 22.0, max_stale_ms: float = 400.0, cam2_offset_ms: float = 0.0) -> None:
        self.max_skew_ms = max_skew_ms
        self.max_stale_ms = max_stale_ms
        self.cam2_offset_s = cam2_offset_ms * 1e-3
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
            return False, "duplicate_or_frozen_seq", abs((p1.t_mono_s - (p2.t_mono_s - self.cam2_offset_s)) * 1000.0)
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


def _run_freeze_self_test() -> None:
    """Verify fault injection: 2 streams produce exactly 1 frame 4ms apart then freeze -> saves 1 pair, NEVER 3!"""
    gate = StereoPairGate(max_skew_ms=22.0, max_stale_ms=500.0)
    t0 = time.monotonic()
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    p1 = FramePacket(img, t0, time.time(), 100.0, seq=1)
    p2 = FramePacket(img, t0 + 0.004, time.time(), 104.0, seq=1)

    saved_count = 0
    reasons: List[str] = []
    for step in range(5):
        ok, reason, _ = gate.check_pair(p1, p2, t0 + 0.010 * (step + 1))
        reasons.append(reason)
        if ok:
            gate.mark_saved(p1, p2)
            saved_count += 1

    assert saved_count == 1, f"Expected exactly 1 saved pair on frozen stream, got {saved_count}!"
    print(f"[PASS] Freeze fault-injection self-test: saved={saved_count}/5 polls | reasons={reasons}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronized Dual FD-UAC-01 RTSP Stereo Grabber")
    parser.add_argument("--rtsp1", type=str, default="", help="Cam 1 RTSP URL")
    parser.add_argument("--rtsp2", type=str, default="", help="Cam 2 RTSP URL")
    parser.add_argument("--out_dir", type=str, default="", help="Output folder (creates cam1/ and cam2/)")
    parser.add_argument("--mode", choices=["calib", "record"], default="calib")
    parser.add_argument("--max_skew_ms", type=float, default=22.0, help="Max host arrival |t1 - t2| in ms")
    parser.add_argument("--max_stale_ms", type=float, default=400.0, help="Max frame age before stream declared stalled")
    parser.add_argument("--cam2_offset_ms", type=float, default=0.0, help="Flash-calibrated Cam2 minus Cam1 latency offset (ms)")
    parser.add_argument("--fps", type=float, default=15.0, help="Target recording rate in record mode")
    parser.add_argument("--self_test_freeze", action="store_true", help="Run offline frozen-stream deduplication self-test")
    args = parser.parse_args()

    if args.self_test_freeze:
        _run_freeze_self_test()
        return

    if not (args.rtsp1 and args.rtsp2 and args.out_dir):
        raise ValueError("--rtsp1, --rtsp2, and --out_dir are required unless --self_test_freeze is set.")

    out = Path(args.out_dir)
    (out / "cam1").mkdir(parents=True, exist_ok=True)
    (out / "cam2").mkdir(parents=True, exist_ok=True)

    # Resume numbering after any existing pair_XXXX.png files so existing captures are never overwritten!
    existing = sorted((out / "cam1").glob("pair_*.png"))
    saved = (int(existing[-1].stem.split("_")[-1]) + 1) if existing else 0
    ts_path = out / "sync_timestamps.json"
    timestamps = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else []

    gate = StereoPairGate(args.max_skew_ms, args.max_stale_ms, args.cam2_offset_ms)
    r1 = LowLatencyRTSPReader(args.rtsp1, "cam1").start()
    r2 = LowLatencyRTSPReader(args.rtsp2, "cam2").start()
    print(f"[INFO] Dual FD-UAC-01 capture started (resuming at index {saved}). Press 's'/SPACE in calib mode, 'q' to quit.")

    next_save_mono = time.monotonic()
    try:
        while True:
            p1 = r1.latest()
            p2 = r2.latest()
            now_m = time.monotonic()
            ok_pair, status_msg, skew_ms = gate.check_pair(p1, p2, now_m)
            if p1 is None or p2 is None:
                time.sleep(0.02)
                continue

            vis = np.hstack([cv2.resize(p1.image, (640, 360)), cv2.resize(p2.image, (640, 360))])
            color = (40, 230, 60) if ok_pair else (30, 80, 255)
            cv2.putText(
                vis,
                f"Arrival Skew: {skew_ms:5.1f}ms | Seq:({p1.seq},{p2.seq}) | {status_msg} | Saved:{saved}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                color,
                2,
            )
            cv2.imshow("FD-UAC-01 Dual RTSP Preview", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            want_save = (args.mode == "calib" and key in (ord("s"), ord(" "))) or (
                args.mode == "record" and now_m >= next_save_mono and ok_pair
            )
            if want_save:
                if not ok_pair:
                    print(f"[REJECTED] Pair not saved: {status_msg}")
                    continue
                f1_p = out / "cam1" / f"pair_{saved:04d}.png"
                f2_p = out / "cam2" / f"pair_{saved:04d}.png"
                w1 = cv2.imwrite(str(f1_p), p1.image)
                w2 = cv2.imwrite(str(f2_p), p2.image)
                if not (w1 and w2):
                    raise IOError(f"cv2.imwrite failed writing {f1_p} or {f2_p} (check disk space!)")

                gate.mark_saved(p1, p2)
                next_save_mono = now_m + 1.0 / max(args.fps, 0.5)
                timestamps.append({
                    "idx": saved,
                    "seq1": p1.seq,
                    "seq2": p2.seq,
                    "t1_mono_s": p1.t_mono_s,
                    "t2_mono_s": p2.t_mono_s,
                    "t1_wall_s": p1.t_wall_s,
                    "t2_wall_s": p2.t_wall_s,
                    "pts1_ms": p1.stream_pts_ms,
                    "pts2_ms": p2.stream_pts_ms,
                    "host_arrival_skew_ms": skew_ms,
                    "timestamp_source": "host_monotonic_arrival_not_sensor_exposure",
                })
                print(f"[SAVED #{saved:04d}] seq=({p1.seq},{p2.seq}) arrival_skew={skew_ms:.2f} ms")
                saved += 1
    finally:
        r1.stop()
        r2.stop()
        cv2.destroyAllWindows()
        ts_path.write_text(json.dumps(timestamps, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
