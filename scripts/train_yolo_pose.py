#!/usr/bin/env python3
"""
Train Markerless 2D Semantic Keypoint Detector (YOLO11n-Pose) on Isaac Sim RTX
Underwater Flat-Port Synthetic Dataset of the Gray-3D-Printed + Clear-Acrylic REMUS AUV.

Notes (WP9):
  - If `--weights` points to `yolo11n-pose.pt` and the file is absent locally, Ultralytics
    automatically downloads it from GitHub over the network (AGPL-3.0).
  - `BaseTrainer.read_results_csv` is monkeypatched below to tolerate whitespace-padded CSV headers
    in Ultralytics 8.3.x-8.4.x (tested on 8.4.228); a warning is emitted outside this range.
"""

from __future__ import annotations

import argparse
import random
import shutil
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import ultralytics
from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer


def _pandas_read_results_csv(self) -> dict:
    try:
        df = pd.read_csv(self.csv)
        df.columns = [c.strip() for c in df.columns]
        return df.to_dict(orient="list")
    except Exception:
        return {}


_TESTED_ULTRALYTICS_MINORS = {(8, 3), (8, 4)}
try:
    _uv_parts = tuple(int(p) for p in ultralytics.__version__.split(".")[:2])
    if _uv_parts not in _TESTED_ULTRALYTICS_MINORS:
        warnings.warn(
            f"BaseTrainer.read_results_csv monkeypatch was verified on ultralytics 8.3.x-8.4.x "
            f"(tested 8.4.228); detected {ultralytics.__version__}. Verify CSV logging compatibility.",
            RuntimeWarning,
            stacklevel=1,
        )
except Exception:
    pass
BaseTrainer.read_results_csv = _pandas_read_results_csv


def main() -> None:
    import torch

    proj = Path(__file__).resolve().parents[1]
    default_dev = "0" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=str(proj / "datasets" / "remus_yolo_pose" / "remus_pose.yaml"))
    parser.add_argument("--weights", type=str, default=str(proj / "weights" / "yolo11n-pose.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026, help="Global training seed (WP9.8)")
    parser.add_argument("--device", type=str, default=default_dev)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_proj = proj / "weights" / "yolo_runs"
    model = YOLO(args.weights)

    # IMPORTANT FOR 6D POSE: disable horizontal/vertical image mirroring (fliplr=0, flipud=0)
    # so right-handed 3D keypoint chirality (Port vs Starboard fin, Dorsal vs Ventral fin) is strictly preserved!
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        workers=4,
        project=str(out_proj),
        name="remus_pose",
        exist_ok=True,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.4,
        degrees=10.0,
        scale=0.35,
        hsv_h=0.02,
        hsv_s=0.35,
        hsv_v=0.35,
        pose=16.0,
        plots=False,
        verbose=True,
    )

    best_pt = out_proj / "remus_pose" / "weights" / "best.pt"
    dst_pt = proj / "weights" / "remus_yolo11n_pose_best.pt"
    if best_pt.is_file():
        shutil.copyfile(best_pt, dst_pt)
        print(f"[PASS] Exported best trained REMUS YOLO-Pose weights to: {dst_pt}")
    else:
        raise FileNotFoundError(f"Expected best checkpoint at {best_pt}")


if __name__ == "__main__":
    main()
