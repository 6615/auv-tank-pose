#!/usr/bin/env python3
"""
Train Stage-2 High-Resolution ROI-Zoom Spatial-Softmax (DSNT) + Anisotropic Spread Network.
Supervises coordinate & Gaussian peak sharpness ONLY on truly unoccluded keypoints (`v == 2`),
while encouraging wider spatial uncertainty spread on self-occluded (`v == 1`) keypoints!

Important Metrology / Reproducibility Notes (WP9):
  - `pretrained=True` downloads torchvision ImageNet ResNet34 weights over the internet unless cached.
  - The anisotropic spread term uses `diff_xy / s_xy + 0.08 * log(s_xy)`. Because the log regularizer
    weight is `0.08` (not `1.0`), predicted `std_uv` values are NOT statistically calibrated
    uncertainties; they serve as relative inverse-variance weights coupled to downstream evidence gates.
  - Pass `--seed` for deterministic torch, NumPy, DataLoader worker, and dataset augmentation RNGs.

Saves best checkpoint to: weights/remus_tro_roi_dsnt_best.pt
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from auv_tank_pose import (
    ROIZoomDSNTNet,
    degrade_underwater_image,
    extract_torpedo_roi,
)
from auv_tank_pose.tro_markerless_pose import full_uv_to_roi_norm


class RemusROIPoseDataset(Dataset):
    def __init__(self, root_dir: Path, split: str, augment: bool = True, base_seed: int = 2026) -> None:
        self.augment = augment
        self.base_seed = int(base_seed)
        self._aug_counter = 0
        self.samples = []
        img_dir = root_dir / "images" / split
        lbl_dir = root_dir / "labels" / split

        for img_p in sorted(img_dir.glob("*.jpg")):
            lbl_p = lbl_dir / (img_p.stem + ".txt")
            if not lbl_p.exists():
                continue
            vals = [float(x) for x in lbl_p.read_text(encoding="utf-8").strip().split()]
            if len(vals) < 5 + 7 * 3:
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            H, W = img.shape[:2]
            cx, cy, bw, bh = vals[1] * W, vals[2] * H, vals[3] * W, vals[4] * H
            bbox = np.array([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dtype=np.float64)
            kpts = np.zeros((7, 2), dtype=np.float64)
            vflag = np.zeros(7, dtype=np.int32)
            for k in range(7):
                kpts[k, 0] = vals[5 + 3 * k] * W
                kpts[k, 1] = vals[5 + 3 * k + 1] * H
                vflag[k] = int(round(vals[5 + 3 * k + 2]))
            self.samples.append((img, bbox, kpts, vflag))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img, bbox_orig, kpts_full, vflag = self.samples[idx]
        if self.augment:
            self._aug_counter += 1
            rng = np.random.default_rng(self.base_seed + idx * 100003 + self._aug_counter * 1009)
        else:
            rng = np.random.default_rng(idx + 100)

        bbox = bbox_orig.copy()
        pad_scale = 1.38
        if self.augment:
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            dx = rng.uniform(-0.08, 0.08) * bw
            dy = rng.uniform(-0.10, 0.10) * bh
            bbox[0] += dx; bbox[2] += dx
            bbox[1] += dy; bbox[3] += dy
            pad_scale = float(rng.uniform(1.22, 1.58))

        crop_bgr, meta = extract_torpedo_roi(img, bbox, out_w=384, out_h=192, pad_scale=pad_scale)
        if self.augment and rng.random() < 0.70:
            sev = float(rng.uniform(0.45, 1.35))
            crop_bgr = degrade_underwater_image(crop_bgr, rng, severity=sev)

        uv_norm = full_uv_to_roi_norm(kpts_full, meta).astype(np.float32)
        in_roi = (uv_norm[:, 0] >= 0.01) & (uv_norm[:, 0] <= 0.99) & (uv_norm[:, 1] >= 0.01) & (uv_norm[:, 1] <= 0.99)
        vis_unoccluded = ((vflag == 2) & in_roi).astype(np.float32)
        vis_occluded = ((vflag == 1) & in_roi).astype(np.float32)

        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = ((rgb - mean) / std).transpose(2, 0, 1)

        return (
            torch.from_numpy(inp),
            torch.from_numpy(uv_norm),
            torch.from_numpy(vis_unoccluded),
            torch.from_numpy(vis_occluded),
            float(meta["span_w"]),
            float(meta["span_h"]),
        )


def dsnt_kl_heatmap_loss(
    prob: torch.Tensor,
    target_norm: torch.Tensor,
    vis: torch.Tensor,
    sigma_norm: float = 0.016,
) -> torch.Tensor:
    """Forward KL divergence KL(gt_gaussian || predicted_prob) on unoccluded keypoints (WP9.3)."""
    B, K, Hh, Wh = prob.shape
    gx = ((torch.arange(Wh, device=prob.device, dtype=prob.dtype) + 0.5) / float(Wh)).view(1, 1, 1, Wh)
    gy = ((torch.arange(Hh, device=prob.device, dtype=prob.dtype) + 0.5) / float(Hh)).view(1, 1, Hh, 1)
    tx = target_norm[:, :, 0].view(B, K, 1, 1)
    ty = target_norm[:, :, 1].view(B, K, 1, 1)

    d2 = ((gx - tx) ** 2 + (gy - ty) ** 2) / (2.0 * (sigma_norm ** 2))
    gt_unnorm = torch.exp(-d2)
    gt_prob = gt_unnorm / (gt_unnorm.sum(dim=(-2, -1), keepdim=True) + 1e-8)

    kl = (gt_prob * (torch.log(gt_prob + 1e-8) - torch.log(prob + 1e-8))).sum(dim=(-2, -1))
    return (kl * vis).sum() / (vis.sum() + 1e-6)


# Backwards-compatible alias for earlier scripts importing `dsnt_js_heatmap_loss` (WP9.3)
dsnt_js_heatmap_loss = dsnt_kl_heatmap_loss


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main() -> None:
    proj = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train Stage-2 T-RO ROI-Zoom DSNT Network")
    parser.add_argument("--data_root", type=str, default=str(proj / "datasets" / "remus_yolo_pose"))
    parser.add_argument("--out", type=str, default=str(proj / "weights" / "remus_tro_roi_dsnt_best.pt"))
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026, help="Global deterministic seed (WP9.8)")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet download for offline runs")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cv2.setNumThreads(0)
    ds_root = Path(args.data_root)
    out_ckpt = Path(args.out)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    use_amp = device.type == "cuda"

    t0 = time.time()
    train_ds = RemusROIPoseDataset(ds_root, "train", augment=True, base_seed=args.seed)
    val_ds = RemusROIPoseDataset(ds_root, "val", augment=False, base_seed=args.seed)
    print(
        f"[T-RO ROI-DSNT] Loaded {len(train_ds)} train & {len(val_ds)} val crops into RAM "
        f"({time.time()-t0:.1f}s | device={device} | seed={args.seed})",
        flush=True,
    )

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=0,
        pin_memory=use_amp,
        worker_init_fn=_seed_worker,
        generator=gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=0,
        pin_memory=use_amp,
        worker_init_fn=_seed_worker,
    )

    # Note: pretrained=True fetches torchvision ImageNet weights over the network unless cached.
    model = ROIZoomDSNTNet(num_keypoints=7, pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=1e-4)
    epochs = int(args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    best_val_px = 999.0
    for ep in range(1, epochs + 1):
        model.train()
        for inp, uv_gt, vis_ok, vis_occ, _, _ in train_loader:
            inp = inp.to(device, non_blocking=use_amp)
            uv_gt = uv_gt.to(device, non_blocking=use_amp)
            vis_ok = vis_ok.to(device, non_blocking=use_amp)
            vis_occ = vis_occ.to(device, non_blocking=use_amp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                uv_pred, std_uv_pred, prob, _ = model(inp)
                diff_xy = torch.abs(uv_pred - uv_gt)  # (B, K, 2)
                s_xy = torch.clamp(std_uv_pred, 0.004, 0.25)

                # Uncalibrated anisotropic per-axis spread objective (0.08*log(s) weight; see module docstring!)
                nll_xy = (diff_xy / s_xy + 0.08 * torch.log(s_xy)).sum(dim=-1) * vis_ok
                l1_norm = torch.linalg.norm(uv_pred - uv_gt, dim=-1) * vis_ok

                loss_coord = l1_norm.sum() / (vis_ok.sum() + 1e-6)
                loss_nll = nll_xy.sum() / (vis_ok.sum() + 1e-6)
                loss_hm = dsnt_kl_heatmap_loss(prob.float(), uv_gt.float(), vis_ok.float())

                # On occluded (v == 1) keypoints, encourage high spatial spread (>= 0.095) so they are downweighted/rejected!
                occ_spread_pen = (F.relu(0.095 - std_uv_pred.mean(dim=-1)) * vis_occ).sum() / (vis_occ.sum() + 1.0)
                loss = 2.2 * loss_coord + 0.30 * loss_nll + 0.20 * loss_hm + 0.25 * occ_spread_pen

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        if ep % 15 == 0 or ep == epochs:
            model.eval()
            px_errs = []
            with torch.no_grad():
                for inp, uv_gt, vis_ok, _, span_w, span_h in val_loader:
                    inp = inp.to(device)
                    uv_pred, _, _, _ = model(inp)
                    diff_norm = (uv_pred.cpu() - uv_gt).numpy()
                    dx_px = diff_norm[:, :, 0] * span_w.numpy()[:, None]
                    dy_px = diff_norm[:, :, 1] * span_h.numpy()[:, None]
                    err_px = np.hypot(dx_px, dy_px)
                    v_mask = vis_ok.numpy() > 0.5
                    px_errs.extend(err_px[v_mask].tolist())

            mean_val_px = float(np.mean(px_errs))
            med_val_px = float(np.median(px_errs))
            if mean_val_px < best_val_px:
                best_val_px = mean_val_px
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "val_gt_box_unoccluded_mean_px": best_val_px,
                        "val_gt_box_unoccluded_median_px": med_val_px,
                    },
                    out_ckpt,
                )
            print(
                f"  Epoch {ep:03d}/{epochs} | GT-Box Unoccluded Val Error: Mean = {mean_val_px:.2f} px, "
                f"Median = {med_val_px:.2f} px (Best = {best_val_px:.2f} px)",
                flush=True,
            )

    print(f"[PASS] Saved hardened T-RO ROI-Zoom DSNT checkpoint to {out_ckpt} (Total time: {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
