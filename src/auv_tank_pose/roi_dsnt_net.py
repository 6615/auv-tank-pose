"""Stage 2: High-Resolution ResNet34-FPN Spatial-Softmax (DSNT) + Anisotropic Spread Network."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ROIZoomDSNTNet(nn.Module):
    """
    High-Resolution Stride-2 FPN Keypoint & Anisotropic Spread Network (384x192 -> 192x96 heatmap).
    Outputs:
      - uv_norm: (B, K, 2) sub-pixel coordinates in [0, 1]^2
      - std_uv_norm: (B, K, 2) separate horizontal & vertical spatial spread (relative weight proxy;
                     not calibrated probabilistic uncertainty!)
      - prob: (B, K, 96, 192) spatial probability distribution
      - peak_prob: (B, K) maximum cell probability (sharpness / presence evidence)
    """

    def __init__(self, num_keypoints: int = 7, pretrained: bool = True, temperature: float = 16.0) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints
        self.temperature = temperature

        weights = tvm.ResNet34_Weights.DEFAULT if pretrained else None
        backbone = tvm.resnet34(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.up3 = _UpBlock(512, 256, 192)
        self.up2 = _UpBlock(192, 128, 128)
        self.up1 = _UpBlock(128, 64, 96)
        self.up0 = _UpBlock(96, 64, 64)

        self.head = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, num_keypoints, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s2 = self.stem(x)
        s4 = self.layer1(self.pool(s2))
        s8 = self.layer2(s4)
        s16 = self.layer3(s8)
        s32 = self.layer4(s16)

        d16 = self.up3(s32, s16)
        d8 = self.up2(d16, s8)
        d4 = self.up1(d8, s4)
        d2 = self.up0(d4, s2)

        logits = self.head(d2)
        B, K, Hh, Wh = logits.shape
        prob = F.softmax((logits * self.temperature).view(B, K, -1), dim=-1).view(B, K, Hh, Wh)
        peak_prob = prob.amax(dim=(-2, -1))  # (B, K)

        gx = (torch.arange(Wh, device=x.device, dtype=x.dtype) + 0.5) / float(Wh)
        gy = (torch.arange(Hh, device=x.device, dtype=x.dtype) + 0.5) / float(Hh)

        px = prob.sum(dim=2)
        py = prob.sum(dim=3)

        exp_x = (px * gx.view(1, 1, Wh)).sum(dim=-1)
        exp_y = (py * gy.view(1, 1, Hh)).sum(dim=-1)
        uv_norm = torch.stack([exp_x, exp_y], dim=-1)

        var_x = (px * ((gx.view(1, 1, Wh) - exp_x.unsqueeze(-1)) ** 2)).sum(dim=-1)
        var_y = (py * ((gy.view(1, 1, Hh) - exp_y.unsqueeze(-1)) ** 2)).sum(dim=-1)
        std_uv_norm = torch.stack([torch.sqrt(var_x + 1e-6), torch.sqrt(var_y + 1e-6)], dim=-1)

        return uv_norm, std_uv_norm, prob, peak_prob
