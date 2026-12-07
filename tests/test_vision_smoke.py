"""Weight-free vision smoke test for ROIZoomDSNTNet forward contract."""

from __future__ import annotations

import pytest
from conftest import require_or_skip


@pytest.mark.vision
def test_roi_dsnt_net_forward_smoke() -> None:
    try:
        import torch
        from auv_tank_pose import ROIZoomDSNTNet
    except ModuleNotFoundError as exc:
        require_or_skip("vision", False, f"Optional vision dependency missing: {exc.name}")
        return

    torch.manual_seed(0)
    net = ROIZoomDSNTNet(num_keypoints=7, pretrained=False)
    net.eval()
    x = torch.randn(1, 3, 192, 384)
    with torch.no_grad():
        out = net(x)
    assert len(out) == 4
    uv_norm, std_uv_norm, prob, peak_prob = out
    assert tuple(uv_norm.shape) == (1, 7, 2)
    assert tuple(std_uv_norm.shape) == (1, 7, 2)
    assert tuple(prob.shape) == (1, 7, 96, 192)
    assert tuple(peak_prob.shape) == (1, 7)
    for tensor in out:
        assert torch.all(torch.isfinite(tensor))
    assert torch.all(std_uv_norm > 0.0)
    assert torch.all((peak_prob > 0.0) & (peak_prob <= 1.0))
