"""PSNR, SSIM and LPIPS (AlexNet and VGG) used by every method.

Value ranges (ASSUMPTION #15):
  * inputs are images in [-1, 1], shape (1, 3, H, W) or (3, H, W);
  * both images are clipped to [-1, 1] and, if quantize=True, rounded to uint8
    (the PNG that is saved), so metrics can be recomputed from saved files;
  * PSNR and SSIM are computed on [0, 1] (data_range = 1);
  * SSIM: Gaussian window sigma = 1.5 (11x11), population covariance, averaged
    over RGB channels (Wang et al., 2004 settings via scikit-image);
  * LPIPS (Zhang et al., 2018, lpips v0.1 linear heads) on [-1, 1].
"""
from __future__ import annotations

import numpy as np
import torch
from skimage.metrics import structural_similarity

_LPIPS = {}


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[-1,1] tensor (1,3,H,W)/(3,H,W) -> uint8 HWC array."""
    x = x.detach().float().cpu()
    if x.dim() == 4:
        x = x[0]
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return x.permute(1, 2, 0).numpy()


def _prep01(x, quantize: bool) -> np.ndarray:
    """Return float64 HWC in [0,1]."""
    if isinstance(x, np.ndarray) and x.dtype == np.uint8:
        return x.astype(np.float64) / 255.0
    if quantize:
        return to_uint8(x).astype(np.float64) / 255.0
    x = x.detach().float().cpu()
    if x.dim() == 4:
        x = x[0]
    return ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy().astype(np.float64)


def psnr(x, ref, quantize: bool = True) -> float:
    a, b = _prep01(x, quantize), _prep01(ref, quantize)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


def ssim(x, ref, quantize: bool = True, gaussian_weights=True, sigma=1.5, win_size=11,
         use_sample_covariance=False) -> float:
    a, b = _prep01(x, quantize), _prep01(ref, quantize)
    kw = dict(data_range=1.0, channel_axis=2, gaussian_weights=gaussian_weights,
              use_sample_covariance=use_sample_covariance)
    if gaussian_weights:
        kw["sigma"] = sigma
    else:
        kw["win_size"] = win_size
    return float(structural_similarity(a, b, **kw))


def _lpips_model(net: str, device):
    key = (net, str(device))
    if key not in _LPIPS:
        import lpips

        m = lpips.LPIPS(net=net, version="0.1", verbose=False).to(device).eval()
        m.requires_grad_(False)
        _LPIPS[key] = m
    return _LPIPS[key]


def _to_m11(x, quantize: bool, device) -> torch.Tensor:
    a = _prep01(x, quantize)
    return torch.from_numpy(a).permute(2, 0, 1)[None].float().to(device) * 2 - 1


@torch.no_grad()
def lpips_dist(x, ref, net: str = "alex", quantize: bool = True, device="cuda") -> float:
    m = _lpips_model(net, device)
    return float(m(_to_m11(x, quantize, device), _to_m11(ref, quantize, device)).item())


def all_metrics(x, ref, mcfg: dict | None = None, device="cuda") -> dict:
    mcfg = mcfg or {}
    q = mcfg.get("quantize_uint8", True)
    s = mcfg.get("ssim", {})
    return {
        "psnr": psnr(x, ref, q),
        "ssim": ssim(x, ref, q, **s),
        "lpips_alex": lpips_dist(x, ref, "alex", q, device),
        "lpips_vgg": lpips_dist(x, ref, "vgg", q, device),
    }
