"""Forward operators A and noisy measurements y = A(x) + eps.

Images are tensors of shape (B, 3, H, W) in [-1, 1] (paper, Sec. 3).
Each operator also exposes `observed`, a {0,1} tensor in measurement space marking
the entries that are actually observed (the index set Omega of App. B); it is used
for the loss, for the HOLDOUTTOPK fit/holdout split and for DPS residuals.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class RandomInpainting:
    """Remove a random `missing_ratio` fraction of pixels (paper, App. C.12, Table 18).

    granularity="pixel": a removed pixel loses all three channels (ASSUMPTION #9).
    The measurement keeps image shape; missing entries are zero.
    """

    name = "inpainting"

    def __init__(self, image_shape, missing_ratio: float, generator: torch.Generator,
                 granularity: str = "pixel", device="cpu"):
        c, h, w = image_shape
        if granularity == "pixel":
            n = h * w
            n_missing = int(round(missing_ratio * n))
            perm = torch.randperm(n, generator=generator)
            keep = torch.ones(n)
            keep[perm[:n_missing]] = 0.0
            mask = keep.view(1, 1, h, w).expand(1, c, h, w).clone()
        elif granularity == "entry":
            n = c * h * w
            n_missing = int(round(missing_ratio * n))
            perm = torch.randperm(n, generator=generator)
            keep = torch.ones(n)
            keep[perm[:n_missing]] = 0.0
            mask = keep.view(1, c, h, w)
        else:
            raise ValueError(f"unknown granularity {granularity!r}")
        self.mask = mask.to(device)
        self.observed = self.mask
        self.granularity = granularity

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mask

    def measurement_shape(self, image_shape):
        return (1, *image_shape)


class AvgPoolSR:
    """k x k block averaging (paper, Sec. 3.2: rows of A have k nonzeros of weight 1/k,
    disjoint supports). factor=4 -> 16-pixel blocks, 256x256 -> 64x64. ASSUMPTION #10."""

    name = "sr4"

    def __init__(self, image_shape, factor: int, device="cpu"):
        c, h, w = image_shape
        assert h % factor == 0 and w % factor == 0
        self.factor = factor
        self.observed = torch.ones(1, c, h // factor, w // factor, device=device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, kernel_size=self.factor, stride=self.factor)

    def measurement_shape(self, image_shape):
        c, h, w = image_shape
        return (1, c, h // self.factor, w // self.factor)

    def upsample_for_display(self, y: torch.Tensor) -> torch.Tensor:
        return F.interpolate(y, scale_factor=self.factor, mode="nearest")


def build_operator(task: str, mcfg: dict, image_shape, generator: torch.Generator, device="cpu"):
    if task == "inpainting":
        t = mcfg["inpainting"]
        return RandomInpainting(image_shape, t["missing_ratio"], generator,
                                granularity=t["mask_granularity"], device=device)
    if task == "sr4":
        t = mcfg["sr4"]
        if t["kernel"] != "avgpool":
            raise ValueError("only the avgpool SR kernel (paper Sec. 3.2) is implemented")
        return AvgPoolSR(image_shape, t["factor"], device=device)
    raise ValueError(f"unknown task {task!r}")


def measure(op, x: torch.Tensor, sigma: float, generator: torch.Generator) -> torch.Tensor:
    """y = A(x) + eps, eps ~ N(0, sigma^2 I) on the observed entries only."""
    ax = op(x)
    noise = torch.randn(ax.shape, generator=generator).to(ax.device) * sigma
    return ax + noise * op.observed
