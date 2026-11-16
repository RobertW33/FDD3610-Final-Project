"""Pretrained DDPM checkpoints and the k-step DDIM generator G(z).

The DDIM update is written out from Song et al. (2021), Eq. (12) with eta = 0
(sigma_tau = 0), instead of using a library scheduler, so the timestep convention
is exactly the one recorded in ASSUMPTIONS.md #1.
"""
from __future__ import annotations

import torch
from diffusers import DDPMScheduler, UNet2DModel


class DiffusionPrior:
    """A pretrained epsilon-prediction UNet plus its training noise schedule."""

    def __init__(self, repo: str, revision: str, device="cuda"):
        self.repo, self.revision = repo, revision
        self.unet = UNet2DModel.from_pretrained(repo, revision=revision).to(device).eval()
        self.unet.requires_grad_(False)
        sched = DDPMScheduler.from_pretrained(repo, revision=revision)
        self.num_train_timesteps = sched.config.num_train_timesteps
        self.variance_type = sched.config.variance_type
        self.alphas_cumprod = sched.alphas_cumprod.to(device=device, dtype=torch.float32)
        self.device = device

    def eps(self, x: torch.Tensor, t: int) -> torch.Tensor:
        tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        return self.unet(x, tt).sample

    def abar(self, t: int) -> torch.Tensor:
        """alpha-bar at UNet index t; t = -1 means the clean end (alpha-bar = 1, DDIM's alpha_0)."""
        if t < 0:
            return torch.tensor(1.0, device=self.device)
        return self.alphas_cumprod[t]


def load_prior(name: str, ckpt_cfg: dict, device="cuda") -> DiffusionPrior:
    c = ckpt_cfg[name]
    return DiffusionPrior(c["repo"], c["revision"], device=device)


class DDIMGenerator(torch.nn.Module):
    """G(z): deterministic DDIM sampling over `timesteps` (descending UNet indices).

    x_{tau_S} = z; for each step: x0_hat = (x - sqrt(1-ab) eps) / sqrt(ab);
    x_prev = sqrt(ab_prev) x0_hat + sqrt(1 - ab_prev) eps (eta = 0).
    After the last listed timestep, ab_prev = 1 (DDIM's alpha_0 := 1), so the output is x0_hat.
    One UNet call per step (3 NFE for the 3-step prior, matching paper Table 17: 1000 iters = 3000 NFE).
    """

    def __init__(self, prior: DiffusionPrior, timesteps, eta: float = 0.0, clip_x0: bool = False):
        super().__init__()
        if eta != 0.0:
            raise ValueError("G(z) must be deterministic for initial-noise optimisation (eta = 0)")
        ts = list(timesteps)
        assert ts == sorted(ts, reverse=True), "timesteps must be descending"
        self.prior, self.timesteps, self.clip_x0 = prior, ts, clip_x0

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = z
        ts = self.timesteps
        for i, t in enumerate(ts):
            t_prev = ts[i + 1] if i + 1 < len(ts) else -1
            ab, ab_prev = self.prior.abar(t), self.prior.abar(t_prev)
            eps = self.prior.eps(x, t)
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
            if self.clip_x0:
                x0 = x0.clamp(-1, 1)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x
