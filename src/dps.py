"""Diffusion Posterior Sampling (Chung et al., ICLR 2023), Algorithm 1 (Gaussian noise).

  x_N ~ N(0, I)
  for i = N-1 .. 0:
      x0_hat  = (x_i - sqrt(1-ab_i) eps(x_i, i)) / sqrt(ab_i)
      x'_{i-1} = sqrt(a_i)(1-ab_{i-1})/(1-ab_i) x_i + sqrt(ab_{i-1}) b_i/(1-ab_i) x0_hat + sigma~_i z
      x_{i-1} = x'_{i-1} - zeta_i grad_{x_i} ||y - A(x0_hat)||_2^2,  zeta_i = zeta' / ||y - A(x0_hat)||
  return x0_hat

With num_steps < 1000 (smoke tests only) the chain runs on evenly spaced timesteps
and a_i, b_i are the effective values between consecutive kept timesteps; with
num_steps = 1000 this is exactly the DDPM ancestral chain.
"""
from __future__ import annotations

import time

import numpy as np
import torch


def dps_timesteps(num_train: int, num_steps: int):
    if num_steps == num_train:
        return list(range(num_train - 1, -1, -1))
    ts = np.linspace(0, num_train - 1, num_steps).round().astype(int)
    return sorted(set(ts.tolist()), reverse=True)


def run_dps(prior, op, y: torch.Tensor, cfg: dict, task: str, generator: torch.Generator,
            num_steps: int | None = None, logger=None, log_every: int = 100):
    dcfg = cfg["dps"]
    n_steps = int(num_steps if num_steps is not None else dcfg["num_steps"])
    zeta_prime = float(dcfg["zeta_prime"][task])
    if dcfg["variance"] != "fixed_small":
        raise ValueError("only fixed_small (posterior variance beta~) is implemented")
    device = y.device
    obs = op.observed
    size = cfg["data"]["image_size"]
    ts = dps_timesteps(prior.num_train_timesteps, n_steps)
    x = torch.randn((1, 3, size, size), generator=generator).to(device)
    t0 = time.time()
    x0 = None
    for k, t in enumerate(ts):
        t_prev = ts[k + 1] if k + 1 < len(ts) else -1
        ab, ab_prev = prior.abar(t), prior.abar(t_prev)
        alpha = ab / ab_prev
        beta = 1 - alpha
        x = x.detach().requires_grad_(True)
        eps = prior.eps(x, t)
        x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt()
        x0_mean = x0.clamp(-1, 1) if dcfg["clip_x0_in_mean"] else x0
        mean = (alpha.sqrt() * (1 - ab_prev) / (1 - ab)) * x + (ab_prev.sqrt() * beta / (1 - ab)) * x0_mean
        if t_prev >= 0:
            var = (1 - ab_prev) / (1 - ab) * beta
            noise = torch.randn(x.shape, generator=generator).to(device)
            x_prime = mean + var.sqrt() * noise
        else:
            x_prime = mean
        resid = (y - op(x0)) * obs
        sq = (resid ** 2).sum()
        grad = torch.autograd.grad(sq, x)[0]
        norm = sq.detach().sqrt()
        zeta = zeta_prime / norm.clamp_min(1e-12)
        x = (x_prime - zeta * grad).detach()
        if logger is not None and (k % log_every == 0 or k == len(ts) - 1):
            logger.info(f"  step {k:4d} t={t:4d} ||y-A(x0)||={norm.item():.3e} ({time.time() - t0:.0f}s)")
    info = {"num_steps": len(ts), "zeta_prime": zeta_prime, "final_resid_norm": float(norm),
            "seconds": time.time() - t0}
    return x0.detach(), info
