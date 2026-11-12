"""ADAMSPHERE: Adam constrained to the sphere ||z||_2 = r (paper, App. B).

Per iteration (paper, App. B, ADAMSPHERE paragraph):
  1. project the Euclidean gradient onto the tangent space at z:  g_T = g - (<g,z>/r^2) z
  2. Adam first/second-moment updates with g_T (bias-corrected)
  3. project the preconditioned direction d = m_hat / (sqrt(v_hat) + eps) back to the tangent space
  4. step along the tangent direction and retract to the sphere:
       "normalize": z <- r (z - lr d_T) / ||z - lr d_T||      (paper's default)
       "exp":       z <- Exp_z(-lr d_T) = z cos(lr||d_T||/r) - r d_T/||d_T|| sin(lr||d_T||/r)
The moments are kept in ambient coordinates and not transported between tangent
spaces (the paper does not mention transport; ASSUMPTION #5).
The sphere is taken over the whole tensor of each sample (dim = 3*256*256).
"""
from __future__ import annotations

import torch


def _bdot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample inner product, shape (B, 1, 1, ...)."""
    s = (a * b).flatten(1).sum(1)
    return s.view(-1, *([1] * (a.dim() - 1)))


def _bnorm(a: torch.Tensor) -> torch.Tensor:
    return _bdot(a, a).clamp_min(0).sqrt()


def tangent_project(v: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Project v onto the tangent space of the sphere through z (per sample)."""
    return v - _bdot(v, z) / _bdot(z, z) * z


class AdamSphere(torch.optim.Optimizer):
    def __init__(self, params, lr: float, radius=None, betas=(0.9, 0.999), eps: float = 1e-8,
                 retraction: str = "normalize"):
        if retraction not in ("normalize", "exp"):
            raise ValueError(retraction)
        defaults = dict(lr=lr, betas=tuple(betas), eps=eps, retraction=retraction, radius=radius)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                # r fixed, or ||z(0)|| at initialisation (paper, App. B)
                r = group["radius"]
                st["radius"] = _bnorm(p.detach()) if r is None else torch.full_like(_bnorm(p.detach()), float(r))
                with torch.no_grad():  # start exactly on the sphere
                    p.mul_(st["radius"] / _bnorm(p))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                r = st["radius"]
                if "step" not in st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                t = st["step"]
                g = tangent_project(p.grad, p)                       # (1)
                st["m"].mul_(b1).add_(g, alpha=1 - b1)                # (2)
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                m_hat = st["m"] / (1 - b1 ** t)
                v_hat = st["v"] / (1 - b2 ** t)
                d = m_hat / (v_hat.sqrt() + group["eps"])
                d = tangent_project(d, p)                             # (3)
                lr = group["lr"]
                if group["retraction"] == "normalize":                # (4)
                    znew = p - lr * d
                    p.copy_(r * znew / _bnorm(znew))
                else:
                    u = -d
                    un = _bnorm(u)
                    ang = lr * un / r
                    safe = un > 0
                    dirn = torch.where(safe, u / un.clamp_min(1e-30), torch.zeros_like(u))
                    p.copy_(p * torch.cos(ang) + r * dirn * torch.sin(ang))
                    p.mul_(r / _bnorm(p))  # guard against round-off drift
        return loss
