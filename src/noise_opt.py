"""Initial-noise optimisation (INO) with ADAMSPHERE + HOLDOUTTOPK (paper, Sec. 2.1, App. B).

Solves  min_z ||A(G(z)) - y||^2  on the fit subset (paper, Eq. 2), with z on the
sphere ||z|| = r, and returns G(z_t*) where t* is the latest iterate among the
K iterates with the lowest holdout MSE.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .adam_sphere import AdamSphere
from .holdout_topk import HoldoutTopK, masked_mse, split_observed


def run_ino(G, op, y: torch.Tensor, cfg: dict, task: str, generator: torch.Generator,
            num_iters: int | None = None, logger=None, log_every: int = 100):
    icfg = cfg["ino"]
    tcfg = icfg["tasks"][task]
    hcfg = icfg["holdout_topk"]
    acfg = icfg["adam_sphere"]
    n_iters = int(num_iters if num_iters is not None else icfg["num_iters"])
    device = y.device
    if abs(tcfg["fit_frac"] + tcfg["holdout_frac"] - 1.0) > 1e-9:
        raise ValueError("fit_frac + holdout_frac must be 1")

    # fit / holdout split of Omega (algorithm stream of the per-image seed)
    fit, ho = split_observed(op.observed, tcfg["holdout_frac"], generator, hcfg["split_granularity"])

    # z0 ~ N(0, I) (paper, Sec. 4.2: "randomly sampled initial noise")
    shape = (1, 3, cfg["data"]["image_size"], cfg["data"]["image_size"])
    z = torch.randn(shape, generator=generator).to(device).requires_grad_(True)
    radius = None if acfg["radius"] == "init_norm" else float(acfg["radius"])
    opt = AdamSphere([z], lr=tcfg["lr"], radius=radius, betas=acfg["betas"], eps=acfg["eps"],
                     retraction=acfg["retraction"])
    tracker = HoldoutTopK(hcfg["K"])
    fit_hist, ho_hist = np.zeros(n_iters + 1), np.zeros(n_iters + 1)
    t0 = time.time()

    def evaluate(t, x):
        pred = op(x)
        fit_loss = masked_mse(pred, y, fit).mean()
        with torch.no_grad():
            ho_loss = masked_mse(pred.detach(), y, ho).mean().item()
        fit_hist[t], ho_hist[t] = fit_loss.item(), ho_loss
        tracker.update(t, ho_loss, lambda: x.detach().clone())
        return fit_loss

    # iterate t = 0..n_iters-1: forward, record holdout score of z_t, then step to z_{t+1}
    for t in range(n_iters):
        x = G(z)
        loss = evaluate(t, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if logger is not None and (t % log_every == 0 or t == n_iters - 1):
            logger.info(f"  iter {t:4d} fit_mse={fit_hist[t]:.3e} ho_mse={ho_hist[t]:.3e} "
                        f"|z|={z.detach().norm():.2f} ({time.time() - t0:.0f}s)")
    with torch.no_grad():  # final iterate z_{n_iters}
        x_last = G(z)
        evaluate(n_iters, x_last)

    sel_it, sel_score, x_sel = tracker.select()
    info = {
        "selected_iter": sel_it,
        "selected_holdout_mse": sel_score,
        "topk_iters": tracker.topk_iterations(),
        "final_fit_mse": float(fit_hist[-1]),
        "final_holdout_mse": float(ho_hist[-1]),
        "n_fit": int(fit.sum().item()),
        "n_holdout": int(ho.sum().item()),
        "radius": float(opt.state[z]["radius"].flatten()[0]),
        "final_znorm": float(z.detach().norm()),
        "num_iters": n_iters,
        "seconds": time.time() - t0,
        "loss_curves": {"fit": fit_hist, "holdout": ho_hist},
    }
    return x_sel, x_last.detach(), info
