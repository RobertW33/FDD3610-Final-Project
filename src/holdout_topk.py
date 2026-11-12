"""HOLDOUTTOPK early stopping (paper, Sec. 2.1 and App. B).

* Randomly split the observed index set Omega into a fit subset (used in the loss)
  and a disjoint holdout subset (never used in gradient updates); fractions from
  paper Table 19.
* At every iteration t evaluate the holdout score (MSE on Omega_ho), keep the K
  iterates with the lowest scores, and return the *latest* iterate among those K.
"""
from __future__ import annotations

import torch


def split_observed(observed: torch.Tensor, holdout_frac: float, generator: torch.Generator,
                   granularity: str = "pixel"):
    """Split the {0,1} `observed` tensor (1, C, H, W) into disjoint fit / holdout masks.

    granularity="pixel": a spatial location goes to fit or holdout with all its channels
    (ASSUMPTION #7). Exactly round(holdout_frac * n_observed_units) units go to holdout.
    """
    obs = observed.detach().cpu()
    if granularity == "pixel":
        unit = obs.amax(dim=1, keepdim=True)          # (1,1,H,W)
    elif granularity == "entry":
        unit = obs
    else:
        raise ValueError(granularity)
    idx = unit.flatten().nonzero().squeeze(1)
    n_ho = int(round(holdout_frac * idx.numel()))
    perm = idx[torch.randperm(idx.numel(), generator=generator)]
    ho_unit = torch.zeros(unit.numel())
    ho_unit[perm[:n_ho]] = 1.0
    ho_unit = ho_unit.view_as(unit)
    if granularity == "pixel":
        ho_unit = ho_unit.expand_as(obs)
    holdout = (ho_unit * obs).to(observed.device)
    fit = (obs.to(observed.device) - holdout)
    return fit, holdout


def masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-sample mean squared error over entries where mask == 1."""
    se = ((pred - y) ** 2 * mask).flatten(1).sum(1)
    return se / mask.flatten(1).sum(1).clamp_min(1)


class HoldoutTopK:
    """Track the K lowest holdout scores; select the latest iterate among them."""

    def __init__(self, K: int):
        if K < 1:
            raise ValueError("K must be >= 1")
        self.K = K
        self.top = []  # list of (score, iteration, payload)

    def update(self, iteration: int, score: float, payload_fn):
        """Offer iterate `iteration` with holdout `score`. `payload_fn()` is called only if kept."""
        if len(self.top) < self.K or score < self.top[-1][0]:
            self.top.append((float(score), int(iteration), payload_fn()))
            self.top.sort(key=lambda e: (e[0], -e[1]))
            del self.top[self.K:]
            return True
        return False

    def select(self):
        """Return (iteration, score, payload) of the latest iterate within the top-K."""
        if not self.top:
            raise RuntimeError("no iterates recorded")
        s, it, payload = max(self.top, key=lambda e: e[1])
        return it, s, payload

    def topk_iterations(self):
        return sorted(e[1] for e in self.top)
