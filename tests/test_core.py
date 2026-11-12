"""Unit tests: operators, ADAMSPHERE, HOLDOUTTOPK, metrics, DDIM generator, DPS chain (CPU-only, no checkpoints)."""
import math

import numpy as np
import pytest
import torch

from src.adam_sphere import AdamSphere, tangent_project
from src.dps import dps_timesteps
from src.holdout_topk import HoldoutTopK, masked_mse, split_observed
from src.metrics import psnr, ssim, to_uint8
from src.operators import AvgPoolSR, RandomInpainting, measure
from src.priors import DDIMGenerator
from src.utils import image_seed, load_config

SHAPE = (3, 64, 64)


def gen(s=0):
    g = torch.Generator()
    g.manual_seed(s)
    return g


# ------------------------------------------------------------------ operators
def test_inpainting_mask_ratio_and_shape():
    op = RandomInpainting(SHAPE, 0.7, gen(), granularity="pixel")
    x = torch.rand(1, *SHAPE) * 2 - 1
    y = op(x)
    assert y.shape == x.shape
    m = op.mask[0]
    assert torch.all(m[0] == m[1]) and torch.all(m[1] == m[2])  # whole pixels removed
    assert abs((1 - m[0].mean().item()) - 0.7) < 1.0 / (64 * 64)
    assert torch.all(y[op.mask == 0] == 0)


def test_inpainting_mask_deterministic():
    a = RandomInpainting(SHAPE, 0.7, gen(5)).mask
    b = RandomInpainting(SHAPE, 0.7, gen(5)).mask
    c = RandomInpainting(SHAPE, 0.7, gen(6)).mask
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_sr_avgpool_shape_and_values():
    op = AvgPoolSR((3, 256, 256), 4)
    x = torch.rand(1, 3, 256, 256)
    y = op(x)
    assert y.shape == (1, 3, 64, 64)
    assert torch.allclose(y[0, 1, 2, 3], x[0, 1, 8:12, 12:16].mean())
    # A A^T = (1/k) I with k = 16 (paper Sec. 3.2): ||A^T e||^2 = 1/16 for a unit vector e
    e = torch.zeros(1, 3, 64, 64, requires_grad=False)
    e[0, 0, 0, 0] = 1
    xg = torch.zeros(1, 3, 256, 256, requires_grad=True)
    (op(xg) * e).sum().backward()
    assert math.isclose((xg.grad ** 2).sum().item(), 1 / 16, rel_tol=1e-6)


@pytest.mark.parametrize("task", ["inpainting", "sr"])
def test_measurement_noise_level(task):
    shape = (3, 256, 256)
    op = RandomInpainting(shape, 0.7, gen()) if task == "inpainting" else AvgPoolSR(shape, 4)
    x = torch.rand(1, *shape) * 2 - 1
    y = measure(op, x, 0.01, gen(1))
    r = (y - op(x))
    obs = op.observed.bool()
    assert torch.all(r[~obs] == 0)                       # no noise on removed pixels
    assert abs(r[obs].std().item() - 0.01) < 5e-4
    assert abs(r[obs].mean().item()) < 5e-4


# ------------------------------------------------------------------ ADAMSPHERE
def test_tangent_projection_orthogonal_and_idempotent():
    z = torch.randn(2, 3, 8, 8)
    v = torch.randn(2, 3, 8, 8)
    p = tangent_project(v, z)
    dots = (p * z).flatten(1).sum(1)
    assert torch.allclose(dots, torch.zeros(2), atol=1e-4)
    assert torch.allclose(tangent_project(p, z), p, atol=1e-5)
    # tangent vectors are unchanged, radial vectors are removed
    assert torch.allclose(tangent_project(3 * z, z), torch.zeros_like(z), atol=1e-4)


@pytest.mark.parametrize("retraction", ["normalize", "exp"])
def test_adam_sphere_stays_on_sphere(retraction):
    torch.manual_seed(0)
    z = torch.randn(1, 3, 16, 16, requires_grad=True)
    r0 = z.detach().norm().item()
    target = torch.randn(1, 3, 16, 16) * 5
    opt = AdamSphere([z], lr=0.05, retraction=retraction)
    losses = []
    for _ in range(200):
        loss = ((z - target) ** 2).mean()
        losses.append(loss.item())
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert math.isclose(z.detach().norm().item(), r0, rel_tol=1e-5)
    assert losses[-1] < losses[0]
    # converges to the closest point on the sphere: r0 * target / ||target||
    best = r0 * target / target.norm()
    assert torch.allclose(z.detach(), best, atol=0.05 * r0 / math.sqrt(z.numel()) * 10)


def test_adam_sphere_fixed_radius():
    z = torch.randn(1, 3, 8, 8, requires_grad=True)
    opt = AdamSphere([z], lr=0.01, radius=7.0)
    assert math.isclose(z.detach().norm().item(), 7.0, rel_tol=1e-6)
    (z.sum()).backward()
    opt.step()
    assert math.isclose(z.detach().norm().item(), 7.0, rel_tol=1e-6)


def test_adam_sphere_radial_gradient_is_ignored():
    z = torch.randn(1, 3, 8, 8, requires_grad=True)
    z0 = z.detach().clone()
    opt = AdamSphere([z], lr=0.1)
    z.grad = 2.0 * z.detach().clone()   # purely radial gradient
    opt.step()
    assert torch.allclose(z.detach(), z0, atol=1e-5)


# ------------------------------------------------------------------ HOLDOUTTOPK
@pytest.mark.parametrize("frac", [0.1, 0.05])
def test_split_disjoint_and_covering(frac):
    op = RandomInpainting(SHAPE, 0.7, gen())
    fit, ho = split_observed(op.observed, frac, gen(3), "pixel")
    assert torch.all(fit * ho == 0)                       # disjoint
    assert torch.equal(fit + ho, op.observed)             # cover Omega exactly
    n_obs_px = op.observed[0, 0].sum().item()
    assert ho[0, 0].sum().item() == round(frac * n_obs_px)
    assert torch.all(ho[0, 0] == ho[0, 1])                # whole pixels


def test_split_sr():
    op = AvgPoolSR((3, 256, 256), 4)
    fit, ho = split_observed(op.observed, 0.05, gen(), "pixel")
    assert torch.all(fit * ho == 0) and torch.equal(fit + ho, op.observed)
    assert ho[0, 0].sum().item() == round(0.05 * 64 * 64)


def test_masked_mse():
    a, b = torch.zeros(1, 1, 2, 2), torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    m = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    assert masked_mse(a, b, m).item() == pytest.approx((1 + 16) / 2)


def test_holdout_topk_selects_latest_among_best_k():
    scores = [5.0, 3.0, 1.0, 2.0, 1.5, 4.0, 1.2, 6.0, 7.0]
    tr = HoldoutTopK(3)
    for t, s in enumerate(scores):
        tr.update(t, s, lambda t=t: f"x{t}")
    # best 3: t=2 (1.0), t=6 (1.2), t=4 (1.5) -> latest is t=6
    assert tr.topk_iterations() == [2, 4, 6]
    it, s, payload = tr.select()
    assert (it, s, payload) == (6, 1.2, "x6")


def test_holdout_top1_is_argmin():
    rng = np.random.default_rng(0)
    scores = rng.random(200)
    tr = HoldoutTopK(1)
    for t, s in enumerate(scores):
        tr.update(t, s, lambda: None)
    assert tr.select()[0] == int(np.argmin(scores))


def test_holdout_payload_only_built_when_kept():
    calls = []
    tr = HoldoutTopK(1)
    tr.update(0, 1.0, lambda: calls.append(0))
    tr.update(1, 2.0, lambda: calls.append(1))
    assert calls == [0]


# ------------------------------------------------------------------ metrics
def test_psnr_known_value():
    a = torch.zeros(1, 3, 8, 8)              # 0.5 in [0,1]
    b = torch.full((1, 3, 8, 8), 0.2)        # 0.6 in [0,1]
    assert psnr(a, b, quantize=False) == pytest.approx(20.0, abs=1e-4)
    assert psnr(a, a) == float("inf")


def test_ssim_identity_and_drop():
    x = torch.rand(1, 3, 64, 64) * 2 - 1
    assert ssim(x, x) == pytest.approx(1.0)
    noisy = (x + 0.3 * torch.randn_like(x)).clamp(-1, 1)
    assert ssim(noisy, x) < 0.9


def test_to_uint8_range():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]).view(1, 1, 1, 5).expand(1, 3, 1, 5)
    u = to_uint8(x)
    assert u[0, :, 0].tolist() == [0, 0, 128, 255, 255]


# ------------------------------------------------------------------ priors / DPS schedule
class _FakePrior:
    def __init__(self):
        betas = torch.linspace(1e-4, 0.02, 1000)
        self.alphas_cumprod = torch.cumprod(1 - betas, 0)
        self.num_train_timesteps = 1000
        self.device = "cpu"
        self.calls = []

    def abar(self, t):
        return torch.tensor(1.0) if t < 0 else self.alphas_cumprod[t]

    def eps(self, x, t):
        self.calls.append(t)
        return 0.5 * x


def test_ddim_generator_steps_and_determinism():
    p = _FakePrior()
    G = DDIMGenerator(p, [999, 665, 332])
    z = torch.randn(1, 3, 8, 8)
    out1 = G(z)
    assert p.calls == [999, 665, 332]                  # 3 NFE
    out2 = G(z)
    assert torch.equal(out1, out2)                     # deterministic
    # gradient flows to z
    zz = z.clone().requires_grad_(True)
    G(zz).sum().backward()
    assert zz.grad is not None and torch.isfinite(zz.grad).all()


def test_ddim_last_step_returns_x0():
    p = _FakePrior()
    G = DDIMGenerator(p, [500])
    z = torch.randn(1, 3, 4, 4)
    ab = p.alphas_cumprod[500]
    expected = (z - (1 - ab).sqrt() * 0.5 * z) / ab.sqrt()
    assert torch.allclose(G(z), expected, atol=1e-6)


def test_dps_timesteps():
    assert dps_timesteps(1000, 1000) == list(range(999, -1, -1))
    ts = dps_timesteps(1000, 10)
    assert ts[0] == 999 and ts[-1] == 0 and len(ts) == 10


def test_config_default_values_match_paper():
    cfg = load_config()
    assert cfg["ino"]["tasks"]["inpainting"] == {"lr": 0.02, "fit_frac": 0.90, "holdout_frac": 0.10}
    assert cfg["ino"]["tasks"]["sr4"] == {"lr": 0.01, "fit_frac": 0.95, "holdout_frac": 0.05}
    assert cfg["ino"]["num_iters"] == 1000 and cfg["dps"]["num_steps"] == 1000
    assert cfg["ddim"]["num_steps"] == len(cfg["ddim"]["timesteps"]) == 3
    assert cfg["measurement"]["sigma"] == 0.01
    assert cfg["measurement"]["inpainting"]["missing_ratio"] == 0.7


def test_image_seed_streams():
    assert image_seed(0, 3, "measurement") == image_seed(0, 3, "measurement")
    assert image_seed(0, 3, "measurement") != image_seed(0, 3, "algorithm")
    assert image_seed(0, 3, "algorithm") != image_seed(1, 3, "algorithm")
