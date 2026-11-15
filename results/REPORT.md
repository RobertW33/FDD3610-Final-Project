# Reproduction report: Table 3 of "Weak Diffusion Priors Can Still Achieve Strong Inverse-Problem Performance"

Paper: Jia, Yuan, Liu, Shen, Wang, arXiv:2601.22443v2. All code was written from the paper (for its own contributions) and the prior-work papers (for DDIM, DPS and LPIPS), following [CLAUDE.md](../CLAUDE.md). Every setting the paper does not fix is listed in [ASSUMPTIONS.md](../ASSUMPTIONS.md) and referred to below as #N.

**Files:**
- `table3_reproduced.{md,tex}`: our Table 3, mean ± SD over the 100 images (seed 0).
- `table3_reported_vs_reproduced.{md,tex}`: reported, reproduced and delta rows for every cell.
- `table3_reported.yaml`: the paper's numbers, transcribed from page 9.
- `per_image_metrics.csv`: every image, cell and seed.
- `table3_lpips_vgg.md`, `seed_variability.md`, `ino_last_iterate.md`, `compute.md`.

**Timing of the comparison.** CLAUDE.md asks for the comparison with Table 3 only at step 10, after aggregation. While the grid was still running (after 12 of the 24 seed-0 cells), the human asked for an early comparison, and one was made. Nothing was changed because of it: the configuration, code and remaining runs stayed exactly as they were. Before that, the Table 3 numbers had been seen once while reading the paper (disclosure in ASSUMPTIONS.md). No value was tuned at any point.

## 1. Summary

| Our method, PSNR delta (reproduced − reported) | CelebA-HQ | Bedroom | Church |
|---|---|---|---|
| Inpainting (CelebA / Bedroom / Church prior) | −4.28 / −3.91 / −3.88 | −0.10 / +0.10 / +0.01 | +0.01 / 0.00 / −0.47 |
| 4× SR (CelebA / Bedroom / Church prior) | −2.76 / −2.64 / −2.54 | −0.87 / −0.93 / −1.04 | −0.51 / −0.47 / −0.54 |

| DPS, PSNR delta | CelebA-HQ | Bedroom | Church |
|---|---|---|---|
| Inpainting | −2.59 | +1.70 | +0.25 |
| 4× SR | +1.18 | +2.39 | +1.46 |

- **Our method, inpainting on LSUN:** reproduced almost exactly. Five of the six cells are within 0.1 dB, and SSIM is within 0.01.
- **Our method, SR on LSUN:** 0.5–1.0 dB below the paper.
- **All CelebA-HQ cells:** far below the paper for every prior: about −4 dB for inpainting and −2.6 dB for SR. DPS is also low on CelebA inpainting (−2.6 dB).
- **DPS:** our DPS baseline is stronger than the paper's on 5 of 6 cells (+0.25 to +2.39 dB), and its LPIPS is much lower everywhere.

## 2. Which qualitative claims hold

| Claim (paper, Sec. 4.1) | Holds here? | Evidence (seed 0, 100 images) |
|---|---|---|
| The in-domain prior is best on each target | **Yes, 6/6** | On PSNR, the in-domain prior wins every (task, target) pair, by 0.16–0.81 dB over the second-best prior. |
| The domain-mismatch effect is modest, and smaller when the domains are visually closer (Bedroom ≈ Church, CelebA further away) | **Yes** | On every LSUN target, the CelebA prior is the worst of the three. It is 0.22–1.30 dB below the in-domain prior, while the two LSUN priors are within 0.16–0.40 dB of each other. On CelebA, the two LSUN priors are within 0.14 dB of each other and 0.65–0.95 dB below the CelebA prior. |
| The weak prior beats DPS (in-domain, 1000 steps) | **Partly: on PSNR, mostly yes; on LPIPS, no** | Paired per-image PSNR differences (ours in-domain − DPS, with 95% CI): inpainting +0.11 [+0.05, +0.17], −0.69 [−0.85, −0.53], +0.06 [−0.07, +0.18]; SR +0.51 [+0.44, +0.57], +0.32 [+0.19, +0.44], +0.80 [+0.69, +0.92] (CelebA, Bedroom, Church). Ours is clearly better on all SR targets, roughly tied on CelebA and Church inpainting, and worse on Bedroom inpainting. On LPIPS, our DPS is better in every cell (by 0.07–0.14), whereas in the paper ours is often better. |
| Gains of ours over DPS are large on SR (e.g. +4.45 dB on CelebA in the paper) | **No: much smaller** | +0.51 dB here. Most of the difference comes from our DPS scoring 1.2–2.4 dB *higher* than reported on SR, rather than from our method. |

## 3. Cells that differ by more than about 0.5 dB PSNR, and likely causes

**(a) All CelebA-HQ cells: 8 cells, −2.5 to −4.3 dB (our method), and DPS inpainting −2.6 dB.**
- The deficit is nearly the same for all three priors, and it also hits DPS inpainting. So it is tied to the target images, not to the method.
- Meanwhile, the identical code reproduces the LSUN inpainting cells to within 0.1 dB.
- **Most likely cause: the CelebA-HQ test images (#11, #12).** The paper does not say which CelebA-HQ copy, split or 256×256 downsampling it used.
  - Our images are the 2000-image validation split of `korexyz/celeba-hq-256x256`. They are lossless PNGs, so JPEG artefacts are ruled out.
  - A smoother downsampling, or a different pool of images, can shift PSNR by several dB.
  - So can test faces the checkpoint was trained on (#11 caveat). The CelebA-HQ checkpoint was presumably trained on all of CelebA-HQ, and a memorised face would be reconstructed much better.
- This cannot be resolved from the paper.

**(b) SR on LSUN: our method, −0.47 to −1.04 dB, 6 cells (Bedroom about −0.9 dB, Church about −0.5 dB).** Inpainting on the same images matches, so the cause is specific to SR.
- **SR operator (#10).** We used 4×4 average pooling, following Sec. 3.2. The paper's own SR experiments may have used a different implementation, such as a bicubic, antialiased or differently aligned downsampler.
- **3-step DDIM timesteps (#1).** These were inferred from Fig. 1. SR depends more on the prior than 70% inpainting does, so a different grid would show up more there.
- **Learning rate and holdout split.** We used the paper's values (lr 0.01, 95/5) exactly, so these are not the cause.

**(c) DPS: +1.2 to +2.4 dB on SR and Bedroom inpainting; −2.6 dB on CelebA inpainting (see a).** Our DPS has much lower LPIPS than reported everywhere (by 0.08–0.25).
- **DPS configuration (#13).** "Default configs" could mean the DPS repository's configs, which we were not allowed to read. Those may differ from the DPS paper's App. D.1 values that we used: ζ′ = 1.0, σ = 0.01 noise, our operators.
- For example, if the authors ran DPS with its default σ = 0.05 noise, or with a bicubic SR operator, then DPS would score lower on our metrics. This is speculation; the paper does not say.
- The *direction* of the deviation (our DPS is stronger) is why the "ours beats DPS" claim is weaker here.

**(d) Church inpainting, Church prior: −0.47 dB.** This is just under the threshold. The paper's ablation (Table 5, column D) reports 24.84 dB for the same setting, which is closer to our 24.46 dB. That points to image selection (#11) and ordinary sampling spread, about ±0.3 dB standard error for 100 Church images.

**LPIPS.** For our method on LSUN, our **VGG** LPIPS is much closer to the paper's numbers than our AlexNet LPIPS. Bedroom inpainting with VGG: 0.270 / 0.201 / 0.214 vs reported 0.27 / 0.20 / 0.21. Mean absolute gap to the reported LPIPS over all 8 rows: on Bedroom, VGG 0.048 vs AlexNet 0.104; on Church, 0.051 vs 0.069. On CelebA-HQ, where the data differ anyway (see a), AlexNet is closer (0.036 vs 0.077). This suggests the paper used the VGG backbone (#15). The main table keeps AlexNet as declared in advance, and `table3_lpips_vgg.md` has the VGG version.

## 4. Information missing from the paper, ranked by likely impact

1. **Test-image source and preprocessing for CelebA-HQ (#11, #12).** This probably accounts for the largest deviation, 2.5–4.3 dB on 8 cells.
2. **DPS settings behind "default configs" (#13):** ζ, noise level and operators. They move the DPS row by 1–2.4 dB and decide whether the method beats DPS.
3. **The 3-step DDIM timestep grid (#1).** It defines the prior. It was inferred from Fig. 1, and it is a plausible part of the SR gap. Not tested, since tuning was not allowed.
4. **The SR downsampling implementation (#10).** It is described as block averaging but not specified further. It is the other plausible part of the SR gap.
5. **LPIPS backbone (#15).** It changes every LPIPS number by 0.05–0.1. The evidence points to VGG.
6. **K in HOLDOUTTOPK (#6).**
   - Table 19's "k" column lists splits, not K, so K = 10 was chosen.
   - Selection vs final iterate changes PSNR by at most 0.26 dB, so the PSNR impact of K is small.
   - It strongly affects LPIPS. The selected iterate is often early (mean iteration 340–890) and smoother: LPIPS 0.21 vs 0.11 for Church inpainting with the Church prior (`ino_last_iterate.md`).
7. **The scale of σ (#8)** and **the details of the inpainting mask (#9)**: probably small.

## 5. Variability

- **Across seeds** (3 seeds on 20 images per cell; `seed_variability.md`): the SD of the cell mean PSNR across seeds is 0.01–0.11 dB. That is negligible next to the deltas above.
- **Across images:** the SD is 2–4.7 dB. The standard error of a 100-image mean is about 0.2–0.5 dB, so deltas below about 0.5 dB are within what a different random selection of test images could produce.

## 6. Compute

- **Grid:** 185.8 GPU-hours of per-image wall time (166.7 h for our method on 2520 images at about 238 s each; 19.0 h for DPS on 840 images at about 82 s each).
- **Hardware:** NVIDIA GeForce RTX 3090, driver 545.23.08, one job per GPU.
- **Wall-clock:** run on 4 GPUs (4–7) from 2026-11-12 15:22 to 2026-11-14 13:33 UTC, about 46 h.
- **Not included above:** the pilot's 20 images, which were reused in the grid, and the smoke test, which took a few GPU-minutes.
