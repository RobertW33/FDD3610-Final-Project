# Assumptions

Every setting not fixed by `paper.pdf` (Jia et al., arXiv:2601.22443v2), with the value chosen and its source.

**Source steps** (CLAUDE.md section 5):
1. this paper;
2. the prior-work paper (prior-work methods only);
3. a standard, defensible choice;
4. tuning (never used here).

**Impact:** a rough guess of how much the choice could move the Table 3 numbers.

All values are config keys in `configs/default.yaml`; none are hard-coded.

> **Disclosure.** While reading the paper's text extraction from start to finish (step 1 of the workflow), the Table 3 numbers on page 9 were unavoidably displayed, because they sit between the method text and Section 4.2. None of the choices below was made or adjusted with reference to them, and no value was tuned. Assumption #1 used Figure 1 of the paper (qualitative appearance of unconditional samples), not any metric.

## Weak prior: 3-step DDIM generator

### #1 DDIM timesteps: `ddim.timesteps = [666, 333, 0]`
- **Paper:** "3-step DDIM" only (Sec. 2.1, 4.1, App. C.11/C.12). No timesteps, spacing or library are given. I searched the whole PDF.
- **Step 1 (this paper, Figure 1):** "Iteration 1 corresponds to the unconditional 3-step DDIM sample" (Sec. 2.2). In Fig. 1 these samples are pale, low-contrast, greyish images: a faint face, and a grey bedroom sketch. I generated unconditional samples from the same z with standard 3-step grids (images in the scratchpad during development; the code in `src/priors.py` can regenerate them):
  - DDIM-paper "linear" grid (Song et al. 2021, App. D.2: τᵢ = ⌊cᵢ⌋, τ_S = T), i.e. UNet indices [999, 665, 332]: strongly saturated green/yellow images.
  - "trailing" grid [999, 666, 333]: the same as above.
  - evenly spaced "leading" grid [666, 333, 0]: pale, washed-out grey images, matching Fig. 1.
  - Each grid was tried with and without x0 clipping. Clipping does not change the appearance.
- **Chosen:** [666, 333, 0]. This is also the `diffusers` `DDIMScheduler` default spacing for `num_inference_steps=3`, so it is a standard choice too (step 3). After t = 0 the update goes to ᾱ = 1, so G(z) is x̂0 predicted at t = 0. That gives 3 network calls per G(z), matching Table 17 (1000 iterations = 3000 NFE).
- **Impact: HIGH.** The grid defines the prior. This is the most consequential gap.

### #2 η = 0 (`ddim.eta`)
- **Step 2 (DDIM paper):** η = 0 is DDIM. It is also required for G to be a deterministic map z → x, which Eq. (1) needs.
- **Impact:** low.

### #3 No clipping of predicted x0 inside G (`ddim.clip_intermediate_x0: false`)
- **Step 2:** the DDIM update (Song et al., Eq. 12) is applied as written.
- The loss uses the unclipped G(z). The output is clipped to [-1, 1] only for saving and metrics.
- **Impact:** low with grid #1, because the last step is at t = 0, where x̂0 ≈ x.

## ADAMSPHERE (paper, App. B)

### #4 Radius `r = ||z(0)||` (`ino.adam_sphere.radius: init_norm`)
- **Paper, App. B:** "r fixed, or set to ||z(0)||₂ at initialization". The paper allows both.
- **Step 3:** I chose the initial norm. It leaves z(0) unchanged and is ≈ √d = 443.4 anyway.
- **Impact:** negligible.

### #5 Adam constants, and no moment transport
- **Step 3:** β₁ = 0.9, β₂ = 0.999, ε = 1e-8, bias correction on. These are the standard Adam (Kingma & Ba) and PyTorch defaults; the paper calls ADAMSPHERE "a modified ADAM optimizer".
- First and second moments live in ambient coordinates and are not parallel-transported between tangent spaces. The paper describes only the two tangent projections plus the retraction.
- The retraction is "normalize" (the paper's stated default). The exponential-map option is implemented as well.
- **Impact:** low to medium.

## HOLDOUTTOPK (paper, Sec. 2.1, App. B)

### #6 K = 10 (`ino.holdout_topk.K`)
- **Paper:** "K > 1" only (Sec. 2.1, App. B).
- Table 19 has a column headed **"k for HOLDOUTTOPK"**, but its entries are the fit/holdout splits (90%/10%, 95%/5%), and App. C.12 calls them "HOLDOUTTOPK ratios". So I read them as splits, and K stays unspecified (see QUESTIONS.md Q1).
- **Step 3:** K = 10, i.e. 1% of the 1001 scored iterates. This is a modest smoothing window. It was not tuned. The final-iterate metrics are recorded (`last_*` columns, `results/ino_last_iterate.md`) to show how much selection matters.
- **Impact:** low to medium.

### #7 Split details
- The split is at **pixel** level (`split_granularity: pixel`): a spatial location goes to fit or holdout with all of its RGB channels. For SR, the units are the 64×64 low-resolution pixels.
- Exactly round(frac × |Ω_pixels|) units go to holdout. The split is drawn once per image from the image's "algorithm" random stream.
- The loss is the **mean** squared error over fit entries. Eq. (2) is a sum, which only rescales the gradient; Adam is invariant to that up to ε.
- The holdout score is the mean squared error over holdout entries.
- The iterates scored are z₀ … z₁₀₀₀: 1000 Adam updates, each iterate scored on the forward pass that also gives its gradient, plus one final forward pass.
- The returned image is G(z_t*), where t* is the latest iterate among the K lowest holdout scores.
- **Impact:** low.

## Measurements

### #8 σ = 0.01 is defined on the [-1, 1] pixel scale
- **Paper:** σ = 0.01 (App. C.12), and images are normalised to [-1, 1] (Sec. 3). I take σ to be on that scale.
- **Impact:** low to medium. On the [0, 1] scale the noise would be 2× smaller relative to the signal.

### #9 Inpainting mask
- **Paper:** "70% of pixels removed" (Table 18). Sec. 3.4 counts m ≈ 256·256·30%·3, i.e. whole pixels (all channels). Sec. 2.2 says noise is added "to the remaining pixels".
- **Chosen:** a uniformly random mask that removes exactly round(0.7·65536) pixels (all 3 channels each), with N(0, σ²) noise on observed entries only.
- The mask and noise come from the per-image "measurement" stream, so DPS and all three priors see the same measurement within a seed.
- **Impact:** low.

### #10 4× SR operator: 4×4 average pooling (`measurement.sr4.kernel: avgpool`)
- **Paper, Sec. 3.2:** "averaging over non-overlapping downsampling blocks: each row of A has k nonzero entries with weights 1/k, the row supports are disjoint". This is block averaging. The DPS paper uses bicubic, but this paper's own description takes precedence (step 1).
- **Impact:** medium. A different kernel changes the problem.

## Data

### #11 Test-image source and selection
- **Paper:** "For each setting, we randomly select 100 test images" (Sec. 4). The split and source are not given.
- **Step 3:**
  - **CelebA-HQ:** validation split (2000 images) of the HF dataset `korexyz/celeba-hq-256x256` (rev `42078a1f…`).
  - **Bedroom and Church:** the official LSUN validation LMDBs (`bedroom_val`, `church_outdoor_val`, 300 images each; not in the training sets).
- 100 images are drawn without replacement with `numpy.random.default_rng(20260122 + {0,1,2})`. The lists are in `data/splits/*_test100.txt`; hashes are in `data/splits/sources.json`.
- **Caveat:** `google/ddpm-celebahq-256` was presumably trained on all of CelebA-HQ (DDPM paper: TFDS CelebA-HQ), so the CelebA-HQ test images may be in its training set. The authors' setting has the same issue.
- **Impact:** medium. Image difficulty varies a lot; for example, LSUN val images include watermarks and text.

### #12 Preprocessing
- RGB. If the short side is not 256, resize it to 256 (PIL bicubic), then center-crop 256×256, save as PNG, and map to [-1, 1] as x/127.5 − 1.
- CelebA-HQ images are already 256×256 in the source dataset.
- **Impact:** low.

## DPS baseline

### #13 DPS settings (`dps.*`)
- **Paper:** "DPS was executed with 1000 sampling steps" and run "under their default configs" (App. C.12).
- **Step 2 (DPS paper, Chung et al. 2023):**
  - Algorithm 1 is implemented literally: x_{i−1} = x′_{i−1} − ζᵢ ∇_{xᵢ}‖y − A(x̂0)‖₂² with ζᵢ = ζ′/‖y − A(x̂0)‖ (footnote 5, App. D.1).
  - ζ′ = 1.0 for both SR and inpainting. These are the App. D.1 values for FFHQ 256 with Gaussian noise; the closest setting, since there is no CelebA-HQ/LSUN entry.
  - σ̃ᵢ² = β̃ᵢ (the checkpoints' `variance_type: fixed_small`).
  - The output is x̂0 from the last step, with no clipping inside the chain.
- The measurement noise is the paper's σ = 0.01, not the DPS paper's 0.05. The SR operator is #10, not bicubic.
- **Impact:** medium to high on the DPS rows. ζ′ was set for σ = 0.05, bicubic SR and 92% inpainting.

## Randomness, metrics, numerics

### #14 Seeds
- Per-image seeds come from `SeedSequence([seed, image_index, stream])`, with stream = measurement or algorithm.
- The algorithm stream draws z₀, the fit/holdout split and the DPS noise.
- Default run plan:
  - seed 0 on all 100 images;
  - seeds 1 and 2 on the first 20 images (`EXTRA_N_IMAGES`, can be raised to 100).

### #15 Metrics (`src/metrics.py`)
- Reconstructions are clipped to [-1, 1] and quantised to uint8 (the saved PNG). The ground truth is uint8 PNG.
- **PSNR:** on [0, 1], per image, then averaged over images.
- **SSIM:** scikit-image with a Gaussian window (σ = 1.5), population covariance, data_range = 1, averaged over channels. These are the Wang et al. (2004) settings.
- **LPIPS:** v0.1 from the `lpips` package, inputs in [-1, 1].
  - The main table uses **AlexNet**, which is the package default and the variant the LPIPS paper recommends as a forward metric.
  - VGG is reported as well (`results/table3_lpips_vgg.md`).
  - The paper only cites Zhang et al. (2018) and does not name a backbone.
- **Impact:** low for PSNR/SSIM. Medium for LPIPS: AlexNet and VGG values differ systematically.

### #16 Numerics and determinism
- fp32 throughout. cuDNN TF32 convolutions are allowed (the PyTorch default, recorded in each run's metadata).
- `torch.use_deterministic_algorithms(True, warn_only=True)`. Some CUDA backward kernels (e.g. upsampling) are not deterministic, so reruns can differ in the last digits.
- **Impact:** negligible.
