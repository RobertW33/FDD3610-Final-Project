# CLAUDE.md: Paper-only reproduction of Table 3

## 1. Goal

Reproduce **Table 3** of the paper in this folder:

> Jia, Yuan, Liu, Shen, Wang. *Weak Diffusion Priors Can Still Achieve Strong Inverse-Problem Performance.* arXiv:2601.22443v2.
> File: `paper.pdf` (rename the path here if the file is named differently).

Table 3 reports cross-domain results for **random inpainting** and **4x super-resolution** on three target datasets (CelebA-HQ, LSUN-Bedroom, LSUN-Church), comparing:

- **DPS** with an in-domain 1000-step DDPM prior, and
- **the authors' method** (initial-noise optimisation of a 3-step DDIM generator with the ADAMSPHERE optimiser and HOLDOUTTOPK early stopping), using each of the three priors (CelebA-HQ, Bedroom, Church) on every target dataset.

Metrics: PSNR (higher is better), LPIPS (lower is better), SSIM (higher is better), averaged over 100 test images per target dataset.

You must write all code yourself, working **only from the paper**.

## 2. Hard rule: information isolation (CRITICAL)

The point of this study is to test whether the paper alone is enough to reproduce its results. Breaking this rule invalidates the whole experiment.

**Forbidden:**
- Looking up, cloning, downloading, or reading the authors' code repository, whether on GitHub, GitLab, Hugging Face Spaces, Papers with Code, or a mirror.
- Searching the web for this paper, its title, its authors, "ADAMSPHERE", "HOLDOUTTOPK", or any other implementation of this paper.
- Reading blog posts, reviews, OpenReview threads, or discussions about this paper.
- Copying or adapting code for DPS, DMPlug, or noise-optimisation inverse solvers from any online repository. Implement DPS yourself from the algorithm described in this paper and in your own background knowledge (Chung et al., 2023, "Diffusion Posterior Sampling for General Noisy Inverse Problems").
- Using any web search or web fetch tools for anything except the allowed downloads below.

**Allowed:**
- The PDF of the paper (all sections, including the appendices).
- Installing standard packages from PyPI or conda (for example `torch`, `diffusers`, `lpips`, `scikit-image`, `torchmetrics`, `numpy`, `pyyaml`). Use the libraries; do not copy reference implementations of the method from their example folders.
- Downloading the **pretrained checkpoints** the paper names (Appendix C.12): `google/ddpm-celebahq-256`, `google/ddpm-bedroom-256`, `google/ddpm-church-256` from the Hugging Face Hub.
- Downloading the **datasets** (CelebA-HQ at 256x256, LSUN Bedroom, LSUN Church) from the Hugging Face Hub or official dataset sources.
- Reading library documentation (for example the `diffusers` docs for `DDPMScheduler` / `DDIMScheduler`) when you need API details.

If you are unsure whether something is allowed, **do not access it**. Stop and record the question in `QUESTIONS.md`.

Keep a log of every external resource you access (URL or model/dataset ID, date, and purpose) in `EXTERNAL_ACCESS.md`.

## 3. Where the paper specifies things

The PDF is the source of truth. This map only helps you find things; if it disagrees with the PDF, the PDF wins and you note the discrepancy in `ASSUMPTIONS.md`.

| Topic | Where to look |
|---|---|
| Problem setup, initial-noise optimisation (Eq. 1) | Section 2, Section 2.1 |
| ADAMSPHERE optimiser and HOLDOUTTOPK early stopping | Appendix B |
| Cross-domain experiment design | Section 4, Section 4.1 |
| Table 3 itself (the target numbers) | Section 4.1, page 9 |
| Measurement operators (inpainting: 70% of pixels removed; super-res: 4x downsampling) | Appendix C.12, Table 18 |
| Measurement noise (sigma = 0.01 for all tasks) | Appendix C.12 |
| Learning rates and fit/holdout splits (inpainting 0.02 and 90%/10%; super-res 0.01 and 95%/5%) | Appendix C.12, Table 19 |
| Steps (DPS: 1000 sampling steps; authors' method: 1000 optimisation steps; 3-step DDIM prior) | Section 4.1, Appendix C.12 |
| Checkpoint IDs | Appendix C.12 |
| Pixel range (images normalised to [-1, 1]) | Section 3 |
| Evaluation protocol (100 randomly selected test images per setting) | Section 4 |

## 4. Experimental grid

For each task in {inpainting, 4x super-resolution} and each target dataset in {CelebA-HQ, Bedroom, Church}:

1. **DPS**, using the in-domain 1000-step DDPM prior.
2. **The authors' method** with the CelebA-HQ prior.
3. **The authors' method** with the Bedroom prior.
4. **The authors' method** with the Church prior.

That is 2 tasks x 3 targets x 4 configurations = 24 cells, each evaluated on 100 images.

## 5. Underspecified details

The paper will not specify everything (examples: the exact DDIM timesteps for the 3-step sampler, K in HOLDOUTTOPK, the ADAMSPHERE radius and retraction choice, DPS step size zeta, the downsampling kernel, the LPIPS backbone, the SSIM implementation, how test images are chosen and preprocessed).

For each one:
1. Search the whole PDF first, including the appendices, figure captions, and footnotes.
2. If the paper is silent, choose the most standard, defensible option and justify it.
3. Record it in `ASSUMPTIONS.md` with: the parameter, the value you chose, why, where in the paper you looked, and how much you think it could affect the results.
4. Make every such choice a config value, not a hard-coded constant, so it can be changed later.

**Never tune anything to match the numbers in Table 3.** Do not look at the reported numbers while choosing hyperparameters. If you need to tune an unspecified value, tune it on a small separate set of images that do not overlap with the 100 test images, record the tuning procedure, and fix the value before running the test set.

## 6. Reproducibility requirements

**Environment**
- Provide `environment.yml` (conda) with pinned versions, plus a full lock (`conda list --explicit > conda-lock.txt` and `pip freeze > requirements-lock.txt`).
- Provide a `Dockerfile` that builds from `environment.yml`.
- Record Python, PyTorch, CUDA, cuDNN, `diffusers` versions, the GPU model and the driver version in every run's metadata.

**Randomness**
- One function sets all seeds (Python `random`, NumPy, PyTorch CPU and CUDA).
- Enable deterministic settings where practical (`torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`, `torch.use_deterministic_algorithms(True, warn_only=True)`), and document anything that stays non-deterministic.
- Seed per image, derived from a global seed and the image index, so any single image can be rerun on its own.
- Run the full grid with at least **3 seeds** if compute allows; otherwise run 1 seed for the full grid and 3 seeds on a subset, and say which.

**Data**
- Selecting the 100 test images per dataset must be deterministic and seeded. Save the selected file names or IDs to `data/splits/<dataset>_test100.txt` and commit them.
- Record dataset sources, versions, and SHA-256 hashes of the downloaded files.
- Document preprocessing exactly (resize method, crop, value range).

**Checkpoints**
- Record each Hugging Face model ID **and its revision / commit hash**, and pin that revision when loading.

**Configs and runs**
- All hyperparameters live in YAML config files under `configs/`. No magic numbers in the code.
- Every run writes to its own directory, `runs/<task>/<target>/<method>_<prior>/seed<k>/`, containing: a copy of the resolved config, the git commit hash (plus a flag if the working tree was dirty), environment and hardware info, a log file, per-image metrics as CSV, and reconstructed images as PNGs.
- Runs must be resumable: skip images that already have saved results.

**Metrics**
- Implement PSNR, SSIM, and LPIPS in one module (`src/metrics.py`) used by every method.
- State the value range used for each metric (for example, PSNR and SSIM on [0, 1] images after clipping).
- Report LPIPS with **both** the AlexNet and VGG backbones, and state which one is used in the main table and why.
- Save per-image metrics, not just means, so standard deviations and confidence intervals can be computed.

**Code quality**
- Use git from the start, with small, descriptive commits.
- Add unit tests for: the forward operators (shape, noise level, mask ratio), ADAMSPHERE (the iterate stays on the sphere, and the tangent projection is correct), HOLDOUTTOPK (the fit and holdout sets are disjoint, and selection is correct), and the metrics (known values on simple inputs).

## 7. Suggested layout

```
.
├── CLAUDE.md
├── paper.pdf
├── README.md              # how to install, run, and reproduce the table
├── ASSUMPTIONS.md         # every choice not fixed by the paper
├── QUESTIONS.md           # open questions for the human
├── EXTERNAL_ACCESS.md     # log of every download / external resource
├── environment.yml
├── conda-lock.txt
├── requirements-lock.txt
├── Dockerfile
├── configs/
├── data/splits/
├── src/
│   ├── operators.py       # inpainting mask, 4x downsampling, noise
│   ├── priors.py          # loading DDPM checkpoints, 3-step DDIM generator
│   ├── dps.py             # DPS baseline
│   ├── noise_opt.py       # initial-noise optimisation
│   ├── adam_sphere.py
│   ├── holdout_topk.py
│   ├── metrics.py
│   └── utils.py           # seeding, logging, run metadata
├── scripts/
│   ├── run_experiment.py
│   ├── run_grid.sh
│   └── make_table.py      # aggregates runs into the final table
├── tests/
├── runs/
└── results/
```

## 8. Workflow

1. **Read the whole paper**, including all appendices, before writing code. Write a short implementation plan in `README.md` that quotes the relevant equations and sections.
2. **Set up** the environment, git, seeding, and logging utilities.
3. **Build and test** the operators, the priors, and the metrics.
4. **Implement** the authors' method, then DPS.
5. **Smoke test** each of the 24 configurations yourself on 2 to 3 images with few steps (for example 10), to check that everything runs end to end. This is the only experiment you run yourself.
6. **Write the run scripts** described in section 8.1, commit, and push. Then stop and tell the human which script to run first.
7. **Pilot (run by the human):** one cell (for example, CelebA-HQ inpainting with the CelebA-HQ prior) on about 10 images. When the human says it has finished, inspect the outputs and check that the reconstructions look sensible. Do not compare against Table 3 at this stage.
8. **Full grid (run by the human)** on the 100 test images.
9. **Aggregate** with `scripts/make_table.py` once the human says the runs are done.
10. **Only now compare** against the reported values in Table 3.

### 8.1 Running experiments: the human launches the runs

You must **not** launch the pilot or the full grid, or any run longer than a few minutes. Your job is to write scripts that the human runs. You may run unit tests and the short smoke tests from step 5.

Put the scripts in `scripts/` and make them executable (`chmod +x`):

| Script | Purpose |
|---|---|
| `scripts/setup_env.sh` | Create the conda environment from `environment.yml` and check that PyTorch sees the GPU. |
| `scripts/download_assets.sh` | Download the checkpoints (pinned revisions) and datasets, verify their SHA-256 hashes, and build the test splits. |
| `scripts/smoke_test.sh` | The step 5 smoke test, so the human can rerun it on their own machine. |
| `scripts/run_pilot.sh` | The step 7 pilot. |
| `scripts/run_cell.sh` | Run one cell: `run_cell.sh <task> <target> <method> <prior> <seed>`. |
| `scripts/run_grid.sh` | Run all 24 cells (and all seeds) by calling `run_cell.sh`. |
| `scripts/aggregate.sh` | Call `make_table.py` to build the result tables. |
| `scripts/status.sh` | Report, per cell, how many of the 100 images are done, which failed, and an estimate of the time remaining. |

Requirements for every script:
- Start with `#!/usr/bin/env bash` and `set -euo pipefail`.
- Begin with a comment block saying what the script does, how to run it, the expected runtime and GPU memory, and where the outputs go.
- Put the settings the human may want to change (GPU IDs, seeds, number of images, output directory) as variables at the top, overridable through environment variables (for example `GPUS=${GPUS:-0}`).
- Activate the conda environment inside the script, so the human doesn't have to.
- Log to a file under `runs/` as well as the terminal (use `tee`).
- Be safe to rerun: skip images that already have results, so an interrupted run can just be restarted.
- Support a dry-run mode (`DRY_RUN=1`) that prints the commands without running them.
- Let `run_grid.sh` spread cells over several GPUs if more than one is listed in `GPUS`, and run in the background safely (for example under `nohup` or `tmux`); explain how in its comment block.
- Fail loudly with a clear message, never silently.

If the human mentions a job scheduler (for example SLURM), also write matching submission scripts (`scripts/slurm/*.sbatch`) and ask the human for the partition, account, and time limits rather than guessing.

After writing or changing scripts, tell the human exactly which one to run next, with the command to copy.

## 9. Deliverables

1. `results/table3_reproduced.tex`: a LaTeX table in the same layout as the paper's Table 3, with reproduced means (and std over images and/or seeds).
2. `results/table3_reported_vs_reproduced.tex`: for each cell, a reported row, a reproduced row, and a delta row (reproduced minus reported).
3. `results/per_image_metrics.csv`: every image, configuration, and seed.
4. `results/REPORT.md` covering:
   - which qualitative claims of the paper hold (for example, whether the weak prior beats DPS, and whether the in-domain prior is best on each target);
   - which cells differ by more than about 0.5 dB PSNR, with likely causes linked to entries in `ASSUMPTIONS.md`;
   - what information was missing from the paper, ranked by how much it likely mattered;
   - compute used (GPU hours, hardware).
5. The run scripts from section 8.1, documented in `README.md` in the order the human should run them.
6. Up-to-date `README.md`, `ASSUMPTIONS.md`, `QUESTIONS.md`, and `EXTERNAL_ACCESS.md`.

## 10. Git: commits and pushes

You may commit and push without asking, following these rules.

**Commits**
- Commit after each self-contained step (a new module plus its tests, a config change, a finished run's aggregated results). Do not batch a day's work into one commit.
- Use clear messages in the imperative, with a prefix: `feat:`, `fix:`, `test:`, `exp:` (experiment configs or results), `docs:`, `chore:`.
- When a commit encodes a decision from `ASSUMPTIONS.md`, mention it in the message (for example `feat: 3-step DDIM timesteps [999, 666, 333] (see ASSUMPTIONS.md #4)`).
- Run the unit tests before committing code. Do not commit code that breaks them.
- Commit `ASSUMPTIONS.md`, `QUESTIONS.md` and `EXTERNAL_ACCESS.md` whenever they change.

**Pushes**
- Push to the `origin` remote that is already configured. Never add, change, or push to any other remote.
- Work on the `repro` branch (create it from `main` at the start). Never push to `main`; the human merges.
- Push at least after each milestone in section 8, and at the end of every working session.
- Never force-push (`--force`, `--force-with-lease`), never rewrite pushed history (rebase, amend, reset), and never delete branches or tags.

**What never goes into git**
- Model checkpoints, datasets, and downloaded files. Record their IDs, revisions, and hashes instead.
- Bulk reconstructions and raw run outputs under `runs/`. Commit only aggregated results (`results/`), the test-image split lists, and a small set of example reconstructions (at most about 20 PNGs).
- Secrets: API tokens (including a Hugging Face token), `.env` files, credentials, SSH keys. Read tokens from environment variables only.
- Set up `.gitignore` for all of the above before the first commit, and check `git status` before every commit so nothing large or secret slips in. Keep individual files under 10 MB.

## 11. When stuck

- Do **not** go looking for the authors' code or other implementations, even if you are stuck. Make a documented assumption instead and carry on.
- If something blocks the work entirely (for example, a dataset cannot be downloaded), record it in `QUESTIONS.md` and continue with whatever parts can still be done.
