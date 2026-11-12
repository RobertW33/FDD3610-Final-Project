# FDD3610 Final Project: reproducing Table 3 of "Weak Diffusion Priors"

This project tries to reproduce **Table 3** of Jia et al., *Weak Diffusion Priors Can Still Achieve Strong Inverse-Problem Performance* (arXiv:2601.22443v2). Table 3 covers cross-domain random inpainting and 4x super-resolution on CelebA-HQ, LSUN Bedroom and LSUN Church. The code is written only from the paper and the papers it builds on; [CLAUDE.md](CLAUDE.md) gives the full rules.

All work runs inside a Docker container, so the environment is the same everywhere.

## Prerequisites (host machine)

- Linux with an NVIDIA GPU and a driver that supports CUDA 12.1 or newer (driver >= 530). The development machine has 8x RTX 3090 with driver 545.
- Docker with the NVIDIA Container Toolkit, so that `docker run --gpus` works. To check:
  ```
  docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
  ```
- About 15 GB of disk for the image, plus space for checkpoints and datasets in the Hugging Face cache (see `HF_CACHE_DIR` below).

## 1. Set up your secrets (`.env`)

Tokens are kept in a `.env` file that git ignores. A committed, empty template is in `.env_example`:

```
cp .env_example .env
chmod 600 .env
```

Then edit `.env` and fill in:

| Variable | Needed? | Purpose |
|---|---|---|
| `HF_TOKEN` | Optional | Hugging Face token. The `google/ddpm-*` checkpoints are public, but a token avoids rate limits on downloads. |
| `GH_TOKEN` | Optional | GitHub token, so `git push` works from inside the container. |

Never put real tokens in `.env_example`, and never commit `.env`. Tokens reach the container only as environment variables at launch; they are never stored in the image.

## 2. Build the image

From the project root on the host:

```
scripts/build_container.sh
```

- Builds the image `fdd3610-table3-repro:v1` from the `Dockerfile`. The first build takes about 10–20 minutes.
- The image contains a CUDA 12.1 + cuDNN 8 base, Miniforge, the pinned conda environment `repro` from `environment.yml`, and the Claude Code CLI.
- The image's `repro` user gets your host UID/GID. With standard Docker, the container runs as that user, so files it writes into the project are owned by you. With **rootless Docker** (as on the development machine), your host user appears as root inside the container, so `launch_container.sh` runs the container as root there instead; files are still owned by you on the host.
- The log is written to `runs/logs/build_<timestamp>.log`.

Options (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `IMAGE_TAG` | `fdd3610-table3-repro:v1` | Image name and tag |
| `INSTALL_CLAUDE_CODE` | `1` | Set to `0` to leave out the Claude Code CLI |
| `DRY_RUN` | `0` | `1` prints the `docker build` command without running it |

## 3. Launch the container

Load `.env` into your shell, then launch:

```
set -a; source .env; set +a
scripts/launch_container.sh            # interactive bash shell
scripts/launch_container.sh claude     # or start Claude Code directly
```

Inside the container:

- the project is mounted read-write at `/workspace`, which is also the working directory;
- the conda environment `repro` is already active (`python`, `pytest` and the others are on the `PATH`);
- the Hugging Face cache is at `/cache/huggingface` (`HF_HOME`) and persists on the host, so checkpoints and datasets are downloaded only once;
- your host git name and email are used for commits, and `GH_TOKEN` is used for HTTPS pushes;
- your `~/.claude` config is mounted so Claude Code is already logged in.

The container is removed when you exit (`--rm`). Nothing is lost, because everything you keep lives in the mounted directories.

**Launch inside tmux on the host.** The container lives only as long as the terminal that ran `docker run`. If that terminal is a plain SSH shell and the connection drops, the container stops and every job inside it dies, including jobs started with `nohup` or `BACKGROUND=1`. To avoid this, start the container from a tmux session on the host:

```
tmux new -s repro                      # on the host, after ssh
set -a; source .env; set +a
scripts/launch_container.sh            # or: scripts/launch_container.sh claude
```

- Detach with `Ctrl-b d`; it is then safe to close SSH. Reattach with `tmux attach -t repro`.
- For a second container (for example one for the grid and one for Claude Code), open a new tmux window (`Ctrl-b c`) and launch with another name: `CONTAINER_NAME=fdd3610-grid scripts/launch_container.sh`. Switch windows with `Ctrl-b n`. Both containers share `/workspace`.
- An already-running container cannot be moved into tmux; exit it and relaunch inside tmux.
- tmux does not survive a host reboot. Relaunch and rerun the same script; finished images are skipped.
- A closed Claude Code session can be reopened from `/workspace` with `claude --continue` (or `claude --resume`), because `~/.claude` is mounted from the host.

Options (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `GPUS` | `all` | GPUs visible in the container, e.g. `GPUS=0,1` |
| `HF_CACHE_DIR` | `/storage/robertw/cache/huggingface` | Host directory for the Hugging Face cache |
| `CONTAINER_NAME` | `fdd3610-repro` | Docker container name (only one with this name can run at a time) |
| `SHM_SIZE` | `16g` | Shared memory for data loading |
| `CONTAINER_USER` | `auto` | User inside the container: root under rootless Docker, `repro` otherwise |
| `MOUNT_CLAUDE_CONFIG` | `1` | Set to `0` to not mount `~/.claude` |
| `DRY_RUN` | `0` | `1` prints the `docker run` command without running it |

To open a second shell in a container that is already running:

```
docker exec -it --user 0:0 fdd3610-repro bash -l    # rootless Docker
docker exec -it fdd3610-repro bash -l               # standard Docker
```

## 4. Check the container

Inside the container:

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

This should print `2.3.1+cu121 True <number of GPUs>`. If `cuda.is_available()` is `False`, check the NVIDIA Container Toolkit on the host (see Prerequisites).

The full environment locks generated at build time are in `/opt/env-locks/` (`conda-lock.txt`, `requirements-lock.txt`). They will be copied into the repository so the exact environment is recorded.

## 5. Running the reproduction (inside the container, in this order)

Every script activates the conda env itself, logs to `runs/logs/`, can be rerun safely (finished images are skipped), and supports `DRY_RUN=1`. The comment block at the top of each script gives its settings, runtime and outputs. Timings below are for an RTX 3090.

| # | Command | What it does | Time |
|---|---|---|---|
| 1 | `scripts/setup_env.sh` | Checks the env and GPU; writes `conda-lock.txt` and `requirements-lock.txt` | < 1 min |
| 2 | `scripts/download_assets.sh` | Checkpoints (pinned revisions), LPIPS backbones, datasets, test splits, SHA-256 checks | 2–5 min |
| 3 | `GPU=1 scripts/smoke_test.sh` | Unit tests, plus all 24 configurations on 2 images with 10 steps | about 8 min |
| 4 | `GPUS=1,2 scripts/run_pilot.sh` | Pilot: CelebA-HQ inpainting, ours with the CelebA-HQ prior, and DPS, on 10 images at full settings | about 45 min |
| 5 | `GPUS=1,3,4,5,6,7 scripts/run_grid.sh` (in a container launched inside tmux, see section 3) | Full grid: seed 0 on 100 images, then seeds 1 and 2 on 20 images | about 23 h on 6 GPUs |
| – | `scripts/status.sh` | Progress per cell, failures, and remaining time | seconds |
| – | `GPU=3 scripts/run_cell.sh sr4 church ino bedroom 0` | Rerun or extend one cell | about 7.5 h per INO cell |
| 6 | `scripts/aggregate.sh` | Builds `results/` (tables, per-image CSV, seed variability, compute) | seconds |

Outputs for each cell go to `runs/<task>/<target>/<method>_<prior>/seed<k>/`. Tasks are `inpainting` and `sr4`; methods are `ino` (the authors' method) and `dps`.

## 6. Implementation plan (from the paper)

The paper is the only source for its own contributions. Prior-work papers are used only for the prior-work methods. [ASSUMPTIONS.md](ASSUMPTIONS.md) lists every value the paper does not fix.

**Problem (Sec. 2.1).** y = A(x) + ε, ε ~ N(0, σ²I) with σ = 0.01 (App. C.12). Images are in [-1, 1] (Sec. 3).
- Inpainting removes 70% of pixels (Table 18).
- 4× SR is block averaging: "each row of A has k nonzero entries with weights 1/k, the row supports are disjoint" (Sec. 3.2). → `src/operators.py`

**Weak prior (Sec. 2.1, 4.1).** G = a 3-step DDIM sampler on the pretrained `google/ddpm-{celebahq,bedroom,church}-256` checkpoints (App. C.12). → `src/priors.py`

**Initial-noise optimisation (Eq. 1–2).** "Since ADAMSPHERE already constrains the iterates to lie on the sphere, we optimize only the mean-squared error: argmin_z ‖A(G(z)) − y‖²" (Eq. 2). The loss uses the fit subset only. Run for 1000 iterations; lr = 0.02 for inpainting and 0.01 for SR (Table 19). → `src/noise_opt.py`

**ADAMSPHERE (App. B).** "we enforce the spherical constraint ‖z‖₂ = r (with r fixed, or set to ‖z(0)‖₂ at initialization) … at each iteration, we first project the Euclidean gradient onto the tangent space of the sphere at the current iterate, apply Adam's moment updates using this tangent gradient, and then project the preconditioned search direction back to the tangent space. Finally, we take a step along this tangent direction and retract back to the sphere. We use the simple normalization retraction by default". → `src/adam_sphere.py`

**HOLDOUTTOPK (Sec. 2.1, App. B).** "We randomly split the observed index set Ω into a fit subset Ω_fit used for optimization and a disjoint holdout subset Ω_ho that is never used in gradient updates. At each iteration t, we evaluate a holdout score (e.g., the MSE on Ω_ho) and keep the K iterates with the lowest holdout scores … return the latest iterate among these top K". The fit/holdout splits are 90/10 for inpainting and 95/5 for SR (Table 19). → `src/holdout_topk.py`

**DPS baseline (Sec. 4.1, App. C.12).** "DPS was executed with 1000 sampling steps", in-domain prior, "default configs". This follows DPS Algorithm 1 with ζᵢ = ζ′/‖y − A(x̂₀)‖ and ζ′ = 1.0 (DPS paper, App. D.1). → `src/dps.py`

**Evaluation (Sec. 4).** 100 randomly selected test images per target. PSNR, SSIM and LPIPS. → `src/data.py`, `src/metrics.py`, `scripts/make_table.py`

**Grid (Sec. 4.1, Table 3).** 2 tasks × 3 targets × {DPS (in-domain), ours with the CelebA-HQ / Bedroom / Church prior} = 24 cells.

## Troubleshooting

- **`image ... not found`** when launching: run `scripts/build_container.sh` first.
- **`Conflict. The container name "/fdd3610-repro" is already in use`**: a container is already running. Attach with `docker exec` (above), or launch another with `CONTAINER_NAME=fdd3610-repro2`.
- **Build stops partway**: rerun `scripts/build_container.sh`; Docker reuses the layers that already finished. Check the latest `runs/logs/build_*.log` for the error.
- **`git push` asks for a username** inside the container: `GH_TOKEN` was not set when you launched. Exit, `source .env`, and launch again.
- **Grid stopped after an SSH disconnect**: the container was not launched inside tmux. Relaunch it inside tmux (section 3) and rerun `run_grid.sh`; finished images are skipped.
- **`WARNING: HF_TOKEN is not set`**: harmless for the public checkpoints; downloads are just anonymous.

- **`Permission denied` writing to `/workspace` or `/cache/huggingface`**: the container is running as a user that does not map to you on the host. Relaunch with `scripts/launch_container.sh`, which picks the right user automatically (or set `CONTAINER_USER=0:0` under rootless Docker).

## Repository files

| File | Purpose |
|---|---|
| `CLAUDE.md` | Project rules and workflow |
| `Dockerfile`, `.dockerignore` | Container image; only `environment.yml` goes into the build context |
| `environment.yml` | Pinned conda/pip environment |
| `.env_example` | Empty template for `.env` (secrets, git-ignored) |
| `scripts/build_container.sh`, `scripts/launch_container.sh` | Build and launch the container |
| `EXTERNAL_ACCESS.md` | Log of every external resource accessed |
| `ASSUMPTIONS.md`, `QUESTIONS.md` | Gaps in the paper and how they were filled; open questions |
| `configs/default.yaml` | All hyperparameters, each with its source; `configs/smoke.yaml` is the smoke-test overlay |
| `src/` | Operators, priors / DDIM generator, ADAMSPHERE, HOLDOUTTOPK, INO, DPS, metrics, data, utilities |
| `scripts/` | Run scripts (section 5), `run_experiment.py` (one cell), `make_table.py`, `status.py` |
| `tests/` | Unit tests (`python -m pytest -q tests`) |
| `data/splits/` | The committed 100-image test lists and source hashes |
| `references/` | Prior-work PDFs (git-ignored; see EXTERNAL_ACCESS.md) |
| `results/` | Aggregated results (after the runs) |
