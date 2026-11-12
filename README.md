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

## 5. Next steps

The rest of the workflow runs inside the container and follows section 8 of [CLAUDE.md](CLAUDE.md): read the paper, implement the method and DPS, smoke test, then the pilot and full grid. The run scripts (`download_assets.sh`, `smoke_test.sh`, `run_pilot.sh`, `run_cell.sh`, `run_grid.sh`, `aggregate.sh`, `status.sh`) will be documented here, in the order to run them, once they are written.

## Troubleshooting

- **`image ... not found`** when launching: run `scripts/build_container.sh` first.
- **`Conflict. The container name "/fdd3610-repro" is already in use`**: a container is already running. Attach with `docker exec` (above), or launch another with `CONTAINER_NAME=fdd3610-repro2`.
- **Build stops partway**: rerun `scripts/build_container.sh`; Docker reuses the layers that already finished. Check the latest `runs/logs/build_*.log` for the error.
- **`git push` asks for a username** inside the container: `GH_TOKEN` was not set when you launched. Exit, `source .env`, and launch again.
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
