#!/usr/bin/env bash
set -euo pipefail
# -----------------------------------------------------------------------------
# launch_container.sh: start an interactive shell in the reproduction image.
#
# Usage (on the host):
#   export HF_TOKEN=hf_...            # optional for these public checkpoints, but recommended
#   export GH_TOKEN=ghp_...           # optional: lets `git push` work inside the container
#   scripts/launch_container.sh
#   GPUS=0,1 scripts/launch_container.sh        # restrict GPUs (default: all)
#   DRY_RUN=1 scripts/launch_container.sh       # print the docker command only
#   scripts/launch_container.sh claude          # run a command instead of a shell
#
# Runtime: starts in seconds. GPU memory: none until you run something.
# Mounts:
#   ${PROJECT_DIR}  -> /workspace            (the repo, read-write)
#   ${HF_CACHE_DIR} -> /cache/huggingface    (persistent HF checkpoints + datasets; HF_HOME)
#   ~/.claude, ~/.claude.json -> container home (if MOUNT_CLAUDE_CONFIG=1)
# HF_TOKEN / GH_TOKEN / GITHUB_TOKEN are passed through by name from the host
# environment; they are never written into the image or into this script's log.
# Launch log (the command, without secret values): runs/logs/launch_<timestamp>.log
# -----------------------------------------------------------------------------

IMAGE_TAG=${IMAGE_TAG:-fdd3610-table3-repro:v1}
GPUS=${GPUS:-all}
HF_CACHE_DIR=${HF_CACHE_DIR:-/storage/robertw/cache/huggingface}
CONTAINER_NAME=${CONTAINER_NAME:-fdd3610-repro}
SHM_SIZE=${SHM_SIZE:-16g}
MOUNT_CLAUDE_CONFIG=${MOUNT_CLAUDE_CONFIG:-1}
# Container user: "auto" runs as root (0:0) under rootless Docker, where
# container root is your host user, and as the image's repro user otherwise.
# Override with e.g. CONTAINER_USER=0:0 or CONTAINER_USER=repro.
CONTAINER_USER=${CONTAINER_USER:-auto}
DRY_RUN=${DRY_RUN:-0}
CONTAINER_HOME=/home/repro

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/runs/logs}"

command -v docker >/dev/null 2>&1 || { echo "ERROR: docker not found on PATH" >&2; exit 1; }
if [ "${DRY_RUN}" != "1" ] && ! docker image inspect "${IMAGE_TAG}" >/dev/null 2>&1; then
    echo "ERROR: image ${IMAGE_TAG} not found. Run scripts/build_container.sh first." >&2
    exit 1
fi
if [ -z "${HF_TOKEN:-}" ]; then
    echo "WARNING: HF_TOKEN is not set on the host; Hugging Face downloads will be anonymous." >&2
fi

mkdir -p "${HF_CACHE_DIR}"

if [ "${GPUS}" = "all" ]; then
    GPU_ARG="all"
else
    GPU_ARG="\"device=${GPUS}\""
fi

# Git identity from the host, so commits made in the container are attributed correctly.
GIT_NAME="$(git -C "${PROJECT_DIR}" config user.name || true)"
GIT_EMAIL="$(git -C "${PROJECT_DIR}" config user.email || true)"

# Under rootless Docker, host UID maps to container root, so the image's
# non-root user cannot write to the bind mounts. Run as root there instead.
if [ "${CONTAINER_USER}" = "auto" ]; then
    if docker info --format '{{.SecurityOptions}}' 2>/dev/null | grep -q rootless; then
        CONTAINER_USER=0:0
        echo "Rootless Docker detected: running as container root (= your host user)." >&2
    else
        CONTAINER_USER=repro
    fi
fi

CMD=(docker run --rm -it
     --name "${CONTAINER_NAME}"
     --user "${CONTAINER_USER}"
     -e "HOME=${CONTAINER_HOME}"
     --gpus "${GPU_ARG}"
     --shm-size "${SHM_SIZE}"
     -v "${PROJECT_DIR}:/workspace"
     -v "${HF_CACHE_DIR}:/cache/huggingface"
     -e HF_HOME=/cache/huggingface
     -e HF_TOKEN
     -e GH_TOKEN
     -e GITHUB_TOKEN
     -e "GIT_AUTHOR_NAME=${GIT_NAME}"
     -e "GIT_AUTHOR_EMAIL=${GIT_EMAIL}"
     -e "GIT_COMMITTER_NAME=${GIT_NAME}"
     -e "GIT_COMMITTER_EMAIL=${GIT_EMAIL}"
     -w /workspace)

if [ "${MOUNT_CLAUDE_CONFIG}" = "1" ]; then
    [ -d "${HOME}/.claude" ] && CMD+=(-v "${HOME}/.claude:${CONTAINER_HOME}/.claude")
    [ -f "${HOME}/.claude.json" ] && CMD+=(-v "${HOME}/.claude.json:${CONTAINER_HOME}/.claude.json")
fi

CMD+=("${IMAGE_TAG}")
if [ "$#" -gt 0 ]; then CMD+=("$@"); fi

if [ "${DRY_RUN}" = "1" ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi

# Interactive TTY: tee would break it, so only the command itself is logged.
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/launch_$(date +%Y%m%d_%H%M%S).log"
{ echo "# $(date -Is) launching ${IMAGE_TAG}"; printf '%q ' "${CMD[@]}"; echo; } | tee "${LOG_FILE}"

exec "${CMD[@]}"
