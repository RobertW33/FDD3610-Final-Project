#!/usr/bin/env bash
set -euo pipefail
# -----------------------------------------------------------------------------
# build_container.sh: build the Docker image for the Table 3 reproduction.
#
# Usage (on the host, from anywhere):
#   scripts/build_container.sh
#   DRY_RUN=1 scripts/build_container.sh      # print the command only
#   INSTALL_CLAUDE_CODE=0 scripts/build_container.sh   # skip the Claude Code CLI
#
# Runtime: ~10-20 min on first build (CUDA base image + ~3 GB of wheels).
# GPU memory: none (no GPU needed to build).
# Output: Docker image ${IMAGE_TAG}; build log in runs/logs/build_<timestamp>.log
#
# The image's user matches the host UID/GID (HOST_UID/HOST_GID) so files that
# the container writes into the mounted project are owned by you.
# No secrets are passed to the build.
# -----------------------------------------------------------------------------

IMAGE_TAG=${IMAGE_TAG:-fdd3610-table3-repro:v1}
HOST_UID=${HOST_UID:-$(id -u)}
HOST_GID=${HOST_GID:-$(id -g)}
INSTALL_CLAUDE_CODE=${INSTALL_CLAUDE_CODE:-1}
DRY_RUN=${DRY_RUN:-0}

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/runs/logs}"

command -v docker >/dev/null 2>&1 || { echo "ERROR: docker not found on PATH" >&2; exit 1; }
[ -f "${PROJECT_DIR}/Dockerfile" ] || { echo "ERROR: ${PROJECT_DIR}/Dockerfile missing" >&2; exit 1; }
[ -f "${PROJECT_DIR}/environment.yml" ] || { echo "ERROR: ${PROJECT_DIR}/environment.yml missing" >&2; exit 1; }

CMD=(docker build
     --tag "${IMAGE_TAG}"
     --build-arg "HOST_UID=${HOST_UID}"
     --build-arg "HOST_GID=${HOST_GID}"
     --build-arg "INSTALL_CLAUDE_CODE=${INSTALL_CLAUDE_CODE}"
     --file "${PROJECT_DIR}/Dockerfile"
     "${PROJECT_DIR}")

if [ "${DRY_RUN}" = "1" ]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi

mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/build_$(date +%Y%m%d_%H%M%S).log"
echo "Building ${IMAGE_TAG} (log: ${LOG_FILE})"
if ! "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"; then
    echo "ERROR: docker build failed; see ${LOG_FILE}" >&2
    exit 1
fi
echo "Built ${IMAGE_TAG}. Launch with: scripts/launch_container.sh"
