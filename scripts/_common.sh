#!/usr/bin/env bash
# Shared helpers, sourced by the other scripts (not run directly).
#  - activates the conda env `repro` if it is not active yet
#  - sets persistent cache locations (TORCH_HOME for the LPIPS backbones)
#  - provides `run` (honours DRY_RUN=1) and `die`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=${DRY_RUN:-0}
CONDA_ENV=${CONDA_ENV:-repro}
export TORCH_HOME=${TORCH_HOME:-${HF_HOME:-$HOME/.cache/huggingface}/torch}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}
export PYTHONUNBUFFERED=1
mkdir -p runs/logs

die() { echo "ERROR: $*" >&2; exit 1; }

activate_env() {
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$CONDA_ENV" ]]; then return 0; fi
  local base
  base="$(conda info --base 2>/dev/null || echo /opt/conda)"
  [[ -f "$base/etc/profile.d/conda.sh" ]] || die "conda not found (looked in $base). Are you inside the container?"
  # shellcheck disable=SC1091
  source "$base/etc/profile.d/conda.sh"
  set +u; conda activate "$CONDA_ENV" || die "cannot activate conda env '$CONDA_ENV' (run scripts/setup_env.sh)"; set -u
}

# run CMD...: print and execute, or only print when DRY_RUN=1
run() {
  echo "+ $*"
  if [[ "$DRY_RUN" != "1" ]]; then "$@"; fi
}

timestamp() { date +%Y%m%d_%H%M%S; }
