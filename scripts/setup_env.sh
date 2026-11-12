#!/usr/bin/env bash
# setup_env.sh: create (or update) the conda env `repro` from environment.yml, check that
# PyTorch sees the GPU, and write the full environment locks (conda-lock.txt, requirements-lock.txt).
#
# Usage:   scripts/setup_env.sh
#   Inside the Docker image the env already exists; then this only verifies it and refreshes the locks.
#   Set FORCE_UPDATE=1 to run `conda env update` even if the env exists.
# Runtime: < 1 min if the env exists, 10-20 min to create it. No GPU memory needed.
# Outputs: conda-lock.txt, requirements-lock.txt (repo root); log in runs/logs/setup_env_<ts>.log
set -euo pipefail
source "$(dirname "$0")/_common.sh"

FORCE_UPDATE=${FORCE_UPDATE:-0}
LOG="runs/logs/setup_env_$(timestamp).log"
exec > >(tee -a "$LOG") 2>&1

base="$(conda info --base)"
if [[ ! -d "$base/envs/$CONDA_ENV" ]]; then
  run conda env create -f environment.yml -n "$CONDA_ENV"
elif [[ "$FORCE_UPDATE" == "1" ]]; then
  run conda env update -f environment.yml -n "$CONDA_ENV" --prune
else
  echo "conda env '$CONDA_ENV' exists (FORCE_UPDATE=1 to update)"
fi
activate_env

run python - <<'EOF'
import torch, diffusers
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(),
      "diffusers", diffusers.__version__)
if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch does not see a GPU (check --gpus / NVIDIA Container Toolkit)")
for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
EOF

if [[ "$DRY_RUN" != "1" ]]; then
  conda list --explicit -n "$CONDA_ENV" > conda-lock.txt
  pip freeze --exclude-editable > requirements-lock.txt
  echo "wrote conda-lock.txt and requirements-lock.txt"
fi
echo "log: $LOG"
