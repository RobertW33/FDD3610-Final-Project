#!/usr/bin/env bash
# status.sh: report, per cell, how many images are done, which failed, and the remaining time.
#
# Usage:   scripts/status.sh                    # cells with 100 expected images
#          N_EXPECT=20 scripts/status.sh        # e.g. for the extra-seed cells
#          WORKERS=7 scripts/status.sh          # wall-clock estimate for 7 parallel workers
# Settings: RUNS_DIR=runs, N_EXPECT=100, WORKERS=<number of GPUs listed in GPUS, default 1>
# Runtime: seconds. No GPU. Output to the terminal and runs/logs/status_<ts>.log.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

RUNS_DIR=${RUNS_DIR:-runs}
N_EXPECT=${N_EXPECT:-100}
if [[ -n "${GPUS:-}" ]]; then IFS=',' read -r -a _g <<< "$GPUS"; WORKERS=${WORKERS:-${#_g[@]}}; fi
WORKERS=${WORKERS:-1}
activate_env
run python scripts/status.py --runs-dir "$RUNS_DIR" --n-expect "$N_EXPECT" --workers "$WORKERS" \
  | tee "runs/logs/status_$(timestamp).log"
