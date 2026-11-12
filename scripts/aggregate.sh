#!/usr/bin/env bash
# aggregate.sh: build the result tables from all finished runs (calls scripts/make_table.py).
#
# Usage:   scripts/aggregate.sh
# Settings: RUNS_DIR=runs, OUT_DIR=results, MAIN_SEED=0, DRY_RUN=1
# Runtime: seconds. No GPU.
# Outputs: results/ (table3_reproduced.tex/.md, per_image_metrics.csv, seed_variability.md,
#          ino_last_iterate.md, compute.md, and table3_reported_vs_reproduced.* once
#          results/table3_reported.yaml exists); log runs/logs/aggregate_<ts>.log
set -euo pipefail
source "$(dirname "$0")/_common.sh"

RUNS_DIR=${RUNS_DIR:-runs}
OUT_DIR=${OUT_DIR:-results}
MAIN_SEED=${MAIN_SEED:-0}
activate_env
LOG="runs/logs/aggregate_$(timestamp).log"
run python scripts/make_table.py --runs-dir "$RUNS_DIR" --out-dir "$OUT_DIR" --main-seed "$MAIN_SEED" 2>&1 | tee "$LOG"
