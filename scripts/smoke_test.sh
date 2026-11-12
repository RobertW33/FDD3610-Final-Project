#!/usr/bin/env bash
# smoke_test.sh: run the unit tests, then all 24 configurations end to end on a few images with
# very few steps (10 INO iterations / 10 DPS steps), to check that everything runs. NOT results.
#
# Usage:   GPU=1 scripts/smoke_test.sh
# Settings: GPU=0 (CUDA device), N_IMAGES=2, DRY_RUN=1 (print commands only)
# Runtime: about 5-8 min on one RTX 3090 (mostly model loading). GPU memory: about 8 GB.
# Outputs: runs/smoke/<task>/<target>/<method>_<prior>/seed0/ (deleted and recreated each time);
#          log runs/logs/smoke_<ts>.log
set -euo pipefail
source "$(dirname "$0")/_common.sh"

GPU=${GPU:-0}
N_IMAGES=${N_IMAGES:-2}
LOG="runs/logs/smoke_$(timestamp).log"
exec > >(tee -a "$LOG") 2>&1
activate_env

echo "== unit tests"
run python -m pytest -q tests

echo "== 24 configurations, $N_IMAGES images, 10 steps"
[[ "$DRY_RUN" == "1" ]] || rm -rf runs/smoke
fails=0
for task in inpainting sr4; do
  for tgt in celebahq bedroom church; do
    for pr in celebahq bedroom church; do
      GPU=$GPU N_IMAGES=$N_IMAGES RUNS_DIR=runs/smoke CONFIGS=configs/smoke.yaml \
        "$REPO_ROOT/scripts/run_cell.sh" "$task" "$tgt" ino "$pr" 0 | grep -E "PSNR|FAILED|ERROR" || fails=$((fails + 1))
    done
    GPU=$GPU N_IMAGES=$N_IMAGES RUNS_DIR=runs/smoke CONFIGS=configs/smoke.yaml \
      "$REPO_ROOT/scripts/run_cell.sh" "$task" "$tgt" dps "$tgt" 0 | grep -E "PSNR|FAILED|ERROR" || fails=$((fails + 1))
  done
done
[[ "$DRY_RUN" == "1" ]] && exit 0

n_done=$(find runs/smoke -path '*per_image/*.json' | wc -l)
n_fail=$(find runs/smoke -path '*failed/*.txt' | wc -l)
echo "== smoke test: $n_done / $((24 * N_IMAGES)) images done, $n_fail failed images, $fails failed cells"
[[ $n_done -eq $((24 * N_IMAGES)) && $n_fail -eq 0 && $fails -eq 0 ]] || die "smoke test FAILED (log: $LOG)"
echo "smoke test PASSED (low metrics are expected with 10 steps). log: $LOG"
