#!/usr/bin/env bash
# run_pilot.sh: the pilot (CLAUDE.md sec. 8 step 7). Full settings (1000 INO iterations / 1000 DPS
# steps) on the first 10 test images of CelebA-HQ inpainting, for ours with the CelebA-HQ prior and
# for DPS. The results go into the main runs/ tree, so the full grid reuses them later.
#
# Usage:   GPUS=1,2 scripts/run_pilot.sh            # the two cells in parallel on GPUs 1 and 2
#          GPUS=1 scripts/run_pilot.sh              # one after the other on GPU 1
# Settings: GPUS=0, N_IMAGES=10, SEED=0, DRY_RUN=1
# Runtime (RTX 3090): ours about 45 min (about 4.5 min/image), DPS about 15 min. GPU memory about 8 GB.
# Outputs: runs/inpainting/celebahq/{ino_celebahq,dps_celebahq}/seed0/; log runs/logs/pilot_<ts>.log
set -euo pipefail
source "$(dirname "$0")/_common.sh"

GPUS=${GPUS:-0}
N_IMAGES=${N_IMAGES:-10}
SEED=${SEED:-0}
LOG="runs/logs/pilot_$(timestamp).log"
exec > >(tee -a "$LOG") 2>&1

IFS=',' read -r -a G <<< "$GPUS"
G1=${G[0]}; G2=${G[1]:-${G[0]}}
CELLS=("inpainting celebahq ino celebahq" "inpainting celebahq dps celebahq")

if [[ "$G1" != "$G2" && "$DRY_RUN" != "1" ]]; then
  GPU=$G1 N_IMAGES=$N_IMAGES "$REPO_ROOT/scripts/run_cell.sh" ${CELLS[0]} "$SEED" & p1=$!
  GPU=$G2 N_IMAGES=$N_IMAGES "$REPO_ROOT/scripts/run_cell.sh" ${CELLS[1]} "$SEED" & p2=$!
  rc=0; wait $p1 || rc=1; wait $p2 || rc=1
else
  rc=0
  # shellcheck disable=SC2086
  GPU=$G1 N_IMAGES=$N_IMAGES "$REPO_ROOT/scripts/run_cell.sh" ${CELLS[0]} "$SEED" || rc=1
  # shellcheck disable=SC2086
  GPU=$G1 N_IMAGES=$N_IMAGES "$REPO_ROOT/scripts/run_cell.sh" ${CELLS[1]} "$SEED" || rc=1
fi
[[ "$DRY_RUN" == "1" ]] && exit 0
[[ $rc -eq 0 ]] || die "pilot had failures (log: $LOG)"
echo "pilot finished. Summary:"
N_EXPECT=$N_IMAGES "$REPO_ROOT/scripts/status.sh"
echo "log: $LOG"
