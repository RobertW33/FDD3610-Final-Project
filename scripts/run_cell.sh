#!/usr/bin/env bash
# run_cell.sh: run one cell of the Table 3 grid on one GPU.
#
# Usage:   scripts/run_cell.sh <task> <target> <method> <prior> <seed>
#            task   : inpainting | sr4
#            target : celebahq | bedroom | church        (dataset being reconstructed)
#            method : ino (authors' method) | dps
#            prior  : celebahq | bedroom | church        (for dps it must equal target)
#          e.g. GPU=1 scripts/run_cell.sh inpainting celebahq ino bedroom 0
# Settings (environment variables):
#   GPU=1            CUDA device index for this cell
#   N_IMAGES=100     number of test images (first N of data/splits/<target>_test100.txt)
#   RUNS_DIR=runs    output root
#   CONFIGS=""       extra YAML overlays (space separated), e.g. configs/smoke.yaml
#   SET=""           extra key=value overrides (space separated), e.g. "ino.num_iters=10"
#   DRY_RUN=1        print the command only
# Runtime (RTX 3090, 100 images): ino about 7-8 h (about 4.5 min/image), dps about 2.5 h (about 85 s/image).
# GPU memory: ino about 7-8 GB, dps about 4 GB.
# Outputs: $RUNS_DIR/<task>/<target>/<method>_<prior>/seed<seed>/ (see scripts/run_experiment.py);
#          console log also in runs/logs/cell_<task>_<target>_<method>_<prior>_s<seed>_<ts>.log
# Safe to rerun: images with saved results are skipped. Exit code 1 if any image failed.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

[[ $# -eq 5 ]] || die "usage: $0 <task> <target> <method> <prior> <seed>"
TASK=$1; TARGET=$2; METHOD=$3; PRIOR=$4; SEED=$5
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
N_IMAGES=${N_IMAGES:-100}
RUNS_DIR=${RUNS_DIR:-runs}
CONFIGS=${CONFIGS:-}
SET=${SET:-}

case "$TASK" in inpainting|sr4) ;; *) die "task must be inpainting or sr4, got '$TASK'";; esac
for d in "$TARGET" "$PRIOR"; do case "$d" in celebahq|bedroom|church) ;; *) die "unknown dataset '$d'";; esac; done
case "$METHOD" in ino|dps) ;; *) die "method must be ino or dps, got '$METHOD'";; esac
[[ "$METHOD" != dps || "$PRIOR" == "$TARGET" ]] || die "DPS uses the in-domain prior: prior must equal target"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "seed must be a non-negative integer"
[[ -f "data/splits/${TARGET}_test100.txt" ]] || die "missing test split; run scripts/download_assets.sh first"

activate_env
LOG="runs/logs/cell_${TASK}_${TARGET}_${METHOD}_${PRIOR}_s${SEED}_$(timestamp).log"

CMD=(python scripts/run_experiment.py --task "$TASK" --target "$TARGET" --method "$METHOD"
     --prior "$PRIOR" --seed "$SEED" --n-images "$N_IMAGES" --runs-dir "$RUNS_DIR")
# shellcheck disable=SC2206
[[ -n "$CONFIGS" ]] && CMD+=(--config $CONFIGS)
# shellcheck disable=SC2206
[[ -n "$SET" ]] && CMD+=(--set $SET)

echo "+ CUDA_VISIBLE_DEVICES=$GPU ${CMD[*]}"
if [[ "$DRY_RUN" == "1" ]]; then exit 0; fi
set +e
CUDA_VISIBLE_DEVICES=$GPU "${CMD[@]}" 2>&1 | grep --line-buffered -v -E "UserWarning|warnings.warn|safetensors|unsafe serialization" | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
if [[ $rc -ne 0 ]]; then
  echo "ERROR: cell $TASK/$TARGET/${METHOD}_$PRIOR/seed$SEED exited with code $rc (log: $LOG)" >&2
  exit "$rc"
fi
