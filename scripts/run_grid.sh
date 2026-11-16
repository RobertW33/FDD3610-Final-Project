#!/usr/bin/env bash
# run_grid.sh: run all 24 cells of Table 3 (2 tasks x 3 targets x {DPS, ours with 3 priors}) for the
# chosen seeds, spread over several GPUs through a shared work queue.
#
# Usage:
#   GPUS=1,3,4,5,6,7 scripts/run_grid.sh                   # foreground
#   GPUS=1,3,4,5,6,7 BACKGROUND=1 scripts/run_grid.sh      # detached with nohup; prints the log path
#   IMPORTANT: launch the container itself inside tmux on the host (README section 3). nohup only
#   survives the shell inside the container closing; if the container was started from a plain SSH
#   shell and the connection drops, the container stops and all jobs in it die.
#   DRY_RUN=1 scripts/run_grid.sh                          # list the cell commands only
#   Run it INSIDE the container: a preflight check stops at once if the conda env or a GPU is missing.
#
# Settings (environment variables):
#   GPUS=0               comma-separated GPU indices; one worker per GPU slot
#   JOBS_PER_GPU=1       workers per GPU (an INO cell needs about 8 GB, so 2 fit on a 24 GB card)
#   SEEDS="0"            seeds run on N_IMAGES images (the full grid)
#   N_IMAGES=100         images per cell for SEEDS
#   EXTRA_SEEDS="1 2"    additional seeds, run after SEEDS, on EXTRA_N_IMAGES images
#   EXTRA_N_IMAGES=20    (set to 100 for a full 3-seed grid; set EXTRA_SEEDS="" to skip)
#   TASKS="inpainting sr4"  TARGETS="celebahq bedroom church"   restrict the grid
#   RUNS_DIR=runs        output root
#   MAX_CONSEC_FAIL=3    a worker stops after this many failed cells in a row
#
# Runtime (RTX 3090, 1 job/GPU): one seed on 100 images is about 140 GPU-hours
#   (18 INO cells x about 7.5 h + 6 DPS cells x about 2.4 h), so about 20 h on 7 GPUs.
#   Each extra seed on 20 images adds about 28 GPU-hours.
# GPU memory: about 8 GB per INO worker, about 4 GB per DPS worker.
# Outputs: per-cell directories under $RUNS_DIR/<task>/<target>/<method>_<prior>/seed<k>/;
#          grid log runs/logs/grid_<ts>.log; per-cell logs runs/logs/cell_*.log.
# Safe to rerun after an interruption: finished images are skipped. Check progress with scripts/status.sh.
# Failed cells are listed at the end and the script exits with code 1.
set -euo pipefail
source "$(dirname "$0")/_common.sh"

GPUS=${GPUS:-0}
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
SEEDS=${SEEDS:-0}
N_IMAGES=${N_IMAGES:-100}
EXTRA_SEEDS=${EXTRA_SEEDS-1 2}
EXTRA_N_IMAGES=${EXTRA_N_IMAGES:-20}
TASKS=${TASKS:-inpainting sr4}
TARGETS=${TARGETS:-celebahq bedroom church}
PRIORS="celebahq bedroom church"
RUNS_DIR=${RUNS_DIR:-runs}
BACKGROUND=${BACKGROUND:-0}
export RUNS_DIR

TS=$(timestamp)
LOG="runs/logs/grid_${TS}.log"

if [[ "$BACKGROUND" == "1" && "$DRY_RUN" != "1" ]]; then
  BACKGROUND=0 nohup "$0" "$@" > "$LOG.nohup" 2>&1 &
  echo "grid started in background, PID $!"
  echo "  follow:   tail -f $LOG.nohup"
  echo "  progress: scripts/status.sh"
  echo "  stop:     kill $!   (then rerun the same command later to resume)"
  exit 0
fi
exec > >(tee -a "$LOG") 2>&1

# ---- build the queue: "seed n_images task target method prior"; INO cells first (longest)
QDIR="runs/logs/grid_${TS}_queue"; mkdir -p "$QDIR"
Q="$QDIR/queue.txt"; : > "$Q"
add_cells() {  # seed n_images
  local s=$1 n=$2
  for task in $TASKS; do for tgt in $TARGETS; do for pr in $PRIORS; do
    echo "$s $n $task $tgt ino $pr" >> "$Q"; done; done; done
  for task in $TASKS; do for tgt in $TARGETS; do
    echo "$s $n $task $tgt dps $tgt" >> "$Q"; done; done
}
for s in $SEEDS; do add_cells "$s" "$N_IMAGES"; done
for s in $EXTRA_SEEDS; do add_cells "$s" "$EXTRA_N_IMAGES"; done
NCELLS=$(wc -l < "$Q")
echo "grid: $NCELLS cells, GPUS=$GPUS JOBS_PER_GPU=$JOBS_PER_GPU SEEDS='$SEEDS'(n=$N_IMAGES) EXTRA_SEEDS='$EXTRA_SEEDS'(n=$EXTRA_N_IMAGES)"

if [[ "$DRY_RUN" == "1" ]]; then
  while read -r s n task tgt m pr; do
    N_IMAGES=$n DRY_RUN=1 "$REPO_ROOT/scripts/run_cell.sh" "$task" "$tgt" "$m" "$pr" "$s"
  done < "$Q"
  exit 0
fi

# ---- preflight: fail once, loudly, instead of failing every cell
activate_env
NVIS=$(python -c "import torch; print(torch.cuda.device_count())" 2>&1 | tail -n 1) \
  || die "python/torch check failed in env '$CONDA_ENV': $NVIS"
[[ "$NVIS" =~ ^[0-9]+$ ]] || die "could not count GPUs: $NVIS"
IFS=',' read -r -a GPU_LIST <<< "$GPUS"
for gpu in "${GPU_LIST[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && "$gpu" -lt "$NVIS" ]] || die "GPU '$gpu' is not visible here (torch sees $NVIS GPUs, indices 0..$((NVIS - 1))). If the container was launched with GPUS=..., indices are renumbered from 0 inside it."
done
echo "preflight ok: env '$CONDA_ENV', torch sees $NVIS GPUs"

MAX_CONSEC_FAIL=${MAX_CONSEC_FAIL:-3}

pop() {  # atomically take the first line of the queue
  local line
  {
    flock 9
    line=$(head -n 1 "$Q")
    [[ -n "$line" ]] && sed -i '1d' "$Q"
  } 9>"$Q.lock"
  echo "$line"
}

worker() {  # gpu slot
  local gpu=$1 slot=$2 line consec=0
  local wlog="$QDIR/worker_gpu${gpu}_${slot}.log"
  while true; do
    line=$(pop)
    [[ -z "$line" ]] && break
    read -r s n task tgt m pr <<< "$line"
    echo "[gpu $gpu/$slot] START $task $tgt ${m}_$pr seed$s (n=$n)"
    if GPU=$gpu N_IMAGES=$n "$REPO_ROOT/scripts/run_cell.sh" "$task" "$tgt" "$m" "$pr" "$s" >> "$wlog" 2>&1; then
      echo "[gpu $gpu/$slot] DONE  $task $tgt ${m}_$pr seed$s"
      consec=0
    else
      echo "[gpu $gpu/$slot] FAIL  $task $tgt ${m}_$pr seed$s (worker log: $wlog). Last lines:"
      tail -n 5 "$wlog" | sed "s/^/[gpu $gpu/$slot]   | /"
      echo "$line" >> "$QDIR/failed.txt"
      consec=$((consec + 1))
      if [[ $consec -ge $MAX_CONSEC_FAIL ]]; then
        echo "[gpu $gpu/$slot] STOP: $consec failures in a row; this worker quits (fix the error, then rerun)"
        break
      fi
    fi
  done
}

pids=()
for gpu in "${GPU_LIST[@]}"; do
  for ((j = 0; j < JOBS_PER_GPU; j++)); do
    worker "$gpu" "$j" &
    pids+=($!)
    sleep 2
  done
done
trap 'echo "interrupted: stopping workers"; kill "${pids[@]}" 2>/dev/null; pkill -P $$ 2>/dev/null; exit 130' INT TERM
wait "${pids[@]}"

if [[ -s "$Q" ]]; then
  echo "NOT FINISHED: $(wc -l < "$Q") cells were never started (workers stopped after repeated failures):"
  cat "$Q"
fi
if [[ -s "$QDIR/failed.txt" ]]; then
  echo "FINISHED WITH FAILURES ($(wc -l < "$QDIR/failed.txt") cells):"
  cat "$QDIR/failed.txt"
  echo "rerun the same command to retry (finished images are skipped)."
  exit 1
fi
echo "grid finished: all $NCELLS cells done. Next: scripts/aggregate.sh"
