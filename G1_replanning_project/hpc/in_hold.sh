#!/bin/bash
# Run an experiment on an already-booked GPU (a gpu_hold job), in its own tmux window, from the LOGIN node.
# The window survives SSH disconnects: `tmux attach -t replan` to see it again.
#   bash in_hold.sh <hold_jobid> <window_name> <exp.sh args...>
#   bash in_hold.sh 30696681 smoke  smoke
#   bash in_hold.sh 30696972 P1     train qgate_A qgate 5000
#   OUT=$ROOT/eval_shove15 TRAIN_BATCHES=12 bash in_hold.sh <job> S15_P1 trainshove 0.15 s15_qgate_A qgate 5000
set -euo pipefail
JOB="$1"; NAME="$2"; shift 2
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
LOG="$ROOT/logs/${NAME}_$(date +%m%d_%H%M).log"
CMD="srun --jobid $JOB --overlap bash -lc 'cd $ROOT && OUT=${OUT:-$ROOT/eval} NUM_ENVS=${NUM_ENVS:-5} TRAIN_BATCHES=${TRAIN_BATCHES:-16} EVAL_BATCHES=${EVAL_BATCHES:-4} bash $ROOT/replan_inner.sh $*' 2>&1 | tee $LOG; echo '[in_hold] done' | tee -a $LOG; exec bash"
tmux has-session -t replan 2>/dev/null || tmux new-session -d -s replan -c "$ROOT"
tmux new-window -d -t replan -n "$NAME" -c "$ROOT" "$CMD"
echo "started '$*' on hold job $JOB in tmux window replan:$NAME (log: $LOG)"
