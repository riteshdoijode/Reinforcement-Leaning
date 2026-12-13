#!/bin/bash
# SCHEDULER COPY (2026-12-10) of recovery/rec_hold.sh, a copy of in_hold.sh: run a recovery experiment on an already-booked GPU (hold24 job), in its own tmux
# window SCH_<name> of session `replan`, from the LOGIN node. Logs go to $REC/logs.
#   PORT=6471 bash rec_hold.sh 30764677 smoke smoke
#   PORT=6472 EVAL_BATCHES=4 bash rec_hold.sh 30764678 evalC eval chunk rec_chunk
set -euo pipefail
JOB="$1"; NAME="SCH_$2"; shift 2
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
REC="$ROOT/recovery_scheduler"
mkdir -p "$REC/logs"
LOG="$REC/logs/${NAME}_$(date +%m%d_%H%M).log"
ENVS="PORT=${PORT:?set PORT} REC=$REC OUT=${OUT:-$REC/out} NUM_ENVS=${NUM_ENVS:-5} EVAL_BATCHES=${EVAL_BATCHES:-4} TRAIN_BATCHES=${TRAIN_BATCHES:-30} EPISODE_S=${EPISODE_S:-36} VIDEO_BATCHES=${VIDEO_BATCHES:-3} CONDS=${CONDS:-nominal,push} SEED0=${SEED0:-1000} SMOKE_SUFFIX=${SMOKE_SUFFIX:-} PUSH_T=${PUSH_T:-25} VIDEO_ENVS=${VIDEO_ENVS:-1} FILM_ENVS=${FILM_ENVS:-0} REC_EXTRA='${REC_EXTRA:-}'"
CMD="srun --jobid $JOB --overlap bash -lc \"cd $ROOT && $ENVS bash $REC/rec_inner.sh $*\" 2>&1 | tee $LOG; echo '[rec_hold] done' | tee -a $LOG; exec bash"
tmux has-session -t replan 2>/dev/null || tmux new-session -d -s replan -c "$REC"
tmux new-window -d -t replan -n "$NAME" -c "$REC" "$CMD"
echo "started '$*' on hold job $JOB (port ${PORT}) in tmux window replan:$NAME (log: $LOG)"
