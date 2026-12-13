#!/bin/bash
# Stop each scheduler training (my own srun processes on the login node) once its Q-table has been saved after
# CUT batches (default 24 = 120 episodes). The tmux window then writes '[rec_hold] done', which releases the queued
# test of that scheduler. Run in tmux:  tmux new-window -d -t replan -n SCH_cut "bash cut_training.sh 2>&1 | tee logs/SCH_cut.log; exec bash"
CUT=${CUT:-24}
L=/gpfs/scratch/rd3761/rl/recovery_scheduler/logs
for t in ${RUNS:-A B C D E F}; do
  (
    f=$(ls $L/SCH_train${t}_*.log | head -1)
    until [ "$(grep -c 'sched Q updates' $f)" -ge "$CUT" ] || grep -q '\[rec_hold\] done' $f; do sleep 15; done
    if grep -q '\[rec_hold\] done' $f; then echo "[cut] $(date +%H:%M) $t already finished"; exit 0; fi
    for p in $(pgrep -u $USER -f "rec_inner.sh strain $t "); do
      [ "$(ps -o comm= -p $p)" = srun ] && { echo "[cut] $(date +%H:%M) $t: $CUT batches saved, stopping srun $p"; kill -TERM $p; }
    done
  ) &
done
wait
echo "[cut] all done"
