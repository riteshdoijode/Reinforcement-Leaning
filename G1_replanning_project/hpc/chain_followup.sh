#!/bin/bash
# Follow-up chain (2026-12-08): start the Test 1 proximity-variant runs as GPU slots free up.
#   tmux new-window -d -t replan -n chainF "bash /gpfs/scratch/rd3761/rl/chain_followup.sh 2>&1 | tee /gpfs/scratch/rd3761/rl/logs/chainF.log"
R=/gpfs/scratch/$USER/rl
A=30696681; B=30696972; C=30696973; D=30696974

wait_done() {  # wait until the newest log of tmux window $1 says the run finished
  local f
  while true; do
    f=$(ls -t "$R"/logs/"$1"_[0-9]*.log 2>/dev/null | head -1)
    [ -n "$f" ] && grep -qE "\[inner\] .* finished:" "$f" && return 0
    sleep 60
  done
}
launch() { echo "[chainF] $(date '+%m-%d %H:%M') start $*"; bash "$R/in_hold.sh" "$@"; }

( wait_done L_always; launch $C P_T99 lastprox dntrig:2.8981 T99 ) &
( wait_done L_chunk; launch $A P_chunk lastprox chunk ) &
wait
echo "[chainF] $(date '+%m-%d %H:%M') all follow-up jobs launched"
