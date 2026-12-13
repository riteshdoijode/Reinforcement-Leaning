#!/bin/bash
# Launch follow-up jobs as soon as the run they depend on finishes (run in its own tmux window on the login node).
#   tmux new-window -d -t replan -n chain "bash /gpfs/scratch/rd3761/rl/chain.sh 2>&1 | tee /gpfs/scratch/rd3761/rl/logs/chain.log"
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
launch() { echo "[chain] $(date '+%m-%d %H:%M') start $*"; bash "$R/in_hold.sh" "$@"; }

# (M1 -> M3 crossfade was launched at 00:21)
( wait_done P2; launch $A E2 evalq qgate_B qgate ) &
( wait_done P1; launch $B E1 evalq qgate_A qgate ) &
( wait_done KO; launch $C M4 eval threshold ) &
( wait_done P3; launch $D E3 evalq qgate_nodn qgate_nodn ) &
wait
echo "[chain] $(date '+%m-%d %H:%M') all follow-up jobs launched"
