#!/bin/bash
# 15 cm force-shove runs (2026-12-09). Runs on the LOGIN node in tmux (session `replan`):
#   tmux new-window -d -t replan -n chainS15 "bash /gpfs/scratch/rd3761/rl/chain_shove15.sh 2>&1 | tee -a /gpfs/scratch/rd3761/rl/logs/chainS15.log"
# 1) waits for the first of the s15 GPU holds to start and runs the smoke test on it;
# 2) stops if check_shove_smoke.py fails (nothing else is launched);
# 3) otherwise hands out the runs below, one sim per GPU, to holds as they start or become free
#    (a gate's eval waits for its training); 4) releases the holds when everything has finished.
# All outputs go to $OUT (default /gpfs/scratch/rd3761/rl/eval_shove15, separate from eval/).
# Knobs (env): OUT, TRAIN_BATCHES (12), EVAL_BATCHES (4), HOLDS, DIST, PFX (window-name prefix, S15_),
#   TAG (run-label prefix, s15), SKIP_SMOKE, NO_RELEASE (1 = leave the holds running at the end).
# Long run (2026-12-09 evening, user: 3x training, 2.5x eval, their 10 hold24 jobs, don't release):
#   HOLDS="30764670 ... 30764679" OUT=$R/eval_shove15_long TRAIN_BATCHES=36 EVAL_BATCHES=10 DIST=tp0.15 \
#   SKIP_SMOKE=1 PFX=L15_ TAG=s15L NO_RELEASE=1 bash chain_shove15.sh
R=${ROOT:-/gpfs/scratch/$USER/rl}
export OUT=${OUT:-$R/eval_shove15} TRAIN_BATCHES=${TRAIN_BATCHES:-12} EVAL_BATCHES=${EVAL_BATCHES:-4} NUM_ENVS=5
HOLDS=(${HOLDS:-30757926 30757927 30757928 30757929})
PFX=${PFX:-S15_}       # window (and log) names must be new: an old log with the same name counts as finished
TAG=${TAG:-s15}
NO_RELEASE=${NO_RELEASE:-0}
D=${DIST:-0.15}
SMOKE=${SMOKE:-S15_smoke}            # window name of the smoke run (change it for a re-try after tuning)
SKIP_SMOKE=${SKIP_SMOKE:-0}          # 1 = a smoke run already passed

# name | dependency (window that must finish successfully first, or -) | exp.sh args
TASKS=(
  "${PFX}P1|-|trainshove $D ${TAG}_qgate_A qgate 5000"
  "${PFX}P2|-|trainshove $D ${TAG}_qgate_B qgate 6000"
  "${PFX}P3|-|trainshove $D ${TAG}_qgate_nodn qgate_nodn 7000"
  "${PFX}K|-|shove $D keeponly ${TAG}_keeponly"
  "${PFX}EA|${PFX}P1|shove $D qgate:${TAG}_qgate_A ${TAG}_qgate_A"
  "${PFX}EB|${PFX}P2|shove $D qgate:${TAG}_qgate_B ${TAG}_qgate_B"
  "${PFX}EN|${PFX}P3|shove $D qgate_nodn:${TAG}_qgate_nodn ${TAG}_qgate_nodn"
  "${PFX}M1|-|shove $D chunk ${TAG}_chunk"
  "${PFX}T99|-|shove $D dntrig:2.8981 ${TAG}_T99"
  "${PFX}oldA|-|shove $D qgate:old_qgate_A ${TAG}_old_qgate_A"
)

log() { echo "[chainS15] $(date '+%m-%d %H:%M') $*"; }
running() { [ "$(squeue -h -j "$1" -o %T 2>/dev/null)" = RUNNING ]; }
newest_log() { ls -t "$R"/logs/"$1"_[0-9]*.log 2>/dev/null | head -1; }
ended() { local f; f=$(newest_log "$1"); [ -n "$f" ] && grep -q "\[in_hold\] done" "$f"; }
succeeded() { local f; f=$(newest_log "$1"); [ -n "$f" ] && grep -qE "\[inner\] .* finished:" "$f"; }
launch() {  # launch <hold> <window> <exp.sh args...>
  local h="$1" w="$2"; shift 2
  log "start $w on hold $h: $*"
  bash "$R/in_hold.sh" "$h" "$w" "$@"
  sleep 90  # let the log file appear before anyone polls it
}

declare -A BUSY STATUS   # BUSY[hold] = window running there; STATUS[window] = launched|ok|failed|skipped

# ---- 1) smoke test on the first hold that starts
if [ "$SKIP_SMOKE" != 1 ]; then
  log "waiting for a GPU hold to start: ${HOLDS[*]}"
  while :; do
    for h in "${HOLDS[@]}"; do running "$h" && { SH=$h; break 2; }; done
    sleep 60
  done
  launch "$SH" "$SMOKE" shovesmoke "$D"
  until ended "$SMOKE"; do sleep 60; done
  if ! succeeded "$SMOKE"; then log "SMOKE FAILED: the run crashed, see $(newest_log "$SMOKE")"; exit 1; fi
  if ! python3 "$R/check_shove_smoke.py" "$OUT/eval_shovesmoke" "$D"; then
    log "SMOKE FAILED: criteria not met (see above). Nothing else launched; holds left running for tuning."
    exit 1
  fi
  log "SMOKE PASSED"
fi

# ---- 2) hand out the runs
pending() { local t n; for t in "${TASKS[@]}"; do n=${t%%|*}; [ -z "${STATUS[$n]:-}" ] && return 0; done; return 1; }
mark_skips() {  # a task whose dependency failed (or was skipped) is skipped
  local t n dep changed=1
  while [ $changed = 1 ]; do
    changed=0
    for t in "${TASKS[@]}"; do
      IFS='|' read -r n dep _ <<< "$t"
      [ -n "${STATUS[$n]:-}" ] || [ "$dep" = - ] && continue
      case "${STATUS[$dep]:-}" in failed|skipped) STATUS[$n]=skipped; changed=1; log "skip $n: $dep did not succeed" ;; esac
    done
  done
}
next_task() {  # first task not started whose dependency succeeded (no side effects: called in a subshell)
  local t n dep
  for t in "${TASKS[@]}"; do
    IFS='|' read -r n dep _ <<< "$t"
    [ -n "${STATUS[$n]:-}" ] && continue
    if [ "$dep" = - ] || [ "${STATUS[$dep]:-}" = ok ]; then echo "$t"; return 0; fi
  done
  return 1
}
while :; do
  # bookkeeping: finished windows free their hold
  for h in "${!BUSY[@]}"; do
    w=${BUSY[$h]}
    if ended "$w"; then
      if succeeded "$w"; then STATUS[$w]=ok; log "$w finished OK"; else STATUS[$w]=failed; log "$w FAILED: $(newest_log "$w")"; fi
      unset "BUSY[$h]"
    fi
  done
  mark_skips
  # give work to idle running holds
  for h in "${HOLDS[@]}"; do
    [ -n "${BUSY[$h]:-}" ] && continue
    running "$h" || continue
    t=$(next_task) || break
    IFS='|' read -r n _ args <<< "$t"
    STATUS[$n]=launched; BUSY[$h]=$n
    # shellcheck disable=SC2086
    launch "$h" "$n" $args
  done
  if ! pending && [ ${#BUSY[@]} -eq 0 ]; then break; fi
  sleep 60
done
for t in "${TASKS[@]}"; do n=${t%%|*}; log "result $n: ${STATUS[$n]:-?}"; done
if [ "$NO_RELEASE" = 1 ]; then
  log "ALL DONE; holds left running (NO_RELEASE=1): ${HOLDS[*]}"
else
  log "ALL DONE; releasing holds ${HOLDS[*]}"
  scancel "${HOLDS[@]}"
fi
