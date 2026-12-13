#!/bin/bash
# Run recovery experiments back to back on one hold24 job, in ONE tmux window (SCH_q<job>), from the LOGIN node.
#   bash rec_queue.sh <job> <port> <queue_file> [wait_log]
# Each non-empty, non-# line of queue_file is "<ENV=VAL ...> <rec_inner.sh args>", e.g.
#   VIDEO_ENVS=5 FILM_ENVS=0,1,2,3,4 VIDEO_BATCHES=1 videobase base_video5
#   CONDS=push SEED0=1004 EVAL_BATCHES=4 base chunk base36_chunk_s1004
# (srun gets </dev/null: otherwise it reads the rest of the queue file from stdin and the queue stops after one run.)
# A line "CP <src> <dst>" copies a file under out/ (plus its .json), e.g. a Q-table snapshot mid-training.
# A line "WAIT <log glob>" waits until that log contains '[rec_hold] done' before the next line runs.
# If wait_log is given, the queue first waits until that log contains '[rec_hold] done' (the run already on the GPU).
set -euo pipefail
JOB="$1"; PORT="$2"; Q="$3"; WAIT="${4:-}"
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
REC="$ROOT/recovery_scheduler"
NAME="SCH_q${JOB: -3}${QSUFFIX:-}"
QLOG="$REC/logs/${NAME}_$(date +%m%d_%H%M).log"
cat > "$REC/logs/.${NAME}.sh" <<EOF
#!/bin/bash
cd "$REC"
if [ -n "$WAIT" ]; then echo "[queue] waiting for $WAIT"; until grep -q '\[rec_hold\] done' "$WAIT" 2>/dev/null; do sleep 20; done; fi
while IFS= read -r line; do
  line="\${line%%#*}"; [ -z "\${line// /}" ] && continue
  if [[ "\$line" == WAIT\ * ]]; then  # "WAIT <log glob>": wait until that run has finished (its log says done)
    w="\${line#WAIT }"; echo "[queue] \$(date +%H:%M) waiting for \$w"
    until grep -qs '\[rec_hold\] done' \$w; do sleep 30; done; continue
  fi
  if [[ "\$line" == CP\ * ]]; then  # "CP <src> <dst>" (paths under out/): snapshot a Q-table, e.g. mid-training
    read -r _ a b <<< "\$line"; cp -v "$REC/out/\$a" "$REC/out/\$b"; cp -v "$REC/out/\${a%.npz}.json" "$REC/out/\${b%.npz}.json" || true; continue
  fi
  envs=(); args=()
  for w in \$line; do if [ \${#args[@]} -eq 0 ] && [[ "\$w" == *=* ]]; then envs+=("\$w"); else args+=("\$w"); fi; done
  tag="\$(echo "\${args[*]}" | tr ' /' '__')"  # no '/' in log names (a Q-table path broke this at 03:00)
  LOG="$REC/logs/SCH_q${JOB: -3}_\${tag}_\$(date +%m%d_%H%M).log"
  echo "[queue] \$(date +%H:%M) start: \${envs[*]} \${args[*]} (log \$LOG)"
  srun --jobid $JOB --overlap bash -lc "cd $ROOT && PORT=$PORT REC=$REC OUT=$REC/out \${envs[*]} bash $REC/rec_inner.sh \${args[*]}" < /dev/null > "\$LOG" 2>&1 || echo "[queue] FAILED: \${args[*]}"
  echo "[rec_hold] done" >> "\$LOG"
  echo "[queue] \$(date +%H:%M) done: \${args[*]}"
done < "$Q"
echo "[queue] all done"
EOF
chmod +x "$REC/logs/.${NAME}.sh"
tmux has-session -t replan 2>/dev/null || tmux new-session -d -s replan -c "$REC"
tmux new-window -d -t replan -n "$NAME" -c "$REC" "bash $REC/logs/.${NAME}.sh 2>&1 | tee $QLOG; exec bash"
echo "queue $Q on job $JOB (port $PORT) in tmux window replan:$NAME (log: $QLOG)"
