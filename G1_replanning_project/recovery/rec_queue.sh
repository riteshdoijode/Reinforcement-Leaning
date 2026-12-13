#!/bin/bash
# Run recovery experiments back to back on one hold24 job, in ONE tmux window (REC_q<job>), from the LOGIN node.
#   bash rec_queue.sh <job> <port> <queue_file> [wait_log]
# Each non-empty, non-# line of queue_file is "<ENV=VAL ...> <rec_inner.sh args>", e.g.
#   VIDEO_ENVS=5 FILM_ENVS=0,1,2,3,4 VIDEO_BATCHES=1 videobase base_video5
#   CONDS=push SEED0=1004 EVAL_BATCHES=4 base chunk base36_chunk_s1004
# (srun gets </dev/null: otherwise it reads the rest of the queue file from stdin and the queue stops after one run.)
# If wait_log is given, the queue first waits until that log contains '[rec_hold] done' (the run already on the GPU).
set -euo pipefail
JOB="$1"; PORT="$2"; Q="$3"; WAIT="${4:-}"
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
REC="$ROOT/recovery"
NAME="REC_q${JOB: -3}${QSUFFIX:-}"
QLOG="$REC/logs/${NAME}_$(date +%m%d_%H%M).log"
cat > "$REC/logs/.${NAME}.sh" <<EOF
#!/bin/bash
cd "$REC"
if [ -n "$WAIT" ]; then echo "[queue] waiting for $WAIT"; until grep -q '\[rec_hold\] done' "$WAIT" 2>/dev/null; do sleep 20; done; fi
while IFS= read -r line; do
  line="\${line%%#*}"; [ -z "\${line// /}" ] && continue
  envs=(); args=()
  for w in \$line; do if [ \${#args[@]} -eq 0 ] && [[ "\$w" == *=* ]]; then envs+=("\$w"); else args+=("\$w"); fi; done
  tag="\$(echo "\${args[*]}" | tr ' ' '_')"
  LOG="$REC/logs/REC_q${JOB: -3}_\${tag}_\$(date +%m%d_%H%M).log"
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
