#!/bin/bash
# Re-submit main-run indices (0-11) that are unfinished (<90 eps) and not queued/running. Held ones are cancelled first.
# usage: bash resubmit.sh [suite] [mode: full|full256]     (safe to run any time; finished episodes are skipped)
TASK=${1:-libero_object}; MODE=${2:-full}; cd /scratch/tl5060/rtc_eval
for j in $(squeue -r -u $USER -h -n run.sbatch -o "%i %r" | grep -i "env retrieval" | awk '{print $1}'); do
  [ "${j##*_}" -le 11 ] 2>/dev/null && { echo "cancel held $j"; scancel $j; }
done
sleep 2
METHODS=(sync sync async rtc rtc sync sync async rtc rtc sync sync); HS=(50 8 8 8 0 50 8 8 8 0 50 8)
DELAYS=(measured measured measured measured measured fixed4 fixed4 fixed4 fixed4 fixed4 zero zero)
QUEUED=$(squeue -r -u $USER -h -n run.sbatch -o "%i" | sed 's/.*_//')
TODO=()
for i in $(seq 0 11); do
  f=$MODE/$TASK/${METHODS[$i]}_h${HS[$i]}_${DELAYS[$i]}/eval_log.jsonl
  n=$( [ -f $f ] && wc -l < $f || echo 0 )
  if [ "$n" -lt 90 ] && ! grep -qx "$i" <<< "$QUEUED"; then TODO+=($i); fi
  echo "idx $i: $n/90"
done
if [ ${#TODO[@]} -gt 0 ]; then L=$(IFS=,; echo "${TODO[*]}"); echo "resubmit: $L"; sbatch --array=$L run.sbatch $MODE $TASK
else echo "nothing to resubmit"; fi
