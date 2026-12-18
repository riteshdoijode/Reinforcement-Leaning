#!/bin/bash
# Cancel env-retrieval-held res256 jobs and resubmit unfinished h (<30 eps). Safe to run any time (resumes).
# usage: bash res256_resubmit.sh [suite] [res]
TASK=${1:-libero_object}; RES=${2:-256}; cd /scratch/tl5060/rtc_eval
for j in $(squeue -r -u $USER -h -n res256.sbatch -o "%i %r" | grep -i "env retrieval" | awk '{print $1}'); do echo "cancel held $j"; scancel $j; done
sleep 2
HS=(1 10 50); QUEUED=$(squeue -r -u $USER -h -n res256.sbatch -o "%i" | sed 's/.*_//'); TODO=()
for i in 0 1 2; do
  f=res$RES/$TASK/sync_h${HS[$i]}_zero/eval_log.jsonl; n=$( [ -f $f ] && wc -l < $f || echo 0 )
  [ "$n" -lt 30 ] && ! grep -qx "$i" <<< "$QUEUED" && TODO+=($i); echo "h=${HS[$i]}: $n/30"
done
if [ ${#TODO[@]} -gt 0 ]; then L=$(IFS=,; echo "${TODO[*]}"); echo "resubmit: $L"; sbatch --array=$L res256.sbatch $TASK $RES; else echo "nothing to resubmit"; fi
