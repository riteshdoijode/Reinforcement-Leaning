#!/bin/bash
# A (rule-based adaptive RTC), 256px rerun: status + resubmit unfinished/held idx 12 (measured), 13 (fixed4).
# usage: bash a_resubmit.sh "0.1 0.22" [mode=full256] [suite=libero_object]   (safe any time; finished eps are skipped)
THRS=${1:-"0.1 0.22"}; MODE=${2:-full256}; TASK=${3:-libero_object}; W=${4:-}   # W: RTC guidance weight (empty = 10)
WT=""; [ -n "$W" ] && WT=w${W}_
cd /scratch/tl5060/rtc_eval
# cancel held A tasks (array idx >= 12, either job name)
for j in $(squeue -r -u $USER -h -o "%i %j %r" | grep -E "run.sbatch|rtcA" | grep -iE "env retrieval|JobHeldAdmin" | awk '{print $1}'); do
  [ "${j##*_}" -ge 12 ] 2>/dev/null && { echo "cancel held $j"; scancel $j; }
done
sleep 2
for T in $THRS; do
  QUEUED=$(squeue -r -u $USER -h -n rtcA$T$WT -o "%i" | sed 's/.*_//')
  # tasks submitted without -J (name run.sbatch) can't be told apart by THR -> treat idx 12/13 as queued for every THR
  QUEUED="$QUEUED
$(squeue -r -u $USER -h -n run.sbatch -o "%i" | sed 's/.*_//' | grep -xE "12|13")"
  TODO=()
  for i in 12 13; do
    D=measured; [ $i == 13 ] && D=fixed4
    f=$MODE/$TASK/rtcadapt${T}_$WT$D/eval_log.jsonl
    n=$( [ -f $f ] && wc -l < $f || echo 0 )
    echo "THR $T idx $i ($D): $n/90"
    if [ "$n" -lt 90 ] && ! grep -qx "$i" <<< "$QUEUED"; then TODO+=($i); fi
  done
  if [ ${#TODO[@]} -gt 0 ]; then L=$(IFS=,; echo "${TODO[*]}")
    echo "submit THR $T idx $L"; sbatch -J rtcA$T$WT --array=$L run.sbatch $MODE $TASK $T $W
  fi
done
squeue -u $USER -o "%.12i %.12j %.8T %.10M %R" | grep -E "rtcA|JOBID"
