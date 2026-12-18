#!/bin/bash
# pilot status + deadline-model prediction per setting. usage: bash pilot_check.sh [fix]
cd /scratch/tl5060/rtc_eval; source /scratch/tl5060/lerobot/.venv/bin/activate
TAGS=(d4_td4 d4_td5 d4_td6 d0_td3 d0_td4 d0_td5)
echo "== queue (pilot)"; squeue -u $USER -o "%.10i %.12j %.8T %.10M %R" | grep -E "JOBID|pilot"
for i in 0 1 2 3 4 5; do T=${TAGS[$i]}; D=$( [[ $T == d0* ]] && echo 0 || echo 4 )
  f=$(ls pilot/$T/*/eval_log.jsonl 2>/dev/null | head -1); n=$( [ -n "$f" ] && wc -l < $f || echo 0 )
  echo; echo "######## [$i] $T  ($n/50 eps)"
  [ "$n" -gt 0 ] && python tc_rho.py pilot/$T --d $D --h 24 2>&1 | grep -E "^\| async|S_ok|F\(x\)|window|G_pred|upper"
  if [ "$1" == "fix" ] && [ "$n" -lt 50 ]; then
    J=$(squeue -u $USER -h -r -n pilot.sbatch -o "%i %T %r" | awk -v i="_$i" '$1 ~ i"$"')
    if echo "$J" | grep -q -i "held"; then scancel ${J%% *}; J=""; echo "[$i] held -> cancelled"; fi
    [ -z "$J" ] && sbatch --array=$i pilot.sbatch && echo "[$i] resubmitted"
  fi
done
