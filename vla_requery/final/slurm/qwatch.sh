#!/bin/bash
# λ-sweep watchdog for the Q scheduler (safe to run any time; training/eval resume from saved episodes).
#  1) cancel held q jobs ("user env retrieval failed")  2) resubmit unfinished train seeds not in queue
#  3) when all 3 seeds of a λ have 200 train eps, submit its eval (λ=0.1: idx 0-5, others: 0-2 measured only)
BINS=0.08,0.2; NEP=200; LAMS="0 0.01 0.03 0.1 0.3 1.0"
# 256px rerun: bash qwatch.sh 256 "<lams>"   (dirs qtrain256/, full256/; job names qT256_<lam>)
RES=${1:-360}; [[ -n $2 ]] && LAMS=$2; W=${3:-10}; [[ $RES == 360 ]] && SFX="" || SFX=$RES; [[ $W == 10 ]] || SFX=${SFX}_w$W   # 3rd arg W: bash qwatch.sh 256 "0" 3
declare -A ORIG=([79152]=0.1 [79155]=0.01 [79156]=0.03 [79157]=0.3 [79158]=1.0)   # first train submits (name q.sbatch)
cd /scratch/tl5060/rtc_eval
for j in $(squeue -r -u $USER -h -o "%i %j %r" | awk '$2 ~ /^q/ && /env retrieval|HeldAdmin/ {print $1}'); do echo "cancel held $j"; scancel $j; done
sleep 2
Q=$(squeue -r -u $USER -h -o "%i %j" | awk '$2 ~ /^q/')
cnt() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
queued() {  # queued <T|E> <lam> <idx>
  while read id name; do
    base=${id%%_*}; idx=${id##*_}
    [ "$idx" == "$3" ] || continue
    if [ "$name" == "q$1${SFX:+${SFX}_}$2" ]; then return 0; fi
    if [ -z "$SFX" ] && [ "$1" == T ] && [ "$name" == q.sbatch ] && [ "${ORIG[$base]}" == "$2" ]; then return 0; fi
  done <<< "$Q"; return 1; }
ALL=1
for L in $LAMS; do
  [ $L == 0.1 ] && { TD=qtrain$SFX; LT=""; NI=5; } || { TD=qtrain$SFX/lam$L; LT="_lam$L"; NI=2; }
  JS=${SFX:+${SFX}_}$L
  done_tr=1; line="lam=$L train:"
  for s in 0 1 2; do
    n=$(cnt $TD/seed$s/eval_log.jsonl); line+=" s$s=$n"
    if [ $n -lt $NEP ]; then done_tr=0; ALL=0
      queued T $L $s || { echo "  resubmit train lam=$L seed=$s"; sbatch -J qT$JS --array=$s q.sbatch train $BINS $NEP $L $RES $W; }
    fi
  done
  line+=" | eval:"
  for i in $(seq 0 $NI); do
    [ $i -lt 3 ] && D=measured || D=fixed4
    n=$(cnt full$SFX/libero_object/rtcq$((i%3))${LT}_$D/eval_log.jsonl); line+=" $i=$n"
    if [ $n -lt 90 ]; then ALL=0
      [ $done_tr == 1 ] && ! queued E $L $i && { echo "  submit eval lam=$L idx=$i"; sbatch -J qE$JS --array=$i q.sbatch eval $BINS $NEP $L $RES $W; }
    fi
  done
  echo "$line"
done
if [ $ALL == 1 ]; then echo "ALL DONE"; fi
