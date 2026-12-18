#!/bin/bash
# strong-push test status. usage: bash strong_check.sh        (add "fix" to resubmit held/dead tasks: bash strong_check.sh fix)
cd /scratch/tl5060/rtc_eval
echo "== queue (strong jobs)"; squeue -u $USER -o "%.10i %.12j %.8T %.10M %R" | grep -E "JOBID|strong" 
R=full256_strong/libero_object; NAMES=(async_h8_fixed4 async_h24_fixed4 async_h45_fixed4 oracle_t0 randtrig)
echo "== progress (90 = done)"
source /scratch/tl5060/lerobot/.venv/bin/activate
for i in 0 1 2 3 4; do f=$R/${NAMES[$i]}/eval_log.jsonl
  python - "$f" "$i" "${NAMES[$i]}" <<'PY'
import json, sys, os
f, i, n = sys.argv[1:4]
if not os.path.exists(f): print(f"[{i}] {n:18s} no log yet"); sys.exit()
R = [json.loads(l) for l in open(f) if l.strip()]
pu = [r for r in R if r["cond"] != "none"]
fired = sum(r.get("trig_fired") is not None for r in pu)
s = lambda x: f"{100*sum(r['success'] for r in x)/len(x):.1f}%" if x else "-"
print(f"[{i}] {n:18s} {len(R):2d}/90  all {s(R)}  pushed {s(pu)} (n={len(pu)})  q/ep {sum(r['n_queries'] for r in R)/len(R):.1f}  "
      f"trigger fired {fired}/{len(pu)}  push happened {sum((r.get('perturb') or {}).get('t') is not None for r in pu)}/{len(pu)}  res {R[-1].get('res')}")
PY
done
echo "== errors in oracle logs"; grep -l -i "traceback\|error" logs/strong_*.out 2>/dev/null | tail -2 | while read l; do echo "## $l"; grep -i -A3 "traceback\|error" $l | tail -6; done
if [ "$1" == "fix" ]; then
  for i in 0 1 2 3 4; do f=$R/${NAMES[$i]}/eval_log.jsonl; n=$( [ -f $f ] && wc -l < $f || echo 0 )
    J=$(squeue -u $USER -h -r -n strong.sbatch -o "%i %T %r" | awk -v i="_$i" '$1 ~ i"$"')
    if [ "$n" -lt 90 ]; then
      if echo "$J" | grep -q -i "held\|JobHeld"; then scancel ${J%% *}; J=""; echo "[$i] held -> cancelled"; fi
      if [ -z "$J" ]; then sbatch --array=$i strong.sbatch && echo "[$i] resubmitted"; fi
    fi
  done
fi
