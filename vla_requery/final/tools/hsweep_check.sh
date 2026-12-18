#!/bin/bash
# async h sweep status (d=4, 256px). usage: bash hsweep_check.sh   (add "fix" to resubmit held/dead tasks)
cd /scratch/tl5060/rtc_eval
echo "== queue (hsweep)"; squeue -u $USER -o "%.10i %.14j %.8T %.10M %R" | grep -E "JOBID|hsweep"
R=full256/libero_object
source /scratch/tl5060/lerobot/.venv/bin/activate
echo "== async d=4 curve (90 = done)   [h8, h24 measured earlier]"
for H in 5 8 12 16 24 32 45; do f=$R/async_h${H}_fixed4/eval_log.jsonl
  python - "$f" "$H" <<'PY'
import json, sys, os
f, H = sys.argv[1:3]
if not os.path.exists(f): print(f"h={H:>2}  no log yet"); sys.exit()
R = [json.loads(l) for l in open(f) if l.strip()]
s = lambda c: (lambda x: f"{100*sum(r['success'] for r in x)/len(x):5.1f}" if x else "   - ")([r for r in R if c is None or r['cond']==c])
print(f"h={H:>2}  {len(R):2d}/90  all {s(None)}%  none {s('none')}  mild {s('mild')}  mod {s('moderate')}  q/ep {sum(r['n_queries'] for r in R)/len(R):5.1f}  res {R[-1].get('res')}")
PY
done
echo "== errors"; grep -l -i "traceback" logs/hsweep_*.out 2>/dev/null | tail -2 | while read l; do echo "## $l"; grep -i -A3 traceback $l | tail -6; done
if [ "$1" == "fix" ]; then HS=(5 12 16 32 45)
  for i in 0 1 2 3 4; do f=$R/async_h${HS[$i]}_fixed4/eval_log.jsonl; n=$( [ -f $f ] && wc -l < $f || echo 0 )
    J=$(squeue -u $USER -h -r -n hsweep.sbatch -o "%i %T %r" | awk -v i="_$i" '$1 ~ i"$"')
    if [ "$n" -lt 90 ]; then
      if echo "$J" | grep -q -i "held\|JobHeld"; then scancel ${J%% *}; J=""; echo "[$i] held -> cancelled"; fi
      if [ -z "$J" ]; then sbatch --array=$i hsweep.sbatch && echo "[$i] resubmitted"; fi
    fi
  done
fi
