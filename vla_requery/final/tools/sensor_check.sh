#!/bin/bash
# status of the sensor sweep + lidar sanity (errors, rays changed). usage: bash sensor_check.sh
cd /scratch/tl5060/rtc_eval; source /scratch/tl5060/lerobot/.venv/bin/activate
squeue -u $USER -o "%.12i %.10j %.8T %.10M %R" | grep -E "JOBID|sensor"
wc -l verify/d4_td5/*/eval_log.jsonl
python - <<'PY'
import json, glob
for f in sorted(glob.glob("verify/d4_td5/lidar_*/eval_log.jsonl")):
    R = [json.loads(l) for l in open(f) if l.strip()]
    errs = [r.get("lidar_err") for r in R if r.get("lidar_err")]
    nc = [max(r.get("lidar_nchg") or [0]) for r in R]
    print(f, "eps", len(R), "errors", len(errs), (errs[:1] or [""])[0][:120], "| max rays changed/ep median", sorted(nc)[len(nc)//2] if nc else "-",
          "| extra q/ep", round(sum(r.get("n_extra", 0) for r in R) / max(1, len(R)), 2))
PY
