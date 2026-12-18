#!/bin/bash
# status + quick table.  usage: bash check.sh [smoke|full]
MODE=${1:-full}
squeue -u $USER -o "%.10i %.20j %.8T %.10M %R"
cd /scratch/tl5060/rtc_eval
for f in $MODE/*/*/eval_log.jsonl; do [ -f "$f" ] && echo "$f: $(wc -l < $f) eps"; done
echo "--- last errors:"; grep -l -i "error\|traceback" logs/*.out 2>/dev/null | tail -3 | while read l; do echo "## $l"; grep -i -A3 "error\|traceback" $l | tail -8; done
source /scratch/tl5060/lerobot/.venv/bin/activate && python summarize.py /scratch/tl5060/rtc_eval/$MODE
