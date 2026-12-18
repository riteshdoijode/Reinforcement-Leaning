# 진행 상황 확인 (언제든 붙여넣기)
cd $SCRATCH/qlearn; cat jobs.txt; squeue -u $USER
sacct -X -S today --format=JobID%18,JobName%10,State%12,Elapsed | tail -25
for f in smoke/seed0/train_log.jsonl train/seed*/train_log.jsonl eval/*/eval_log.jsonl; do [ -f $f ] && echo "$f: $(wc -l < $f) eps"; done
grep -l -i "error\|traceback" slurm_*.out 2>/dev/null | head; 
source $SCRATCH/lerobot/.venv/bin/activate && python summarize_q.py
