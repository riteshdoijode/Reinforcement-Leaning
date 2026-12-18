# LIBERO h-sweep 상태 진단 (NYU Burst, user tl5060). 로그인 노드나 OOD 터미널에서 통째로 붙여넣기.
SCRATCH=${SCRATCH:-/scratch/tl5060}; S=$SCRATCH/sweep_h
echo "===== 1. 지금 대기/실행 중인 작업 (squeue)"
squeue -u $USER -o "%.14i %.12P %.12j %.3t %.10M %.10l %R"
echo "===== 2. 최근 2일 작업 기록 (sacct)"
sacct -u $USER -S now-2days -X --format=JobID%14,JobName%14,Partition%14,State%12,ExitCode,Elapsed,Start,End
echo "===== 3. h별 결과 파일"
for h in 50 16 8 4 1; do
  d=$S/h$h
  if [ -f $d/eval/eval_info.json ]; then st="DONE"; elif [ -d $d ]; then st="started/not finished"; else st="not started"; fi
  n=$( [ -f $d/query_log.jsonl ] && wc -l < $d/query_log.jsonl || echo 0)
  echo "h=$h : $st, finished episodes=$n/30, last GPU line: $(tail -1 $d/gpu.log 2>/dev/null)"
done
echo "===== 4. slurm 로그 (최근 5개, 각 마지막 8줄)"
for f in $(ls -t $S/slurm_*.out 2>/dev/null | head -5); do
  echo "--- $f ($(date -r $f '+%m-%d %H:%M'))"; tail -8 $f
done
echo "===== 5. 에러 흔적"
grep -l -iE "error|Traceback|CANCELLED|DUE TO TIME|oom|Killed" $S/slurm_*.out 2>/dev/null | while read f; do
  echo "--- $f"; grep -iE "error|Traceback|CANCELLED|DUE TO TIME|oom|Killed" $f | tail -3
done
echo "===== 6. 결과 표"
cd $SCRATCH/lerobot && source .venv/bin/activate && python $S/summarize.py
echo "===== 7. 디스크"
df -h $SCRATCH | tail -1
