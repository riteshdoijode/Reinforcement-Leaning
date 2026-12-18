# Status of everything running now (CPU, a few seconds). usage: bash status_all.sh
cd /scratch/tl5060/rtc_eval; source /scratch/tl5060/lerobot/.venv/bin/activate
echo "== queue (R=running, PD=waiting, CF=node booting; 'held' in reason = needs resubmit)"
squeue -u $USER -r -o "%.14i %.10j %.4t %.10M %R"
echo; echo "== episodes done (target 180 for verify/, 90 for full256*)"
for f in verify/*/*/eval_log.jsonl full256/libero_object/oracle_t0/eval_log.jsonl full256_strong/libero_object/oracle_t0/eval_log.jsonl; do
  [ -f "$f" ] && case "$f" in *stalebug*) ;; *) printf "%4d  %s\n" "$(wc -l < $f)" "$f";; esac
done
echo; echo "== real errors in logs of the last 3 hours (EGL cleanup at exit is harmless and hidden)"
for L in $(find logs -name "*.out" -mmin -180 2>/dev/null); do
  E=$(grep -E "Error|error:|Traceback|CANCELLED|Killed|OOM" $L | grep -v -E "EGL|egl|glCheckError|eglDestroyContext|OpenGL" | head -3)
  [ -n "$E" ] && { echo "## $L"; echo "$E"; }
done
echo; echo "== lidar sanity"
[ -f sensor_check.sh ] && bash sensor_check.sh 2>/dev/null | grep lidar_
