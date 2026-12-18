#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 1
#SBATCH -t 03:00:00
#SBATCH -o /scratch/tl5060/rtc_eval/logs/watchdog_%j.out
# usage: sbatch watchdog.sbatch [full|full256]
# CPU-only watchdog: runs resubmit.sh every 5 min until all 12 main-run methods have 90 eps (max 3 h). No GPU used.
cd /scratch/tl5060/rtc_eval
while true; do
  date; out=$(bash resubmit.sh libero_object ${1:-full}); echo "$out"
  [ $(grep -c "/90" <<< "$out") -eq 12 ] && ! grep -q "/90" <<< "$(grep -v ' 90/90' <<< "$out")" && { echo ALL DONE; break; }
  sleep 300
done
