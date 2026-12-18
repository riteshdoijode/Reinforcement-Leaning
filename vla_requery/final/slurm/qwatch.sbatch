#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p n2c48m24
#SBATCH -c 1
#SBATCH -t 04:00:00
#SBATCH -o /scratch/tl5060/rtc_eval/logs/qwatch_%j.out
# CPU-only watchdog for the Q λ-sweep: runs qwatch.sh every 5 min until ALL DONE (max 4 h). No GPU used.
# Args are passed to qwatch.sh:  sbatch -J qW256 qwatch.sbatch 256 "0 0.1"   (no args = 360px, all λ)
cd /scratch/tl5060/rtc_eval
while true; do date; out=$(bash qwatch.sh "$@"); echo "$out"; grep -q "ALL DONE" <<< "$out" && break; sleep 300; done
