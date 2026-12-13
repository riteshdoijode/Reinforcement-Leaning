#!/usr/bin/env bash
# Read-only survey of BigPurple: partitions, time limits, GPU types, containers, modules.
# Run on a login node and paste the output back:
#   bash probe_bigpurple.sh 2>&1 | tee probe_$(date +%F).txt
# Optional: also start a 5-minute job to read the GPU model and driver version on each partition you list:
#   bash probe_bigpurple.sh --gpu-check gpu4_dev [a100_dev ...] 2>&1 | tee probe_$(date +%F).txt
set -u
section() { printf '\n===== %s =====\n' "$1"; }

section "Host / user / date"
hostname; id -un; date

section "OS and glibc"
head -4 /etc/os-release 2>/dev/null; ldd --version 2>/dev/null | head -1

section "Slurm version"
sinfo --version 2>&1

section "Partitions: name | MAX TIME | GPUs (gres) | nodes | avail"
sinfo -o "%22P %14l %40G %6D %8a" 2>&1

section "GPU nodes: node | partition | gres | state | cpus | mem(MB) | features"
sinfo -N -o "%15N %18P %40G %10T %5c %9m %f" 2>&1 | awk 'NR==1 || /gpu/'

section "Partition limits"
scontrol show partition 2>&1 | grep -E "PartitionName|MaxTime|DefaultTime|MaxNodes|QoS|TRES"

section "QoS limits (per-user caps)"
sacctmgr -n show qos format=Name%20,MaxWall,MaxTRESPU%45,MaxJobsPU,MaxSubmitPU 2>&1

section "My associations (accounts/partitions/QoS I can use)"
sacctmgr -n show assoc user="$USER" format=Account%20,Partition%20,QOS%45 2>&1

section "Active reservations"
scontrol show reservation 2>&1 | head -40

section "Queue pressure: pending and running jobs per partition"
echo "-- pending --"; squeue -h -t PD -o "%P" 2>/dev/null | sort | uniq -c | sort -rn | head -20
echo "-- running --"; squeue -h -t R  -o "%P" 2>/dev/null | sort | uniq -c | sort -rn | head -20

section "Container runtimes"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || source /usr/share/lmod/lmod/init/bash 2>/dev/null
for c in apptainer singularity; do command -v "$c" && "$c" --version; done 2>&1

section "Relevant modules"
module -t avail 2>&1 | grep -iE "cuda|singularity|apptainer|python|anaconda|miniconda|mamba|gcc|nvhpc" | sort -u | head -100

section "Storage"
df -h "$HOME" 2>&1 | tail -1
[ -d "/gpfs/scratch/$USER" ] && df -h "/gpfs/scratch/$USER" | tail -1 || echo "/gpfs/scratch/$USER not found"
ls -d /gpfs/data/* 2>/dev/null | head -5

if [ "${1:-}" = "--gpu-check" ]; then
  shift
  for p in "$@"; do
    section "GPU check on partition $p (5-minute job)"
    srun -p "$p" --gres=gpu:1 -c 1 --mem=2G -t 00:05:00 \
      nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv 2>&1
  done
fi

section "Done"
echo "Isaac Sim with cameras needs RT-core GPUs (RTX / A40 / L40(S) / L4 / A10 / A6000). V100, A100, H100 won't render."
