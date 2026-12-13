#!/bin/bash
# Batch-job wrapper around replan_inner.sh (use this when no gpu_hold job is free).
# Submit from /gpfs/scratch/$USER/rl after `bash cluster_setup.sh` (see HPC_RUN.md):
#   sbatch -p gl40s_dev -t 00:30:00 replan_job.slurm smoke
#   sbatch replan_job.slurm train qgate_A qgate 5000
#   sbatch replan_job.slurm eval chunk
#SBATCH -J replan
#SBATCH -p gl40s_short
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
set -euo pipefail
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
exec bash "$ROOT/replan_inner.sh" "$@"
