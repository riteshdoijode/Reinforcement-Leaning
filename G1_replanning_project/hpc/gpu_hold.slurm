#!/bin/bash
# Hold one L40S GPU on the cluster for up to 3 days so you can attach shells to it.
# gl40s_short allows up to 3 days (use gl40s_long only if you need longer).
#   mkdir -p logs && sbatch gpu_hold.slurm
#   sbatch -p a100_short gpu_hold.slurm     # A100 instead (no Isaac Sim rendering on A100)
#   squeue -u $USER --start                 # when will it start?
#   srun --jobid <JOBID> --overlap --pty bash   # get a shell on it (drop --overlap on old Slurm)
#   scancel <JOBID>                         # release the GPU when done
#SBATCH -J gpu_hold
#SBATCH -p gl40s_short
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 3-00:00:00
#SBATCH -o logs/%x_%j.out

echo "Job $SLURM_JOB_ID on $(hostname) since $(date)"
echo "Attach with: srun --jobid $SLURM_JOB_ID --overlap --pty bash   (or: ssh $(hostname))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
sleep infinity
