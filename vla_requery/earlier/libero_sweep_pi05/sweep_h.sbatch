#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH --export=NONE
#SBATCH --array=0-4
#SBATCH -o /scratch/tl5060/sweep_h/slurm_%A_%a.out
# one array job per h ; each loads the model once (~2.5 min)
HS=(50 16 8 4 1)
H=${HS[$SLURM_ARRAY_TASK_ID]}
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/sweep_h/h$H
mkdir -p $OUT
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 30 > $OUT/gpu.log &
QLOG=$OUT/query_log.jsonl python $SCRATCH/sweep_h/timed_eval.py \
  --policy.path=lerobot/pi05_libero_finetuned --policy.compile_model=false \
  --policy.n_action_steps=$H \
  --env.type=libero --env.task=libero_object --env.task_ids='[0,1,2,3,4,5,6,7,8,9]' \
  --eval.batch_size=1 --eval.n_episodes=${NEP:-3} --seed=1000 \
  --output_dir=$OUT/eval
kill %1
