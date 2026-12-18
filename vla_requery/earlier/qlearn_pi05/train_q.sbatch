#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --export=NONE
#SBATCH --array=0-2
#SBATCH -o /scratch/tl5060/qlearn/slurm_train_%A_%a.out
# Q-learning scheduler training. array index = run seed (0,1,2). Model loads once per job (~2.5 min).
# Smoke test:  sbatch --array=0 --export=NONE,NEP=2,TAG=smoke -t 00:30:00 train_q.sbatch
# Re-submitting the same command resumes from the saved Q table (q.npy).
SEED=$SLURM_ARRAY_TASK_ID
NEP=${NEP:-200}; TAG=${TAG:-train}
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/qlearn/$TAG/seed$SEED
mkdir -p $OUT
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 60 > $OUT/gpu.log &
python $SCRATCH/qlearn/qsched.py --mode train --out $OUT --run_seed $SEED --n_episodes $NEP \
  --policy.path=lerobot/pi05_libero_finetuned --policy.compile_model=false \
  --env.type=libero --env.task=libero_object \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
kill %1
