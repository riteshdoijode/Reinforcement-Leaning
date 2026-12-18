#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --export=NONE
#SBATCH --array=0-6
#SBATCH -o /scratch/tl5060/qlearn/slurm_eval_%A_%a.out
# Test: 10 tasks x 3 held-out init states (25,26,27) x 3 conditions = 90 episodes per method.
# 0-2 = learned Q (seed 0,1,2, greedy), 3-6 = fixed h 50,16,8,4.   (h=1: --array=7, slow ~2 h)
METHODS=(q0 q1 q2 h50 h16 h8 h4 h1)
M=${METHODS[$SLURM_ARRAY_TASK_ID]}
TAG=${TAG:-train}
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/qlearn/eval/$M
mkdir -p $OUT
if [[ $M == q* ]]; then EXTRA="--q_path $SCRATCH/qlearn/$TAG/seed${M#q}/q.npy"; else EXTRA="--fixed_h ${M#h}"; fi
python $SCRATCH/qlearn/qsched.py --mode eval --out $OUT --run_seed 777 $EXTRA \
  --policy.path=lerobot/pi05_libero_finetuned --policy.compile_model=false \
  --env.type=libero --env.task=libero_object \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
