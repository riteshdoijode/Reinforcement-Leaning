#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 00:40:00
#SBATCH --export=NONE
#SBATCH -o /scratch/tl5060/rtc_eval/logs/init_%j.out
# Our loop, sync h50, zero delay, libero_object task 0, init states 0-9 (stock lerobot-eval used 0,1,2).
# Tells apart "init 25/26 are just hard" vs "our loop has a bug".
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/check/init0-9_$SLURM_JOB_ID; mkdir -p $OUT
python $SCRATCH/rtc_eval/rtc_eval.py --method sync --h 50 --delay zero --out $OUT \
  --task_ids 0 --init_states 0-9 --conditions none \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=libero_object \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot 2>&1 | grep -E "succ=|Error|Traceback"
