#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --array=0-4
#SBATCH -o /scratch/tl5060/rtc_eval/logs/hsweep_%A_%a.out
# Async h sweep (256px, libero_object, fixed d=4, 90 eps each) for the success/queries-vs-h curve.
# Already measured: async h8 (full256/.../async_h8_fixed4), async h24 (oracle idx0, async_h24_fixed4).
# h=5 = fastest possible at d=4 (period = d+1 = 5). h=45 = longest async allowed (h+d <= chunk 50). Re-running resumes.
I=$SLURM_ARRAY_TASK_ID
HS=(5 12 16 32 45)
H=${HS[$I]}; NAME=async_h${H}_fixed4
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
TASK=libero_object
OUT=$SCRATCH/rtc_eval/full256/$TASK/$NAME
mkdir -p $OUT
echo "== $NAME node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h $H --delay fixed:4 --out $OUT \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=$TASK \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
