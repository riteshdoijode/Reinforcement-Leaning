#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --array=0-2
#SBATCH -o /scratch/tl5060/rtc_eval/logs/res256_%A_%a.out
# Quick check: SmolVLA at 256px (training resolution) instead of 360px.
# zero delay, sync, none condition, 10 tasks x init 25-27 = 30 eps per h.  idx 0,1,2 = h 1,10,50
# usage: sbatch res256.sbatch [suite] [res]     results -> $SCRATCH/rtc_eval/res<RES>/<suite>/sync_h<H>_zero
HS=(1 10 50)
H=${HS[$SLURM_ARRAY_TASK_ID]}; TASK=${1:-libero_object}; RES=${2:-256}
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/res$RES/$TASK/sync_h${H}_zero
mkdir -p $OUT
echo "== res=$RES sync h=$H zero  task=$TASK node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --method sync --h $H --delay zero --res $RES --conditions none --out $OUT \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=$TASK \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
