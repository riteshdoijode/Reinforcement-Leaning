#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o /scratch/tl5060/rtc_eval/logs/verify_%A_%a.out
# Phase 2 (after pilot): verify the predicted gain on the chosen setting, PAIRED (same task/init/push draws).
# usage: sbatch verify.sbatch TAG TD DELAY [INITS=25-42] [SUITE=libero_object]   e.g.  sbatch verify.sbatch d0_td3 0.03 zero
# 180 eps (10 tasks x init 25-42), idx 0 = async h24 base, idx 1 = oracle tau=0
TAG=$1; TD=$2; DL=$3; I=$SLURM_ARRAY_TASK_ID; SUF=$( [ "$DL" == zero ] && echo zero || echo fixed${DL#fixed:} )
NAMES=(async_h24_$SUF oracle_t0); EXTRAS=("" "--oracle_tau 0")
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/verify/$TAG/${NAMES[$I]}; mkdir -p $OUT
echo "== verify $TAG ${NAMES[$I]} td=$TD delay=$DL node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h 24 --delay $DL --out $OUT ${EXTRAS[$I]} \
  --conditions strong --trigger_dist $TD --init_states ${4:-25-42} \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=${5:-libero_object} \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
