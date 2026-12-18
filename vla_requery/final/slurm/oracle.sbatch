#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --array=0-4
#SBATCH -o /scratch/tl5060/rtc_eval/logs/oracle_%A_%a.out
# Signal-quality sweep (256px, libero_object, async, fixed d=4, 90 eps each).
# Base = async with a LONG interval h=24. Extra query is forced by a push detector of known quality:
#   idx 0: base only (no detector)          -> async_h24_fixed4
#   idx 1: oracle tau=0  (perfect, instant) -> oracle_t0
#   idx 2: oracle tau=8  (late by 8 steps)  -> oracle_t8
#   idx 3: oracle tau=16 (late by 16 steps) -> oracle_t16
#   idx 4: random control (same # of extra queries, no info) -> randtrig
# Reference already measured: async h=8 fixed:4 (80.0%, 21 q/ep).
# Usage: sbatch oracle.sbatch          (re-running resumes)
I=$SLURM_ARRAY_TASK_ID
NAMES=(async_h24_fixed4 oracle_t0 oracle_t8 oracle_t16 randtrig)
EXTRAS=("" "--oracle_tau 0" "--oracle_tau 8" "--oracle_tau 16" "--rand_trigger 1")
NAME=${NAMES[$I]}; X=${EXTRAS[$I]}
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
TASK=libero_object
OUT=$SCRATCH/rtc_eval/full256/$TASK/$NAME
mkdir -p $OUT
echo "== $NAME ($X) node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h 24 --delay fixed:4 --out $OUT $X \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=$TASK \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
