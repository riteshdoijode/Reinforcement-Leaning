#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH -o /scratch/tl5060/rtc_eval/logs/divsched_%A_%a.out
# Plan-divergence (our original VLA-internal signal) scheduler on the positive setting: re-query at once if div>thr, else after 24.
# usage: sbatch divsched.sbatch [TAG=d4_td5] [TD=0.05] [DELAY=fixed:4] [INITS=25-42]
TAG=${1:-d4_td5}; TD=${2:-0.05}; DL=${3:-fixed:4}; I=$SLURM_ARRAY_TASK_ID
NAMES=(div_thr010 div_thr022)
EXTRAS=("--adapt_thr 0.10 --s_fast 0 --s_slow 24" "--adapt_thr 0.22 --s_fast 0 --s_slow 24")
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/verify/$TAG/${NAMES[$I]}; mkdir -p $OUT
echo "== divsched $TAG ${NAMES[$I]} td=$TD delay=$DL node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h 24 --delay $DL --out $OUT ${EXTRAS[$I]} \
  --conditions strong --trigger_dist $TD --init_states ${4:-25-42} \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=libero_object \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
