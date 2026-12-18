#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --array=0-4
#SBATCH -o /scratch/tl5060/rtc_eval/logs/strong_%A_%a.out
# Positive-case test: STRONG push (4-8 cm) right before the grasp (eef within 3 cm), async, d=4, 256px.
# 90 pushed eps per method (10 tasks x init 25-33). Results in full256_strong/libero_object/<name>.
#   fit runs (predict):  idx 0 async h8, idx 1 async h24 (base), idx 2 async h45
#   test runs (verify):  idx 3 oracle tau=0 on h24, idx 4 random trigger on h24
# Predict with: python fit_sr.py $SCRATCH/rtc_eval/full256_strong/libero_object   (fit uses only idx 0-2)
I=$SLURM_ARRAY_TASK_ID
NAMES=(async_h8_fixed4 async_h24_fixed4 async_h45_fixed4 oracle_t0 randtrig)
HS=(8 24 45 24 24)
EXTRAS=("" "" "" "--oracle_tau 0" "--rand_trigger 1")
NAME=${NAMES[$I]}; H=${HS[$I]}; X=${EXTRAS[$I]}
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
TASK=libero_object
OUT=$SCRATCH/rtc_eval/full256_strong/$TASK/$NAME
mkdir -p $OUT
echo "== strong $NAME (h=$H $X) node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h $H --delay fixed:4 --out $OUT $X \
  --conditions strong --trigger_dist 0.03 --init_states 25-33 \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=$TASK \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
