#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --array=0-11
#SBATCH -o /scratch/tl5060/rtc_eval/logs/slurm_%A_%a.out
# Latency-realistic eval: SmolVLA on LIBERO. One array index = one method.
#   smoke test : sbatch --array=0,3 run.sbatch smoke      (2 episodes each, ~10 min)
#   full run   : sbatch run.sbatch                         (90 episodes each)
#   other suite: sbatch run.sbatch full libero_spatial
#   adaptive RTC: sbatch --array=12,13 run.sbatch full libero_object THR [W]   (THR = plan-divergence threshold, W = RTC guidance weight)
# Re-running the same command resumes (finished episodes are skipped).
#        idx:  0     1    2     3    4    5       6       7       8       9       10    11    12       13
METHODS=(sync  sync async rtc  rtc  sync    sync    async   rtc     rtc     sync  sync  rtc      rtc)
HS=(     50    8    8     8    0    50      8       8       8       0       50    8     0        0)
DELAYS=( measured measured measured measured measured fixed:4 fixed:4 fixed:4 fixed:4 fixed:4 zero zero measured fixed:4)
I=$SLURM_ARRAY_TASK_ID
MODE=${1:-full}; TASK=${2:-libero_object}; THR=${3:-0}; W=${4:-}   # W = RTC max guidance weight (A only; empty = default 10)
RES=360; [[ $MODE == *256 ]] && RES=256   # 256px rerun: sbatch run.sbatch full256  -> results in full256/
M=${METHODS[$I]}; H=${HS[$I]}; D=${DELAYS[$I]}
NAME=${M}_h${H}_${D/:/}
ADAPT=""
if [[ $I -ge 12 ]]; then
  [[ $THR == 0 ]] && { echo "idx $I needs THR (3rd arg)"; exit 1; }
  NAME=rtcadapt${THR}_${D/:/}; ADAPT="--adapt_thr $THR --s_fast 0 --s_slow 16"
  [[ -n $W ]] && { NAME=rtcadapt${THR}_w${W}_${D/:/}; ADAPT="$ADAPT --rtc_max_w $W"; }
fi
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/$MODE/$TASK/$NAME
mkdir -p $OUT
EXTRA=""; [[ $MODE == smoke ]] && EXTRA="--max_eps 2 --conditions none,moderate"
echo "== $NAME  mode=$MODE task=$TASK  node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res $RES --method $M --h $H --delay $D --out $OUT $EXTRA $ADAPT \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=$TASK \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
