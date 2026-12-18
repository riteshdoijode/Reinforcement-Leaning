#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o /scratch/tl5060/rtc_eval/logs/q_%A_%a.out
# Q-learning query scheduler on top of RTC (SmolVLA, LIBERO).  BINS = two plan-divergence thresholds "a,b".
#   train (3 seeds, 200 eps each, init states 0-24):  sbatch --array=0-2 q.sbatch train 0.05,0.15
#   eval  (greedy, test inits 25-27, 90 eps; idx 0-2 = seed, measured delay; 3-5 = seed, fixed:4):
#         sbatch --array=0-5 --dependency=afterany:<TRAIN_JOBID> q.sbatch eval 0.05,0.15
# Re-running the same command resumes (episodes and Q table are saved after every episode).
# 4th arg LAM = per-query penalty (default 0.1, success reward fixed +10). LAM != 0.1 -> qtrain/lam<LAM>/seedN, eval dir rtcq<seed>_lam<LAM>_<delay>
#   e.g. sbatch --array=0-2 q.sbatch train 0.08,0.2 200 0.03
I=$SLURM_ARRAY_TASK_ID
MODE=$1; BINS=$2; NEP=${3:-200}; LAM=${4:-0.1}; RES=${5:-360}; W=${6:-10}   # 5th arg 256 -> qtrain256/, full256/; 6th arg W = RTC max guidance weight (!=10 -> dirs qtrain256_w<W>/, full256_w<W>/)
[[ $RES == 360 ]] && SFX="" || SFX=$RES
[[ $W == 10 ]] || SFX=${SFX}_w$W
[[ -z $MODE || -z $BINS ]] && { echo "usage: q.sbatch train|eval a,b"; exit 1; }
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
SEED=$(( I % 3 ))
if [[ $LAM == 0.1 ]]; then LTAG=""; QDIR=$SCRATCH/rtc_eval/qtrain$SFX/seed$SEED
else LTAG="_lam$LAM"; QDIR=$SCRATCH/rtc_eval/qtrain$SFX/lam$LAM/seed$SEED; fi
QPATH=$QDIR/q.json
if [[ $MODE == train ]]; then
  OUT=$QDIR; D=measured; EXTRA="--q_mode train --q_eps $NEP --run_seed $((1000 + SEED))"
else
  [[ $I -lt 3 ]] && D=measured || D=fixed:4
  [[ -f $QPATH ]] || { echo "missing $QPATH"; exit 1; }
  OUT=$SCRATCH/rtc_eval/full$SFX/libero_object/rtcq${SEED}${LTAG}_${D/:/}; EXTRA="--q_mode eval"
fi
mkdir -p $OUT
echo "== Q $MODE seed=$SEED lam=$LAM delay=$D bins=$BINS node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res $RES --method rtc --h 0 --delay $D --out $OUT $EXTRA --q_path $QPATH --q_div_bins $BINS --q_lam $LAM --rtc_max_w $W \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=libero_object \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
