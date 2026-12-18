#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH -o /scratch/tl5060/rtc_eval/logs/rtcw_%j.out
# RTC guidance-weight check (256px, RTC s=8). Default: fixed d=4, no push, 30 eps.
#   full 90-ep run: sbatch -J rtcw3all rtcw.sbatch 3 fixed:4 none,mild,moderate  -> rtc_h8_fixed4_w3_all
#   sbatch -J rtcw001 rtcw.sbatch 0.01    -> W must be >0 (LeRobot rejects 0); W=0.01 ~ async h=8 (93.3% none)
W=${1:?usage: sbatch rtcw.sbatch <max_guidance_weight> [delay=fixed:4] [conds=none]}
D=${2:-fixed:4}; C=${3:-none}; SUF=""; [[ $C != none ]] && SUF=_all
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/full256/libero_object/rtc_h8_${D/:/}_w$W$SUF; mkdir -p $OUT
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method rtc --h 8 --delay $D --rtc_max_w $W --conditions $C --out $OUT \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=libero_object \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
