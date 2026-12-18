#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH --array=0-5
#SBATCH -o /scratch/tl5060/rtc_eval/logs/pilot_%A_%a.out
# Find a setting where S(r) is steep INSIDE the window [d, d+h): strong push (4-8 cm), async h24 only,
# 50 eps (10 tasks x init 25-29). Measure T_c / rho -> predict oracle gain with tc_rho.py (no oracle run yet).
#   idx: 0-2 = d4, trigger 4/5/6 cm;  3-5 = zero delay (d=0), trigger 3/4/5 cm
I=$SLURM_ARRAY_TASK_ID
TDS=(0.04 0.05 0.06 0.03 0.04 0.05); DLS=(fixed:4 fixed:4 fixed:4 zero zero zero); TAGS=(d4_td4 d4_td5 d4_td6 d0_td3 d0_td4 d0_td5)
TD=${TDS[$I]}; DL=${DLS[$I]}; TAG=${TAGS[$I]}; SUF=$( [ "$DL" == zero ] && echo zero || echo fixed4 )
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/pilot/$TAG/async_h24_$SUF; mkdir -p $OUT
echo "== pilot $TAG td=$TD delay=$DL node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h 24 --delay $DL --out $OUT \
  --conditions strong --trigger_dist $TD --init_states 25-29 \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=libero_object \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
