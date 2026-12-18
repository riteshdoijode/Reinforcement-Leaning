#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH --array=0-10
#SBATCH -o /scratch/tl5060/rtc_eval/logs/sensor_%A_%a.out
# Information-quality sweep on the setting with a verified gain (d4_td5: d=4, strong push at 5 cm), paired with
# verify/d4_td5/async_h24_fixed4 (same 180 eps: 10 tasks x init 25-42). Degraded oracles + noisy object pose tracker (sigma 0.5/1.0/1.5 cm, thr 3 cm)
# + three planar LiDARs by MuJoCo ray casting (range noise 3 mm / 1 cm; sensor does not know which object moved).
# usage: sbatch sensor.sbatch [TAG=d4_td5] [TD=0.05] [DELAY=fixed:4] [INITS=25-42]
TAG=${1:-d4_td5}; TD=${2:-0.05}; DL=${3:-fixed:4}; I=$SLURM_ARRAY_TASK_ID
NAMES=(oracle_t4 oracle_t8 oracle_t16 oracle_t0_m50 oracle_t0_fa02 randtrig pt_s05 pt_s10 pt_s15 lidar_s003 lidar_s010)
EXTRAS=("--oracle_tau 4" "--oracle_tau 8" "--oracle_tau 16" "--oracle_tau 0 --oracle_miss 0.5" "--oracle_tau 0 --fa_rate 0.02" "--rand_trigger 1" "--pt_sigma 0.005" "--pt_sigma 0.010" "--pt_sigma 0.015" "--lidar_sigma 0.003" "--lidar_sigma 0.010")
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
OUT=$SCRATCH/rtc_eval/verify/$TAG/${NAMES[$I]}; mkdir -p $OUT
echo "== sensor $TAG ${NAMES[$I]} td=$TD delay=$DL node=$(hostname)"
python $SCRATCH/rtc_eval/rtc_eval.py --res 256 --method async --h 24 --delay $DL --out $OUT ${EXTRAS[$I]} \
  --conditions strong --trigger_dist $TD --init_states ${4:-25-42} \
  --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d --policy.device=cuda \
  --env.type=libero --env.task=libero_object \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --eval.batch_size=1 --eval.n_episodes=1 --seed=1000 --output_dir=$OUT/lerobot
