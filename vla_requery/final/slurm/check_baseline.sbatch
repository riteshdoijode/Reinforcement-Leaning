#!/bin/bash
#SBATCH -A rob_gy_6323-2026fa
#SBATCH -p c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -t 00:30:00
#SBATCH --export=NONE
#SBATCH -o /scratch/tl5060/rtc_eval/logs/base_%j.out
# Plain lerobot-eval of SmolVLA on libero_object task 0 (3 eps): does the model work at all?
SCRATCH=/scratch/tl5060
export HOME=/home/tl5060 MUJOCO_GL=egl HF_HOME=$SCRATCH/.hf
cd $SCRATCH/lerobot && source .venv/bin/activate
python -c "
import lerobot.policies
from lerobot.configs.policies import PreTrainedConfig
c = PreTrainedConfig.from_pretrained('lerobot/smolvla_libero', revision='a24f1f380461b665158d52acd140152c79e8b36d')
print('IN', {k: v.shape for k, v in c.input_features.items()})
print('chunk', c.chunk_size, 'n_act', c.n_action_steps, 'steps', c.num_steps)
"
lerobot-eval --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f380461b665158d52acd140152c79e8b36d \
  --policy.device=cuda \
  --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
  --env.type=libero --env.task=libero_object --env.task_ids='[0]' \
  --eval.batch_size=1 --eval.n_episodes=3 --seed=1000 --output_dir=$SCRATCH/rtc_eval/base/run_$SLURM_JOB_ID 2>&1 \
  | grep -i "success\|pc_\|error\|Traceback\|avg_sum" | tail -20
