#!/usr/bin/env bash
# Run ONCE on a cluster login node (internet access needed). Prepares /gpfs/scratch/$USER/rl:
#   IsaacLab-Arena (release/0.3.1 + submodules), replan_gate code, GR00T checkpoint, GR00T server env (uv).
# The Arena container image (arena.sif) is built on your PC and copied separately — see HPC_RUN.md.
#   bash cluster_setup.sh
set -euo pipefail
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
mkdir -p "$ROOT"/{models,eval,cache,logs}
cd "$ROOT"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
module load git/2.49.0   # the default/older git modules cannot clone over https

echo "==> uv (cluster module uv/0.13.6; falls back to a user install)"
module load uv/0.13.6 2>/dev/null || { command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
# keep uv's big caches off the 100 GB home quota
export UV_CACHE_DIR="$ROOT/cache/uv"

echo "==> Isaac Lab Arena release/0.3.1"
if [ ! -d IsaacLab-Arena/.git ]; then
  git clone --depth 1 --branch release/0.3.1 https://github.com/isaac-sim/IsaacLab-Arena.git
fi
(cd IsaacLab-Arena && git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive --depth 1)

echo "==> GR00T checkpoint"
export HF_HOME="$ROOT/cache/hf"
if [ ! -f models/checkpoint-20000/config.json ]; then
  # inference needs only the safetensors + configs (6 GB); skip the 42 GB of optimizer/DeepSpeed state
  uvx --from huggingface_hub hf download --revision gn1_6 nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation \
    --local-dir models/checkpoint-20000 --exclude "optimizer.pt" --exclude "global_step*/*"
fi

echo "==> GR00T server environment (flash-attn from a prebuilt wheel: no nvcc on the cluster)"
cd IsaacLab-Arena/submodules/Isaac-GR00T
# SKIP_CUDA_BUILD lets uv read flash-attn's metadata without nvcc; the real wheel is installed below.
FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE uv sync --no-install-package flash-attn
ABI=$(uv run --no-sync python -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
FA="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl"
uv pip install --no-deps "$FA"
uv run --no-sync python -c "import torch, flash_attn; print('torch', torch.__version__, 'flash_attn', flash_attn.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name() if torch.cuda.is_available() else '')"
cd "$ROOT"

echo "==> Done. Now copy from your PC:"
echo "    rsync -avP <G1_replanning_project>/code/replan_gate/ <you>@bigpurple.nyumc.org:$ROOT/IsaacLab-Arena/replan_gate/"
echo "    rsync -avP <G1_replanning_project>/code/scripts/exp.sh <you>@bigpurple.nyumc.org:$ROOT/IsaacLab-Arena/replan_gate/exp.sh"
echo "    rsync -avP --partial arena.sif <you>@bigpurple.nyumc.org:$ROOT/arena.sif"
echo "    rsync -avP <G1_replanning_project>/hpc/replan_job.slurm <you>@bigpurple.nyumc.org:$ROOT/"
