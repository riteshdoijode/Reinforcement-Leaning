#!/bin/bash
# Runs ON a GPU node (inside an sbatch job or an `srun --jobid <hold> --overlap` step):
#   1) starts the GR00T policy server on this node's GPU (host Python env from cluster_setup.sh)
#   2) runs `replan_gate/exp.sh <args>` inside the Arena container (singularity)
#   bash replan_inner.sh smoke | pilot | train qgate_A qgate 5000 | eval chunk | evalq qgate_A qgate | ...
set -euo pipefail
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
ROOT="${ROOT:-/gpfs/scratch/$USER/rl}"
ARENA_DIR="$ROOT/IsaacLab-Arena"
# Prefer the unpacked sandbox (instant start); a bare .sif gets re-extracted on every launch here.
if [ -d "$ROOT/arena_sb" ]; then SIF="${SIF:-$ROOT/arena_sb}"; else SIF="${SIF:-$ROOT/arena.sif}"; fi
CKPT="$ROOT/models/checkpoint-20000"
OUT="${OUT:-$ROOT/eval}"
CACHE="$ROOT/cache"
NUM_ENVS="${NUM_ENVS:-5}"
PORT="${PORT:-$((5600 + RANDOM % 300))}"   # random so several runs can share a node
TAG="${TAG:-$(echo "$*" | tr ' ' '_')}"
mkdir -p "$OUT" "$CACHE"/{kit,kitlogs,kitdata,ov,glcache,computecache,logs,data,warp,uv} "$ROOT/logs"
cd "$ROOT"

echo "[inner] $(date) host=$(hostname) job=${SLURM_JOB_ID:-?} args=$* port=$PORT"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv

# ---- 1) GR00T policy server ----
module load uv/0.13.6 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
module load cuda/12.6 2>/dev/null || true   # deepspeed (imported by transformers) needs CUDA_HOME + nvcc
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export UV_CACHE_DIR="$CACHE/uv"
SERVER_LOG="$ROOT/logs/server_${TAG}_${SLURM_JOB_ID:-x}.log"
( cd "$ARENA_DIR/submodules/Isaac-GR00T" && \
  exec uv run --no-sync python gr00t/eval/run_gr00t_server.py \
    --modality-config-path ../../isaaclab_arena_gr00t/embodiments/g1/g1_sim_wbc_data_config.py \
    --model-path "$CKPT" --embodiment-tag NEW_EMBODIMENT --device cuda --host 127.0.0.1 --port "$PORT" \
  ) > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do                     # up to 10 min for the 3B model to load
  if (echo > /dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then break; fi
  if ! kill -0 $SERVER_PID 2>/dev/null; then echo "[inner] GR00T server died, see $SERVER_LOG"; tail -30 "$SERVER_LOG"; exit 1; fi
  sleep 5
done
echo "[inner] GR00T server up on port $PORT (log: $SERVER_LOG)"

# ---- 2) Arena sim in the container ----
module load singularity/3.11.5 2>/dev/null || true
RUNTIME=$(command -v apptainer || command -v singularity)
BINDS=(
  -B "$ARENA_DIR:/workspaces/isaaclab_arena"
  -B "$OUT:/eval/replan"
  -B "$CACHE/kit:/isaac-sim/kit/cache"
  -B "$CACHE/kitlogs:/isaac-sim/kit/logs"
  -B "$CACHE/kitdata:/isaac-sim/kit/data"
  -B "$CACHE/ov:$HOME/.cache/ov"
  -B "$CACHE/glcache:$HOME/.cache/nvidia/GLCache"
  -B "$CACHE/computecache:$HOME/.nv/ComputeCache"
  -B "$CACHE/logs:$HOME/.nvidia-omniverse/logs"
  -B "$CACHE/data:$HOME/.local/share/ov/data"
  -B "$CACHE/warp:$HOME/.cache/warp"
)
# private /tmp per run: Isaac Lab's recorder creates a dataset file in /tmp, and two runs starting
# in the same second on one node collided (h5 create error)
PRIV_TMP="$CACHE/tmp/${SLURM_JOB_ID:-x}_$$"
mkdir -p "$PRIV_TMP"
BINDS+=(-B "$PRIV_TMP:/tmp")
# Vulkan inside the container (Isaac Sim's RTX renderer needs it):
#  - the host ICD json points at /usr/lib64/..., which doesn't exist in the Ubuntu image -> use a bare soname,
#    resolved through /.singularity.d/libs (where --nv puts libGLX_nvidia.so.0);
#  - singularity's --nv list misses some driver-580 libs (libnvidia-gpucomp, -api, -ngx) -> bind them to /opt/nvextra.
cat > "$CACHE/nvidia_icd.json" <<'JSON'
{ "file_format_version" : "1.0.1", "ICD": { "library_path": "libGLX_nvidia.so.0", "api_version" : "1.3" } }
JSON
BINDS+=(-B "$CACHE/nvidia_icd.json:/etc/vulkan/icd.d/nvidia_icd.json")
[ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ] && BINDS+=(-B /usr/share/glvnd/egl_vendor.d/10_nvidia.json:/usr/share/glvnd/egl_vendor.d/10_nvidia.json)
for f in /usr/lib64/libnvidia-gpucomp.so.* /usr/lib64/libnvidia-api.so.1 /usr/lib64/libnvidia-ngx.so.* \
         /usr/lib64/libnvidia-glvkspirv.so.* /usr/lib64/libnvidia-rtcore.so.* /usr/lib64/libnvoptix.so.*; do
  [ -e "$f" ] && BINDS+=(-B "$f:/opt/nvextra/$(basename "$f")")
done

"$RUNTIME" exec --nv "${BINDS[@]}" \
  --env ACCEPT_EULA=Y,PRIVACY_CONSENT=Y,OMNI_KIT_ACCEPT_EULA=YES,ARENA_ASSETS_PRODUCTION=1,NUM_ENVS="$NUM_ENVS",OUT=/eval/replan,PORT="$PORT",TRAIN_BATCHES="${TRAIN_BATCHES:-16}",EVAL_BATCHES="${EVAL_BATCHES:-4}",PILOT_BATCHES="${PILOT_BATCHES:-2}",EVAL_LABEL="${EVAL_LABEL:-}",EVAL_EXTRA="${EVAL_EXTRA:-}" \
  "$SIF" bash -c "export LD_LIBRARY_PATH=/opt/nvextra:\$LD_LIBRARY_PATH VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json; cd /workspaces/isaaclab_arena && bash replan_gate/exp.sh $*"
echo "[inner] $(date) finished: $*"
