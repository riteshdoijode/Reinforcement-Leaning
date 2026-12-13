#!/usr/bin/env bash
# One-time setup on the local RTX 5090 machine (host side). Safe to re-run; each step skips if done.
#   bash code/scripts/setup_local.sh
# Needs: sudo (only for the NVIDIA container toolkit), ~80 GB free disk, a Hugging Face login if the
# checkpoint is gated (run `uvx --from huggingface_hub hf auth login` first), and possibly
# `docker login nvcr.io` (user: $oauthtoken, password: an NGC API key) if the Isaac Sim base image pull is refused.
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"          # .../G1_replanning_project
ARENA_DIR="${ARENA_DIR:-$(dirname "$PROJ")/IsaacLab-Arena}"
MODELS="${MODELS:-$HOME/models}"
CKPT="$MODELS/isaaclab_arena/locomanipulation_tutorial/checkpoint-20000"
step() { printf '\n==> %s\n' "$*"; }

step "GPU check"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "$used" -gt 8000 ]; then
  echo "WARNING: ${used} MiB of GPU memory is already in use. Isaac Sim + GR00T need ~20 GB."
  echo "         Stop other GPU jobs (nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv)."
fi
df -h "$HOME" | tail -1

step "NVIDIA container toolkit (Docker GPU access)"
if ! docker info 2>/dev/null | grep -qi 'nvidia'; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi
docker run --rm --runtime=nvidia --gpus all ubuntu:24.04 nvidia-smi -L

step "Isaac Lab Arena release/0.3.1 + submodules -> $ARENA_DIR"
if [ ! -d "$ARENA_DIR/.git" ]; then
  git clone --depth 1 --branch release/0.3.1 https://github.com/isaac-sim/IsaacLab-Arena.git "$ARENA_DIR"
fi
cd "$ARENA_DIR"
# .gitmodules uses SSH URLs; rewrite to HTTPS for this command only (also for nested submodules).
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive --depth 1
grep -qx 'replan_gate/' .git/info/exclude 2>/dev/null || echo 'replan_gate/' >> .git/info/exclude

step "Arena Docker image (first build: 30-60 min, ~60 GB)"
if [ -z "$(docker images -q isaaclab_arena:latest 2>/dev/null)" ]; then
  ./docker/build_docker.sh -t dev -n isaaclab_arena:latest
else
  echo "isaaclab_arena:latest already built"
fi

step "GR00T N1.6 G1 checkpoint -> $CKPT"
mkdir -p "$MODELS" "$HOME/eval" "$HOME/datasets"
if [ ! -f "$CKPT/config.json" ]; then
  uvx --from huggingface_hub hf download --revision gn1_6 nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation --local-dir "$CKPT" \
    --exclude "optimizer.pt" --exclude "global_step*/*"   # skip 42 GB of training state
else
  echo "checkpoint present"
fi

step "GR00T policy-server environment (uv, host side)"
(cd "$ARENA_DIR/submodules/Isaac-GR00T" && uv sync)

step "Copy replan_gate into the Arena checkout (the container mounts the checkout)"
rsync -a --delete "$PROJ/code/replan_gate/" "$ARENA_DIR/replan_gate/"
cp "$PROJ/code/scripts/exp.sh" "$ARENA_DIR/replan_gate/exp.sh"

cat <<EOF

Setup done. Next:
  Terminal 1 (host):       bash $PROJ/code/scripts/run_server.sh
  Terminal 2 (host):       bash $PROJ/code/scripts/container.sh      # opens a shell in the Arena container
  Inside the container:    bash replan_gate/exp.sh smoke
EOF
