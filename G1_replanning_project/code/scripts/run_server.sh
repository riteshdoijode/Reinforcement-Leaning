#!/usr/bin/env bash
# Start the GR00T N1.6 policy server on the host GPU (keep this terminal open).
#   bash code/scripts/run_server.sh            # PORT=5555 by default
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARENA_DIR="${ARENA_DIR:-$(dirname "$PROJ")/IsaacLab-Arena}"
CKPT="${CKPT:-${MODELS:-$HOME/models}/isaaclab_arena/locomanipulation_tutorial/checkpoint-20000}"
cd "$ARENA_DIR/submodules/Isaac-GR00T"
exec uv run python gr00t/eval/run_gr00t_server.py \
  --modality-config-path ../../isaaclab_arena_gr00t/embodiments/g1/g1_sim_wbc_data_config.py \
  --model-path "$CKPT" \
  --embodiment-tag NEW_EMBODIMENT \
  --device cuda --host 127.0.0.1 --port "${PORT:-5555}"
