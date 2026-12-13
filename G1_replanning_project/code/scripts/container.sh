#!/usr/bin/env bash
# Sync replan_gate into the Arena checkout and open (or attach to) the Arena container.
#   bash code/scripts/container.sh
set -euo pipefail
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARENA_DIR="${ARENA_DIR:-$(dirname "$PROJ")/IsaacLab-Arena}"
rsync -a --delete "$PROJ/code/replan_gate/" "$ARENA_DIR/replan_gate/"
cp "$PROJ/code/scripts/exp.sh" "$ARENA_DIR/replan_gate/exp.sh"
cd "$ARENA_DIR"
exec ./docker/run_docker.sh
