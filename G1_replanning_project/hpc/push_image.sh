#!/usr/bin/env bash
# Stream the locally built Arena Docker image to the cluster and turn it into arena.sif there.
# No local disk needed (docker save is piped over ssh). Uses a booked GPU job for the CPU-heavy build.
#   bash hpc/push_image.sh [hold_jobid]
set -euo pipefail
HOLD="${1:-30696681}"
HOST="${HOST:-Ritesh-HPC}"
ROOT="${ROOT:-/gpfs/scratch/rd3761/rl}"
IMAGE="${IMAGE:-isaaclab_arena:latest}"

docker image inspect "$IMAGE" >/dev/null
echo "==> streaming $IMAGE ($(docker image inspect -f '{{.Size}}' "$IMAGE" | awk '{printf "%.1f GB", $1/1e9}')) to $HOST:$ROOT/cache/arena.tar"
time (docker save "$IMAGE" | ssh -o BatchMode=yes "$HOST" "cat > $ROOT/cache/arena.tar")

echo "==> building $ROOT/arena.sif inside hold job $HOLD"
ssh -o BatchMode=yes "$HOST" "cd $ROOT && srun --jobid $HOLD --overlap bash -lc '
  module load singularity/3.11.5 >/dev/null 2>&1
  export SINGULARITY_TMPDIR=$ROOT/cache/sing_tmp SINGULARITY_CACHEDIR=$ROOT/cache/sing_cache
  mkdir -p \$SINGULARITY_TMPDIR \$SINGULARITY_CACHEDIR
  time singularity build --force arena.sif docker-archive://cache/arena.tar && rm -f cache/arena.tar
  ls -lh arena.sif'"
