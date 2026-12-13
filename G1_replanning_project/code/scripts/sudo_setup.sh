#!/usr/bin/env bash
# The ONLY step that needs your password: let Docker containers use the RTX 5090.
#   sudo bash code/scripts/sudo_setup.sh
# Uses `systemctl reload` (not restart), so a Docker build that is already running is NOT interrupted.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with: sudo bash $0"; exit 1; }

if ! command -v nvidia-ctk >/dev/null; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update
  apt-get install -y nvidia-container-toolkit
fi
nvidia-ctk runtime configure --runtime=docker
systemctl reload docker          # SIGHUP: picks up the new runtime without killing running builds
sleep 2
docker info 2>/dev/null | grep -i runtimes
echo "Done. Test: docker run --rm --runtime=nvidia --gpus all ubuntu:24.04 nvidia-smi -L"
