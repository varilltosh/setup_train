#!/usr/bin/env bash
# Start the fake competition VM (Ubuntu 22.04, Python 3.10, MuJoCo + MuJoCo-Warp + torch system-wide, GPU).
#   docker/run_vm.sh            # new shell; your files persist in ~/vm_work on the host
# Inside: git clone <url or /repo> setup_train && cd setup_train && ./setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."; SRC="$PWD"
docker image inspect g1-vm:latest >/dev/null 2>&1 || docker build -f docker/Dockerfile.vm --build-arg PREINSTALL=1 -t g1-vm:latest docker/
mkdir -p "$HOME/vm_work"
TTY=(); [ -t 0 ] && TTY=(-it)
exec docker run --rm "${TTY[@]}" --gpus all \
  -v "$HOME/vm_work":/work \
  -v "$SRC":/repo:ro \
  -v /home/skuba/Downloads/g1-23dof-corrected-motion:/input:ro \
  g1-vm:latest "${@:-bash}"
