#!/usr/bin/env bash
# Usage: docker/test_in_docker.sh [reuse|fresh]
# Builds a VM-like image, `git clone`s THIS repo (committed state only) into it and runs ./setup.sh there.
#   reuse = committee stack preinstalled system-wide (expected on the VMs)
#   fresh = nothing preinstalled (fallback path)
set -euo pipefail
MODE="${1:-reuse}"; cd "$(dirname "$0")/.."; ROOT="$PWD"
PRE=1; [ "$MODE" = fresh ] && PRE=0
docker build -f docker/Dockerfile.vm --build-arg PREINSTALL=$PRE -t setup-train-vm:$MODE docker/
docker run --rm --gpus all -v "$ROOT":/repo:ro setup-train-vm:$MODE bash -lc '
  set -e; git config --global --add safe.directory "*"
  git clone -q /repo /work/setup_train && cd /work/setup_train
  echo "--- cloned: $(git rev-parse --short HEAD)"; nvidia-smi -L || true
  ./setup.sh
  source env.sh && python -m pytest tests -q 2>&1 | tail -3
'
