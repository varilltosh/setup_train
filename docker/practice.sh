#!/usr/bin/env bash
# Practice the full competition workflow inside a fake VM (Ubuntu 22.04, py3.10, committee stack system-wide, GPU).
#   docker/practice.sh                 # interactive shell
#   docker/practice.sh <command...>    # run one command, e.g.  docker/practice.sh scripts/train.sh configs/experiments/smoke_test.yaml
# Your work lives on the HOST in ~/vm_practice (survives container exit): repo clone, .venv, runs/, motions/.
# The repo is cloned from the COMMITTED state of this repo, exactly like `git clone` on a real VM. Re-sync code with: docker/practice.sh --resync
set -euo pipefail
cd "$(dirname "$0")/.."; SRC="$PWD"; WORK="${VM_PRACTICE_DIR:-$HOME/vm_practice}"
mkdir -p "$WORK/home"
docker image inspect setup-train-vm:reuse >/dev/null 2>&1 || docker build -f docker/Dockerfile.vm --build-arg PREINSTALL=1 -t setup-train-vm:reuse docker/
RESYNC=0; [ "${1:-}" = "--resync" ] && { RESYNC=1; shift; }
CMD=("$@"); [ ${#CMD[@]} -eq 0 ] && CMD=(bash -l)
TTY=(); [ -t 0 ] && TTY=(-it)
docker run --rm "${TTY[@]}" --gpus all --user "$(id -u):$(id -g)" -e HOME=/work/home -e RESYNC=$RESYNC \
  -v "$SRC":/repo:ro -v "$WORK":/work -v "$SRC/motions/processed":/host_motions:ro -w /work \
  setup-train-vm:reuse bash -lc '
    set -e
    git config --global --add safe.directory "*"
    if [ ! -d /work/setup_train/.git ]; then
      echo ">>> first run: git clone + setup.sh (about 3-5 min)"; git clone -q /repo /work/setup_train
      (cd /work/setup_train && ./setup.sh)
    elif [ "$RESYNC" = 1 ]; then (cd /work/setup_train && git pull -q /repo HEAD && echo ">>> code synced to $(git rev-parse --short HEAD)"); fi
    mkdir -p /work/setup_train/motions/processed; cp -n /host_motions/* /work/setup_train/motions/processed/ 2>/dev/null || true
    cd /work/setup_train && source env.sh
    exec "$@"
  ' _ "${CMD[@]}"
