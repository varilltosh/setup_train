#!/usr/bin/env bash
# Fill ./wheels with everything setup.sh may need except the protected host stack
# (torch/mujoco/warp/numpy). Run with internet; then rsync/zip ./wheels to the VMs.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python tools/missing_deps.py third_party/unitree_rl_mjlab/requirements/runtime.txt --skip none >/dev/null 2>&1 || true
grep -vE '^(mujoco|mujoco-warp|warp-lang|torch|torchvision|numpy|triton)(==|$)' third_party/unitree_rl_mjlab/requirements/runtime.txt | grep -v '^#' | sed 's/ *;.*//' | sort -u > /tmp/wheel_reqs.txt
cat extras.txt | grep -v '^#' >> /tmp/wheel_reqs.txt
pip download -d wheels -r /tmp/wheel_reqs.txt || echo "some wheels failed (platform-specific?), see output"
du -sh wheels
