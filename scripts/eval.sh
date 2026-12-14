#!/usr/bin/env bash
# Usage: scripts/eval.sh <run_dir> [checkpoint] [--episodes N] [--workers W] [--dt 0.002 0.005] [--mjcf scene.xml] [--seed S]
# Exports the checkpoint to ONNX and runs the committee simulator (nominal + randomized).
# Writes <run_dir>/eval/summary.json (+ eval/ckpts/<ckpt>/...).
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
[ $# -ge 1 ] || { echo "usage: $0 <run_dir> [checkpoint] [options]"; exit 1; }
exec python tools/eval_run.py "$@"
