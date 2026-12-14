#!/usr/bin/env bash
# Usage: scripts/train.sh configs/experiments/<name>.yaml [--set training.num_envs=512 ...] [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
[ $# -ge 1 ] || { echo "usage: $0 <experiment.yaml> [--set k=v ...] [--dry-run]"; exit 1; }
exec python scripts/train_exp.py "$@"
