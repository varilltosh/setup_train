#!/usr/bin/env bash
# Usage: scripts/export.sh <run_dir> [checkpoint.pt|model_N.pt]   -> <run_dir>/policy.onnx + policy_meta.json
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
[ $# -ge 1 ] || { echo "usage: $0 <run_dir> [checkpoint]"; exit 1; }
python tools/export_policy.py "$@"
