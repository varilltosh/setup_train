#!/usr/bin/env bash
# Usage: scripts/convert_motion.sh <committee_pose_file> <name> [--config configs/experiments/x.yaml] [--fps F] [--quat-order xyzw|wxyz] [--cutoff HZ] ...
# -> motions/processed/<name>.{csv,npz,report.json} + <name>.mp4 (kinematic replay). READ THE WARNINGS + report.json.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
IN="$1"; NAME="$2"; shift 2
python tools/load_motion.py "$IN" --name "$NAME" "$@"
python tools/replay_kinematic.py "motions/processed/$NAME.csv" --out "motions/processed/$NAME.mp4" --max-seconds 30
echo "replay video: motions/processed/$NAME.mp4"
