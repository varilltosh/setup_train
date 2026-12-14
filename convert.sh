#!/usr/bin/env bash
# Convert a pose file only (no training):  ./convert.sh pose:/path/motion.csv [--name:x] [--quat:wxyz] [--fps:30] [--ground:per_frame]
set -uo pipefail
cd "$(dirname "$0")"
source env.sh
exec python tools/stage_cli.py convert "$@"
