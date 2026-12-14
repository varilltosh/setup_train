#!/usr/bin/env bash
# Stage 1 training. Run ./train_stage1.sh --help for options.
set -uo pipefail
cd "$(dirname "$0")"
source env.sh
exec python tools/stage_cli.py stage1 "$@"
