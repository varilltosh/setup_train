#!/usr/bin/env bash
# Stage 2 training. Run ./train_stage2.sh --help for options.
set -uo pipefail
cd "$(dirname "$0")"
source env.sh
exec python tools/stage_cli.py stage2 "$@"
