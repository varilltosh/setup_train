#!/usr/bin/env bash
# Training curves in the terminal (works over SSH):  ./progress.sh [runs/<run>] [--watch 30] [--png]
cd "$(dirname "$0")"
source env.sh
exec python tools/progress.py "$@"
