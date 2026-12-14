#!/usr/bin/env bash
# Start the web page (training stays command-line under the hood; logs also print here).
#   ./web.sh [--port 8000] [--host 127.0.0.1]
set -uo pipefail
cd "$(dirname "$0")"
source env.sh
exec python web/server.py "$@"
