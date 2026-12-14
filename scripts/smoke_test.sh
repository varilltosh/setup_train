#!/usr/bin/env bash
cd "$(dirname "$0")/.."
source env.sh
echo "== smoke test (MUJOCO_GL=$MUJOCO_GL)"
OUT=$(python scripts/smoke_test.py 2>&1); RC=$?
echo "$OUT"
if [ $RC -ne 0 ] && echo "$OUT" | grep -q "FAIL\] headless render" && [ "$MUJOCO_GL" = egl ]; then
  echo "-- egl render failed, retrying with osmesa"
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  python scripts/smoke_test.py && { echo "NOTE: egl unusable here; set MUJOCO_GL=osmesa before running (env.sh honors it)"; exit 0; }
fi
exit $RC
