#!/usr/bin/env bash
# One-command environment setup for a competition VM (or this laptop).
#   ./setup.sh                      # auto: reuse host packages if present
#   PYTHON=/path/to/python ./setup.sh   # pick the interpreter that has the committee's MuJoCo
#   OFFLINE=1 ./setup.sh            # install only from ./wheels (no internet)
# Never installs/upgrades/removes anything outside ./.venv.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
# Show everything on screen AND keep a copy in setup.log
exec > >(tee -a setup.log) 2>&1
echo "##### setup.sh started $(date '+%F %T')"
STEP_T0=$SECONDS
tick() { echo "   [+$((SECONDS-STEP_T0))s total] $(date +%T)"; }
source versions.env
PYTHON="${PYTHON:-python3}"
PROTECTED="mujoco,mujoco-warp,warp-lang,torch,torchvision,numpy,triton"
PIPFLAGS=()
if [ "${OFFLINE:-0}" = 1 ]; then
  [ -d "$ROOT/wheels" ] || { echo "OFFLINE=1 but $ROOT/wheels does not exist (build it with scripts/build_wheel_cache.sh and copy it here)"; exit 1; }
  PIPFLAGS+=(--no-index --find-links "$ROOT/wheels")
elif [ -d "$ROOT/wheels" ]; then
  PIPFLAGS+=(--find-links "$ROOT/wheels")   # use the local cache when present; otherwise plain PyPI
fi

# >>> python selection: mjlab / torch 2.9 / MuJoCo 3.11 need Python 3.10-3.13
pyok() { "$1" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; }
if ! pyok "$PYTHON"; then
  echo "== $PYTHON is $($PYTHON --version 2>&1 || echo 'missing'): the training stack needs Python 3.10-3.13"
  FOUND=""
  for c in python3.12 python3.11 python3.10 python3.13; do
    if command -v "$c" >/dev/null && pyok "$c"; then FOUND=$(command -v "$c"); break; fi
  done
  if [ -z "$FOUND" ] && [ "${GET_PYTHON:-0}" = 1 ]; then
    echo "   GET_PYTHON=1: installing a private Python 3.12 with uv (in your home folder; no sudo, system Python untouched)"
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv >/dev/null; then
      { command -v curl >/dev/null && curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh; } | sh \
        || { echo "   could not download uv (needs curl or wget + internet)"; exit 1; }
    fi
    uv python install 3.12 && FOUND=$(uv python find 3.12)
  fi
  if [ -z "$FOUND" ]; then
    cat <<'MSG'
   No Python 3.10-3.13 found. Pick one:
     GET_PYTHON=1 ./setup.sh               # downloads a private Python 3.12 into ~/.local (no sudo, nothing system-wide)
     PYTHON=/path/to/python3.12 ./setup.sh # use one you already have (e.g. from conda)
MSG
    exit 1
  fi
  PYTHON="$FOUND"
  echo "   -> using $PYTHON ($($PYTHON --version))"
fi
# <<< python selection

echo "== [1/6] host python: $($PYTHON --version) ($(command -v $PYTHON))"
HOST_STATE=$($PYTHON - <<'PY'
import importlib, json
out = {}
for m in ["mujoco", "mujoco_warp", "warp", "torch", "onnxruntime"]:
    try:
        mod = importlib.import_module(m)
        out[m] = getattr(mod, "__version__", "?")
    except Exception as e:
        out[m] = None
print(json.dumps(out))
PY
)
echo "   host packages: $HOST_STATE"
REUSE=$($PYTHON -c "import json,sys; d=json.loads(sys.argv[1]); print(int(all(d[k] for k in ['mujoco','mujoco_warp','warp','torch'])))" "$HOST_STATE")
[ "$REUSE" = 1 ] && echo "   -> REUSE mode (host stack found, will not be modified)" || echo "   -> FRESH mode (host stack incomplete; will install pinned stack inside .venv)"

echo "== [2/6] third_party repos (pinned)"
mkdir -p third_party
clone() { # name url commit
  if [ ! -d "third_party/$1/.git" ]; then echo "   cloning $1 (large: shows progress below)"; git clone --progress "$2" "third_party/$1" || { echo "   clone $1 failed (offline?). Copy third_party/ from another VM."; return 1; }; fi
  git -C "third_party/$1" fetch origin 2>&1 | tail -2 || true
  git -C "third_party/$1" checkout -q "$3"
  echo "   $1 @ $(git -C third_party/$1 rev-parse --short HEAD)"; tick
}
clone unitree_rl_mjlab "$UNITREE_RL_MJLAB_URL" "$UNITREE_RL_MJLAB_COMMIT"
clone unitree_mujoco "$UNITREE_MUJOCO_URL" "$UNITREE_MUJOCO_COMMIT" || true
clone unitree_ros "$UNITREE_ROS_URL" "$UNITREE_ROS_COMMIT" || true

tick
echo "== [3/6] venv"
pyver() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null; }
if [ -x .venv/bin/python ] && [ "$(pyver .venv/bin/python)" != "$(pyver "$PYTHON")" ]; then
  echo "   .venv was made with Python $(pyver .venv/bin/python), now using $(pyver "$PYTHON"): rebuilding it"
  rm -rf .venv
fi
if [ ! -f .venv/bin/activate ] || [ ! -x .venv/bin/python ]; then
  [ -d .venv ] && { echo "   removing broken .venv (left by an earlier failed run)"; rm -rf .venv; }
  if ! $PYTHON -m venv --system-site-packages .venv 2> .venv_err.txt; then
    # Ubuntu/Debian strip ensurepip unless python3-venv is installed. Do NOT apt-install on the host:
    # build the venv without pip and bootstrap pip with the official get-pip.py instead (user space only).
    echo "   '$PYTHON -m venv' failed: $(head -c 300 .venv_err.txt | tr '\n' ' ')"
    echo "   -> fallback: venv --without-pip + get-pip.py (no system packages touched)"
    rm -rf .venv
    $PYTHON -m venv --system-site-packages --without-pip .venv || { echo "cannot create a venv with $PYTHON. Fix: sudo apt install python3-venv (or python3.X-venv)"; exit 1; }
    $PYTHON -c "import urllib.request; urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', '.get-pip.py')" \
      || { echo "cannot download get-pip.py (offline?). Fix: sudo apt install python3-venv, or copy .venv from another machine"; exit 1; }
    .venv/bin/python .get-pip.py -q && rm -f .get-pip.py
  fi
  rm -f .venv_err.txt
fi
source .venv/bin/activate
python -m pip --version | sed 's/^/   /'
pip install "${PIPFLAGS[@]}" packaging || true

tick
echo "== [4/6] install (pip output below)"
REQ=third_party/unitree_rl_mjlab/requirements/runtime.txt
if [ "$REUSE" = 1 ]; then
  # snapshot protected versions
  python - <<'PY' > .protected_before.txt
from importlib import metadata
for n in "mujoco mujoco-warp warp-lang torch torchvision numpy".split():
    try: print(n, metadata.version(n))
    except Exception: pass
PY
  python tools/missing_deps.py "$REQ" --skip "$PROTECTED" > .missing.txt || true
  echo "   missing (non-protected) deps: $(wc -l < .missing.txt)"
  [ -s .missing.txt ] && pip install "${PIPFLAGS[@]}" --no-deps -r .missing.txt
  pip install "${PIPFLAGS[@]}" --no-deps -e third_party/unitree_rl_mjlab
else
  pip install "${PIPFLAGS[@]}" -e third_party/unitree_rl_mjlab
fi
pip install "${PIPFLAGS[@]}" -r extras.txt --constraint <(python - <<'PY'
from importlib import metadata
for n in "mujoco mujoco-warp warp-lang torch torchvision numpy".split():
    try: print(f"{n}=={metadata.version(n)}")
    except Exception: pass
PY
)

echo "== [5/6] verify host stack unchanged"
if [ "$REUSE" = 1 ]; then
  python - <<'PY' > .protected_after.txt
from importlib import metadata
for n in "mujoco mujoco-warp warp-lang torch torchvision numpy".split():
    try: print(n, metadata.version(n))
    except Exception: pass
PY
  diff .protected_before.txt .protected_after.txt && echo "   protected packages unchanged"
  # Also confirm they resolve to the HOST copy, not a venv copy
  python - <<'PY'
import mujoco, sys
assert ".venv" not in mujoco.__file__, f"venv shadows host mujoco: {mujoco.__file__}"
print("   mujoco from", mujoco.__file__)
PY
fi

echo "== [6/6] lock + smoke"
{ for r in unitree_rl_mjlab unitree_mujoco unitree_ros; do echo "# $r $(git -C third_party/$r rev-parse HEAD 2>/dev/null)"; done; pip freeze 2>/dev/null; } > requirements.lock
source env.sh
bash scripts/smoke_test.sh
echo "== unit tests"
python -m pytest tests -q
tick
echo "SETUP OK  (full log: $ROOT/setup.log)"
