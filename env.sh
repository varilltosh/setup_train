# Source me: `source env.sh`. Activates the project venv and sets headless GL.
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$_ROOT"
[ -f "$_ROOT/.venv/bin/activate" ] && source "$_ROOT/.venv/bin/activate"
# Headless rendering: egl first; scripts/smoke_test.sh falls back to osmesa if egl fails.
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
export PYTHONPATH="$_ROOT:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1   # keep foreign (ROS) pytest plugins out
