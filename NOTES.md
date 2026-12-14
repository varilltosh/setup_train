# NOTES — decisions, measured numbers, open questions

## Host (dev laptop, 2026-12-14) — NOT the competition VM
- GPU: RTX 4060 Laptop 8 GB (competition VMs: RTX 4090 24 GB) -> throughput numbers here do not transfer.
- i7-13650HX 20 thr, 15 GB RAM. Driver 580.196.07 / CUDA 13.0; no nvcc.
- Stack reused from conda env `mjlab` (py3.12.16): mujoco 3.11.0, mujoco-warp 3.11.0, warp-lang 1.19.0, torch 2.9.1+cu128, mjlab 1.6.0, rsl-rl-lib 5.4.2, onnxruntime-gpu 1.23.2.
- No committee-provided files exist on this machine.

## Environment design
- `./.venv` = `python -m venv --system-site-packages` on the interpreter that already has MuJoCo (PYTHON=...). Laptop: `PYTHON=~/miniforge3/envs/mjlab/bin/python ./setup.sh`.
- REUSE mode: installs only missing deps (`tools/missing_deps.py`), `--no-deps` for unitree_rl_mjlab, then asserts protected pkgs (mujoco, mujoco-warp, warp-lang, torch, torchvision, numpy) unchanged. FRESH mode installs the pinned runtime.txt.
- unitree_rl_mjlab pinned @ f954f6e (targets mjlab 1.6.0, MuJoCo/Warp 3.11).

## Differences from the prompt
- Task id is `Unitree-G1-23DOF-Tracking-No-State-Estimation` (capital DOF), not `23Dof`.
- unitree_rl_mjlab README says not to use `--no-deps`; we do in REUSE mode on purpose (rule 4), after confirming versions already match its pins.
