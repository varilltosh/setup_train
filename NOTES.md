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

## Phase 0 — verified robot spec (tools/dump_robot_spec.py -> robot_spec.json)
Task `Unitree-G1-23DOF-Tracking-No-State-Estimation`; 23 joints = 6/leg + waist_yaw + 5/arm (shoulder p/r/y, elbow, wrist_roll). Order = legs (L then R), waist_yaw, left arm, right arm. Total mass 32.107 kg.
| Item | Prompt | Verified in code |
|---|---|---|
| physics dt / decimation / control | dt 0.002 (Unitree) | task: **dt 0.005, decimation 4 -> 50 Hz policy (0.02 s)**; episode 10 s |
| Unitree sim default dt | 0.002 | unitree_mujoco simulate_python SIMULATE_DT = 0.005; g1 MJCF `<option>` is the MuJoCo default 0.002 |
| Knee effort | 120 EDU / 90 base | **139 N·m** (7520-22), hip_roll 139 in mjlab (88 in unitree_mujoco MJCF!), hip pitch/yaw/waist 88, ankle 50 (2x5020), arm 25 |
| Gains (kp/kd) | 40/2.5 etc | hip pitch/yaw/waist 40.18/2.56; hip roll/knee 99.10/6.31; ankle 28.5/1.81; arms 14.25/0.91 (10 Hz, zeta 2 from armature) |
| Action scale | | 0.25*effort/kp per joint: 0.5475 / 0.3507 / 0.4386 |
| Actuator model | explicit PD | mjlab = MuJoCo built-in position actuator (implicit damping); deploy runner must use explicit PD + clip per brief; difference noted |
| Joint damping/frictionloss | | mjlab 0/0; unitree_mujoco MJCF 0.05/0.2, armature 0.01 uniform (training uses per-motor armature 0.0036–0.0251) |
- **unitree_mujoco `g1_23dof.xml`/`scene_23dof.xml` actually contains 29 joints/29 motors** (waist roll/pitch, wrist pitch/yaw present); only `unitree_ros` `g1_23dof*.xml` are true 23-DoF (actuator-less). Our runner must map by name and drive only the 23 policy joints; extra joints need holding (PD to 0) or the committee's 23-DoF model.
- unitree_ros g1_23dof_rev_1_0.xml mass 32.107 kg == mjlab; g1_23dof.xml 34.131 kg (older torso).
- Observation (No-State-Estimation actor): command (ref joint pos+vel), motion_anchor_ori_b, base_ang_vel, joint_pos, joint_vel, last action. Anchor body = torso_link. Terminations: anchor z err 0.25, anchor ori 0.8, ee z 0.25 (ankles + wrists).
- Reward weights (code): root pos .5 (σ.3), root ori .5 (.4), body pos 1 (.3), body ori 1 (.4), lin vel 1 (1.0), ang vel 1 (3.14), action_rate -0.1, joint_limit -10, self_collision -10.
- PPO defaults: 512-256-128 ELU, lr 1e-3 adaptive (kl .01), epochs 5, minibatch 4, gamma .99, lam .95, clip .2, entropy .005, 24 steps/env, save every 500.
- Motion CSV for csv_to_npz: columns = xyz, quat **xyzw**, 23 joints (converter reorders to wxyz). NPZ keys: fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w (all bodies of the entity).
