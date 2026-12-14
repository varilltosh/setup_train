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

## Measured on the dev laptop (RTX 4060 Laptop 8 GB, 20 thr) — NOT the 4090 VMs
Stage-1 default config, LAFAN1 dance1 (6674 frames padded), policy 512-256-128, 24 steps/env:
| num_envs | env-steps/s | s / iteration | note |
|---|---|---|---|
| 256 | ~9.4k (cold) | 0.51 | smoke_test.yaml, 60 it = 38 s |
| 512 | 21.0k | 0.58 | |
| 1024 | 34.1k | 0.72 | |
| 2048 | 51.0k | 0.96 | |
| 4096 | 60.1k | 1.64 | ~3.8 GB VRAM -> fits in 8 GB |
Extrapolation: 30000 iterations @4096 envs ≈ 13.7 h on this laptop. Stage-2 all-DR-ON at 256 envs costs ~2x per iteration (0.5 -> 1.1 s) because mjlab re-computes model constants on every reset.

## Verified behaviours / findings
- Observation parity (training env vs deploy/mujoco_runner.py, same perturbed state, frames 0/80/400): **max abs diff 1.3e-7** (float32 rounding), per term <= 1.3e-7. Unavoidable differences remain in *dynamics* (training = implicit MuJoCo position actuator at dt 0.005, deploy = explicit PD; MJCF damping/frictionloss/armature differ).
- ONNX exported by tools/export_policy.py is bit-identical in output to the training runner's own exporter (max diff 0.0); obs normalizer `(x-mean)/(std+0.01)` is inside the graph.
- Runner runs at dt 0.005 (decimation 4) and 0.002 (decimation 10); policy rate stays 50 Hz. Runs with only host mujoco+numpy+onnxruntime (tested with the conda mjlab python outside our venv).
- **Explicit PD diverges on MJCFs with zero joint armature** (unitree_ros g1_23dof*.xml: max |q-q_ref| 208 rad at dt 0.005). Runner now substitutes the training armature (from policy_meta.json) whenever an MJCF joint has armature exactly 0 and prints a WARNING. Ask the committee which model/armature they use.
- Quaternion-order auto-detect: frame-to-frame rotation angle is invariant to component permutation, so only whole-clip uprightness can discriminate (implemented; ambiguous for a static root -> assume xyzw + warning).
- fps inference: the TRUE fps is the LARGEST candidate that keeps speeds plausible (over-estimating fps inflates speeds). Inherently ambiguous for slow motions -> always confirm fps at the briefing.
- LAFAN1 29-DoF test clip (dance1_subject2): ankle roll exceeds the 23-DoF limit (±0.26) in ~1000 of 3945 frames; smoothing+clip handles it, expect poor tracking of such frames.
- Policy obs (No-State-Estimation actor) = ref joint pos+vel (46) + torso-anchor ori in robot frame (6, first two matrix columns) + gyro (3) + joint pos-default (23) + joint vel (23) + last action (23) = 124. It uses **global heading vs the reference**: robot must start aligned with motion frame 0.
- Config system: unknown keys raise; DR terms ramp linearly via `domain_randomization.ramp_iterations`; custom pieces live in tools/exp_mdp.py (EMA action filter, foot-slip reward, ramped DR wrapper, critic DR-params obs). Verified by a real stage-2 run with every option ON (15 iterations, no crash).
- Ramp restarts from 0 when a run is resumed (common_step_counter is per-run in our wrapper) — acceptable for stage 2.

## Open questions / not done
- Foot-skate correction not implemented (reported only). Multi-motion/generalist, overnight automation: out of scope per brief.
- History-length > 0 in deploy/mujoco_runner.py assumes oldest->newest stacking; parity test only covers history 0. Verify before using history in a submission.
- Gravity tilt / per-episode dt randomization are committee_sim-only (see RUNBOOK §7).
