# RUNBOOK — G1 23-DoF motion tracking (Bangkok, Dec 15–18 2026)

## QUICK START (the whole day in 4 commands)
```bash
git clone <repo url> setup_train && cd setup_train
./setup.sh                                                   # 1. install + smoke tests + unit tests -> "SETUP OK"
./train_stage1.sh pose:/path/to/committee_motion.csv --iters:3000 --envs:8192
#    -> prints STAGE1 RESULT: run folder, last checkpoint, packaged ONNX, and the exact stage-2 command
./train_stage2.sh ch:runs/<stage1 run>/model_N.pt --iters:2000 --envs:8192
#    -> prints STAGE2 RESULT (wide domain randomization + smoothness; defaults in configs/presets/stage2.yaml)
```
* Any config key can be appended as `--key:value`, e.g. `--rewards.action_rate_l2.weight:-0.2 --training.seed:2` (see §7). Shortcuts: `iters envs seed save lr name config`.
* Loader options for stage 1: `--fps:30 --quat:wxyz --cutoff:7`. A `pose:` that is already a processed `.npz` is used as is.
* `config:` picks the "behind" defaults file (default stage 1: `configs/experiments/stage1_default.yaml`, stage 2: `configs/experiments/stage2_robust.yaml`).
* Ctrl-C stops cleanly and still prints the result paths. Stage 2 continues the iteration count of stage 1 (model_699 -> model_700…).
### Optional: web page instead of typing commands
```bash
./web.sh                       # then open http://127.0.0.1:8000  (training logs also print in this terminal)
```
Tabs: **1 Motion** (upload the pose file or give a path on the VM, conversion options, report + replay video) ->
**2 Stage 1** (every config key as a form, defaults from the config files, changed rows are yellow, only those are sent) ->
**3 Stage 2** (pick a Stage-1 checkpoint; settings that must match it are locked) -> **4 Runs & downloads** (policy package / whole run as zip).
The bottom panel always shows the running job: progress bar, ETA, reward curve, log, Stop button (= Ctrl-C, checkpoints are kept).
One job at a time. It only calls the same scripts as the commands above, so the command line keeps working.
Each tab also shows the **exact command line** for the current settings (📋 Copy): build it in the page, paste it into any terminal (e.g. an EC2 over SSH). `./convert.sh pose:<file> [--quat:wxyz ...]` converts without training.
On a VM that you reach over SSH: `ssh -L 8000:localhost:8000 <vm>` on your laptop, then open http://localhost:8000.
`./web.sh --host 0.0.0.0` exposes it to the network **without a login**: only on a trusted network.
Motion option `--ground:per_frame` (also on the Motion tab) puts the lowest foot on the floor in every frame. Use it when the report says FLOATING; it also removes real jumps.

* `runs/LATEST_STAGE1.txt` / `LATEST_STAGE2.txt` hold the last result paths. Evaluate: `scripts/eval.sh <run folder> model_N.pt --episodes 200`.

Deadlines (Bangkok): announce **Dec 15 10:00** · preliminary **Dec 16 12:00** · final **Dec 18 09:00**.
Everything below is tested on the dev laptop (RTX 4060 8 GB). **Re-measure speed on the first 4090 VM.**

## 0. What is where
| path | purpose |
|---|---|
| `setup.sh`, `env.sh`, `versions.env`, `requirements.lock` | one-command environment; pinned repos |
| `scripts/convert_motion.sh` | committee pose file -> processed motion (+ kinematic replay MP4) |
| `scripts/train.sh <yaml>` | train one experiment -> `runs/<name>_<host>_<ts>/` |
| `scripts/export.sh <run> [ckpt]` | ONNX (normalizer baked in) + `policy_meta.json` |
| `scripts/eval.sh <run> [ckpt]` | committee simulator -> `<run>/eval/summary.json` |
| `tools/compare_runs.py <folder>` | table + `compare.csv` over runs from all machines |
| `eval/select_best.py <folder>` | gate (99% nominal, 95% randomized) -> lowest MPJPE -> lowest jerk |
| `deploy/mujoco_runner.py` | plain CPU MuJoCo + onnxruntime runner (explicit PD) |
| `configs/base.yaml`, `configs/presets/`, `configs/experiments/` | every knob (see §7) |
| `configs/committee_sim.yaml` | evaluator randomization ranges |
| `NOTES.md` | measured numbers / decisions / open questions |

## 1. New VM (≈5–10 min)
```bash
git clone <our repo url> setup_train && cd setup_train
# If the committee's MuJoCo lives in a specific python/conda env, point PYTHON at it:
#   PYTHON=/path/to/python ./setup.sh          (default: python3)
./setup.sh               # venv(--system-site-packages), pinned third_party repos, extras, smoke tests
#   no internet?   OFFLINE=1 ./setup.sh        (needs ./wheels from scripts/build_wheel_cache.sh + third_party/ copied over)
source env.sh            # activates .venv, MUJOCO_GL=egl (setup/smoke_test fall back to osmesa automatically)
```
`setup.sh` REUSE mode never touches the committee's mujoco / mujoco-warp / warp / torch / numpy (it diffs versions before/after and fails loudly). If it says FRESH mode on a VM that should already have them, **stop and check `PYTHON=`**.
Check `bash scripts/smoke_test.sh` — all 6 lines `[PASS]`.

## 2. Convert the committee's files (Dec 15 ≈10:30)
```bash
scripts/convert_motion.sh /path/to/committee_motion.csv motionA                 # fps from file / inferred
scripts/convert_motion.sh file.pkl motionA --fps 30 --quat-order wxyz --cutoff 7   # explicit overrides
```
* **Read the printed `[detect]`, `[fps]`, `[quat]`, `[clip]` lines and `WARNING`s**, then open `motions/processed/motionA.report.json` and watch `motionA.mp4`.
* Heavy ankle-roll clipping means the file is outside the 23-DoF limits (ankle roll ±0.26 rad); smoothing 7 Hz is the default, `--cutoff 0` disables.
* Output `motions/processed/motionA.npz` is what training consumes (made by the repo's own `csv_to_npz.py`, identical FK). Copy `motions/processed/` to every VM (`rsync`).
* Not implemented: foot-skate **correction** (reported only), IK re-fit (29→23 is a name projection only).

## 3. Write / assign experiment YAMLs (Dec 15 ≈11:00)
Copy `configs/experiments/stage1_default.yaml`, change only what differs, set `motions.files: [motions/processed/motionA.npz]`.
Unknown or misspelled keys **raise an error** (try `scripts/train.sh X.yaml --dry-run` first: resolves everything in ~10 s without training).
One-off overrides without editing: `scripts/train.sh X.yaml --set training.num_envs=2048 rewards.action_rate_l2.weight=-0.2`.
Stage 2: `stage: stage2` loads `configs/presets/stage2.yaml` (wide DR + smoothness rewards, lower LR) and `training.resume_run: runs/<stage1 run>` continues from its latest checkpoint (or `training.init_checkpoint: path/model_N.pt`).

## 4. Train (long runs: use tmux)
```bash
tmux new -s train
scripts/train.sh configs/experiments/stage1_default.yaml --machine vm3     # run folder: runs/<name>_vm3_<timestamp>/
tensorboard --logdir runs --port 6006                                      # in another pane
```
Checkpoint every `training.save_interval` iterations (`model_N.pt`, plus the training exporter's `policy.onnx`). Ctrl-C is safe: `train_info.json` and `training_log.csv` are still written.
Throughput on the laptop (RTX 4060 8 GB, 1 motion): see NOTES.md. A 4090 should be markedly faster; **write the VM number into NOTES.md after the first 2 minutes**.

## 5. Export → eval → collect → compare → pick
```bash
scripts/export.sh runs/<run> [model_N.pt]                 # -> policy.onnx + policy_meta.json (obs normalizer inside)
scripts/eval.sh   runs/<run> model_N.pt --episodes 200 --workers 8 --dt 0.002 0.005 \
                  [--mjcf /path/to/committee_scene.xml]   # nominal + randomized; videos of 3 worst episodes
# on the collecting machine:
rsync -av vm1:setup_train/runs/ all_runs/ ; rsync -av vm2:setup_train/runs/ all_runs/ ; ...   # runs are self-contained (config, logs, ckpts, eval)
python tools/compare_runs.py all_runs                      # table + all_runs/compare.csv, only differing config keys
python eval/select_best.py all_runs                        # ranking + path of the winning .onnx
```
Run-folder checkpoints are large; to ship just a candidate: `policy_model_N.onnx` + `policy_model_N_meta.json` + the motion `.npz`.
Test any ONNX on the committee's own MJCF: `python deploy/mujoco_runner.py --onnx X.onnx --motion m.npz --mjcf scene.xml --dt 0.005 --video out.mp4` (needs only mujoco + numpy + onnxruntime; works outside our venv).

## 6. Suggested timeline
* Dec 15 10:30–12:00 setup/convert/launch **stage 1 on all 6** (vary seed / sampling / rewards / DR as you design).
* Dec 15 evening → Dec 16 06:00 train; eval the best checkpoints; **stage 2** from the best stage-1 run; keep one stage-1 fallback.
* Dec 16 09:00 pick the preliminary submission (`select_best.py`), submit before 12:00.
* Dec 16 → 18 09:00 stage-2 variants, harsher `configs/committee_sim.yaml`, re-rank, final submission.

## 7. Config reference (generated from configs/base.yaml — edit the yaml comments, then `python tools/gen_config_ref.py RUNBOOK.md`)
<!-- CONFIG_REF_START -->
| key | default | meaning |
|---|---|---|
| `name` | `base` | experiment name (run folder prefix). Set in each experiment. |
| `stage` | `stage1` | stage1 / stage2 -> loads configs/presets/<stage>.yaml under your overrides |
| `task` | `Unitree-G1-23DOF-Tracking-No-State-Estimation` | registered mjlab task id (No-State-Estimation = actor has no root pos/lin-vel) |
| `gpu` | `0` | CUDA device index on this machine |
| `motions.files` | `[]` | processed .npz from tools/load_motion.py. v1: exactly ONE file (specialist). >1 => error (generalist not implemented) |
| `motions.loader.cutoff_hz` | `7.0` | Butterworth low-pass (0 = off) |
| `motions.loader.pad_start_s` | `1.0` | blend from default stance into frame 0 |
| `motions.loader.pad_end_s` | `1.0` | hold last frame |
| `motions.loader.fps` | `null` | force input fps (null = file value / inference) |
| `motions.loader.quat_order` | `auto` | auto / xyzw / wxyz |
| `training.num_envs` | `4096` | parallel envs; GPU memory ~0.9 MB per env (8 GB laptop: <=8192, 24 GB RTX 4090: ~20000) |
| `training.max_iterations` | `30000` | PPO iterations (this repo default 30001) |
| `training.seed` | `1` |  |
| `training.num_steps_per_env` | `24` | rollout length |
| `training.learning_rate` | `1.0e-3` | initial lr (schedule below) |
| `training.lr_schedule` | `adaptive` | adaptive (KL-based) / fixed |
| `training.desired_kl` | `0.01` | target KL for adaptive schedule |
| `training.entropy_coef` | `0.005` |  |
| `training.num_learning_epochs` | `5` | PPO epochs |
| `training.num_mini_batches` | `4` |  |
| `training.gamma` | `0.99` |  |
| `training.lam` | `0.95` | GAE lambda |
| `training.clip_param` | `0.2` |  |
| `training.max_grad_norm` | `1.0` |  |
| `training.value_loss_coef` | `1.0` |  |
| `training.init_noise_std` | `1.0` | initial action std |
| `training.actor_hidden` | `[512, 256, 128]` |  |
| `training.critic_hidden` | `[512, 256, 128]` |  |
| `training.activation` | `elu` | elu / relu / tanh / selu ... |
| `training.save_interval` | `500` | checkpoint every N iterations |
| `training.init_checkpoint` | `null` | path to .pt to start FROM (fine-tune), e.g. stage-1 model |
| `training.resume_run` | `null` | alternative: run dir (runs/xxx); uses its latest model_*.pt (stage 2) |
| `training.video` | `false` | periodic training videos (slow) |
| `timing.physics_dt` | `0.005` | seconds (task default 0.005; unitree_mujoco default 0.002) |
| `timing.decimation` | `4` | physics steps per policy step -> control dt = physics_dt*decimation (0.02 = 50 Hz) |
| `timing.episode_length_s` | `10.0` |  |
| `observations.history_length` | `0` | N-step actor proprio history (0 = none, 5 = last 5 frames) |
| `observations.future_frames` | `1` | reference frames fed to actor; only 1 is supported by MotionCommand (else error) |
| `observations.actor_privileged` | `false` | true -> task with state estimation (root pos/lin vel in actor). Keep false for deployment w/o estimator |
| `observations.critic_dr_params` | `false` | critic additionally sees sampled randomization params (kp/kd/effort/mass/friction...) |
| `observations.delay_steps` | `[0, 0]` | observation delay range in POLICY steps (actor terms), e.g. [0, 1] |
| `observations.noise.enabled` | `true` | actor observation corruption |
| `observations.noise.anchor_ori` | `0.05` | +/- uniform (also stands in for 'gravity' noise) |
| `observations.noise.anchor_pos` | `0.25` | only if actor_privileged |
| `observations.noise.base_lin_vel` | `0.5` | only if actor_privileged |
| `observations.noise.base_ang_vel` | `0.2` |  |
| `observations.noise.joint_pos` | `0.01` |  |
| `observations.noise.joint_vel` | `0.5` |  |
| `rewards.motion_global_root_pos` | `{weight: 0.5, std: 0.3}` |  |
| `rewards.motion_global_root_ori` | `{weight: 0.5, std: 0.4}` |  |
| `rewards.motion_body_pos` | `{weight: 1.0, std: 0.3}` |  |
| `rewards.motion_body_ori` | `{weight: 1.0, std: 0.4}` |  |
| `rewards.motion_body_lin_vel` | `{weight: 1.0, std: 1.0}` |  |
| `rewards.motion_body_ang_vel` | `{weight: 1.0, std: 3.14}` |  |
| `rewards.action_rate_l2` | `{weight: -0.1}` |  |
| `rewards.joint_limit` | `{weight: -10.0}` |  |
| `rewards.self_collisions` | `{weight: -10.0}` |  |
| `rewards.joint_acc_l2` | `{weight: 0.0}` | suggested -2.5e-7 |
| `rewards.joint_torques_l2` | `{weight: 0.0}` | suggested -1e-5 |
| `rewards.action_acc_l2` | `{weight: 0.0}` | action 2nd difference, suggested -0.05 |
| `rewards.foot_slip` | `{weight: 0.0, height_thresh: 0.07}` | suggested -0.1 ; contact proxy = ankle link z < thresh |
| `terminations.anchor_pos_z` | `0.25` | /anchor z error/ m |
| `terminations.anchor_ori` | `0.8` | projected-gravity z error |
| `terminations.ee_body_pos_z` | `0.25` | ankle/wrist z error m |
| `sampling.mode` | `adaptive` | adaptive / uniform / start |
| `sampling.kernel_size` | `1` | smoothing kernel over time bins |
| `sampling.lambda` | `0.8` |  |
| `sampling.uniform_ratio` | `0.1` | fraction of uniform sampling mixed in |
| `sampling.alpha` | `0.001` |  |
| `sampling.pose_range` | `{x: 0.05, y: 0.05, z: 0.01, roll: 0.1, pitch: 0.1, yaw: 0.2}` |  |
| `sampling.joint_position_range` | `0.1` |  |
| `action.scale_multiplier` | `1.0` | multiplies the per-joint action scale (0.25*effort/kp) |
| `action.ema_filter` | `false` | a = alpha*a_t + (1-alpha)*a_prev_filtered; SAME in deploy/mujoco_runner.py |
| `action.ema_alpha` | `0.6` |  |
| `action.delay_steps` | `[0, 0]` | action/actuator command delay in POLICY steps (converted to physics steps) |
| `domain_randomization.ramp_iterations` | `0` | linear ramp of all ranges from nominal to full over N PPO iterations (0 = immediately full) |
| `domain_randomization.friction` | `{enabled: false, range: [0.3, 1.2]}` | foot geom sliding friction (MuJoCo has one mu; no static/dynamic split) |
| `domain_randomization.link_mass_scale` | `{enabled: false, range: [0.85, 1.15]}` | all links, density scale (mass+inertia consistent) |
| `domain_randomization.torso_payload_kg` | `{enabled: false, range: [-1.0, 3.0]}` |  |
| `domain_randomization.wrist_mass_kg` | `{enabled: false, range: [0.0, 0.7]}` | added per hand |
| `domain_randomization.torso_com_m` | `{enabled: true,  range: [-0.05, 0.05]}` | xyz offset (stage-1 default is ON) |
| `domain_randomization.kp_scale` | `{enabled: false, range: [0.75, 1.25]}` |  |
| `domain_randomization.kd_scale` | `{enabled: false, range: [0.7, 1.3]}` |  |
| `domain_randomization.effort_scale` | `{enabled: false, range: [0.75, 1.1]}` | motor strength / effort limit |
| `domain_randomization.encoder_bias_rad` | `{enabled: true,  range: [-0.01, 0.01]}` | stage-1 default is ON |
| `domain_randomization.joint_frictionloss` | `{enabled: false, range: [0.0, 0.4]}` |  |
| `domain_randomization.joint_damping` | `{enabled: false, range: [0.0, 0.1]}` |  |
| `domain_randomization.joint_armature_scale` | `{enabled: false, range: [0.8, 1.25]}` |  |
| `domain_randomization.push` | `{enabled: true, interval_s: [1.0, 3.0], lin_vel: 0.5, ang_vel: 0.0}` | uniform +/- ; stage-1 default |
<!-- CONFIG_REF_END -->

Not supported (stated, not silently ignored): `observations.future_frames != 1` (MotionCommand uses the current frame only); gravity tilt and per-episode physics-dt randomization **in training** (mjlab has a global model gravity/dt — both are covered in `committee_sim.py`; a different fixed `timing.physics_dt` per machine *is* supported); >1 motion per run; static vs dynamic friction (MuJoCo has one sliding coefficient).

## 8. Questions for the Dec 15 10:00 briefing
1. **Exact MJCF** (file, 23- or 29-joint model? note unitree_mujoco's "g1_23dof.xml" really has 29 joints) and is it the same as `third_party/unitree_ros/.../g1_23dof_rev_1_0.xml`?
2. **Torque limits** per joint (training uses 88 hip pitch/yaw/waist, **139 hip roll/knee**, 50 ankle, 25 arms; unitree_mujoco MJCF has hip_roll 88) and the actuator model (ideal torque motor vs position actuator).
3. **PD gains** the committee applies (training kp/kd: 40.2/2.56, 99.1/6.31, 28.5/1.81, 14.25/0.91) — do they replace ours? who runs the PD loop: us (explicit) or them (we output q targets)?
4. **Physics dt / control rate** (training: dt 0.005 × decimation 4 = 50 Hz; Unitree defaults 0.002/0.005), may dt be randomized?
5. **Policy interface**: ONNX / TorchScript / python class? observation provided to us (joint pos/vel, IMU gyro, quaternion?), **is the root pose/velocity available** (our No-State-Estimation policy needs only torso orientation + gyro + reference), who tracks the motion clock?
6. **Initial state**: does the robot start at the motion's first frame (pose + **heading**)? Our policy uses *global* heading relative to the reference — a different start yaw breaks tracking.
7. **Input pose file format**: CSV/NPZ/PKL, 23-DoF? columns, joint order/names, root included? **FPS**, **quaternion order**.
8. Are the **test motions known in advance** (specialist per motion) or hidden (needs a generalist — not built)? One motion or several?
9. **Scoring**: tracking metric definition (MPJPE? joint error? root?), smoothness metric (jerk? action rate?), fall definition, episode length, number of trials, what is randomized and in what ranges, **latency**.
10. **Submission format** (files, ONNX opset/inputs/outputs, metadata, size limits), how many submissions, preliminary vs final rules.
11. Do the **VMs stay on overnight**, is internet available, shared storage, GPU sharing, any wall-clock limits?
