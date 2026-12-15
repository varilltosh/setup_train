# Round 1 (Street) – source code

Training pipeline for the submitted ONNX policy (Unitree G1 EDU, 23 DoF). The policy uses the organizers'
80-input observation layout (`interface.json`, `g1-23-pilot-io-v7`) and outputs 23 raw actions.

## Method
- **Algorithm:** PPO (rsl_rl) in mjlab / MuJoCo-Warp, starting from the BeyondMimic-style motion-tracking task
  `Unitree-G1-23DOF-Tracking-No-State-Estimation` from `unitree_rl_mjlab`.
- **Reference:** the organizers' `reference-R1.json` only. `tools/make_ref_motion.py` turns it into the training motion
  with no resampling or filtering (40 fps, frame k = tick k). The joint angles are copied exactly. The pelvis pose is not
  in the file, so it is rebuilt: tilt from `base_up`, the official root pose at the pose-start ticks 256/448/640 and the
  `interface.json` reset at tick 0, and a heading/height that puts the stance feet (`stance`) on the floor.
- **Evaluator-matched setup** (`configs/experiments/committee_r1.yaml`, code in `tools/exp_mdp.py` and `tools/expcfg.py`):
  - timing: 400 Hz physics, 40 Hz control, and the sin/cos phase clock over 896 ticks;
  - observations: the 80 actor inputs in the evaluator's order (`tools/export_policy.py` checks the layout);
  - rewards: shaped on the five scoring criteria (joint angles, pelvis tilt against `base_up`, foot contact against `stance`, stance-foot slip, staying up);
  - falls: root below 0.42 m or torso up below 0.45;
  - starts: 40% of resets at the official start ticks 0/256/448/640.
- **Stage 1** (`committee_r1.yaml`): trained from scratch with mild domain randomisation.
- **Stage 2** (`committee_r1_robust.yaml`): continued from the stage-1 checkpoint with wide domain randomisation, ramped in over 1000 iterations:
  - friction, PD gains, motor strength, mass, payloads, centre-of-mass shift, encoder bias, and joint friction/damping/armature;
  - pushes and sensor noise;
  - committee-style floor bumps (`tools/exp_terrain.py`): a 7×7 grid of 6.6 cm blocks with random heights of 0–2.5 cm, drawn again each episode.
- **Model selection:** each checkpoint was scored with the organizers' `kit/runner.py` on `practice.json`, plus a
  held-out suite of 21 harder conditions (`kit/practice-heldout.json`) via `tools/score_ckpt.py` and `tools/score_robust.py`.
  Checkpoints were picked by evaluator score, not by training reward.

## Reproduce
```
./setup.sh && source env.sh                    # venv + pinned upstream repos (versions.env)
python tools/make_ref_motion.py kit/reference-R1.json --name ref_R1v2     # -> motions/processed/ref_R1v2(.ref).npz
./train_stage1.sh pose:motions/processed/ref_R1v2.npz config:configs/experiments/committee_r1.yaml name:committee_r1v2 training.num_envs:8192
./train_stage2.sh ch:runs/<stage-1 run>/model_750.pt config:configs/experiments/committee_r1_robust.yaml name:committee_r1v2_s2bumps training.num_envs:8192
python tools/score_ckpt.py runs/<run> --watch 120          # exports ONNX + organizers' runner on practice.json
python tools/score_robust.py runs/<run> model_1200          # held-out suite
```
`motions/processed/` already holds the generated `ref_R1v2.npz` and `ref_R1v2.ref.npz`, so the second step is optional.
`selected_model/` holds the resolved config, the per-checkpoint evaluator scores and the score breakdown of the submitted checkpoint.

## Results (organizers' runner, CPU MuJoCo 4.0.1, practice.json)
See `selected_model/`. Submitted checkpoint: stage 2, iteration 1200, ONNX SHA-256 in `selected_model/POLICY_SHA256.txt`.

## Limitations
- Training uses MuJoCo-Warp with implicit position actuators. The evaluator uses CPU MuJoCo with an explicit PD loop, so the gap
  is closed by checking every checkpoint with the organizers' runner, not by bit-exact physics.
- Falls remain on combined hard conditions (weak motors with tall bumps and pushes). The fast left-wrist wave at 13–15 s is
  tracked only loosely, because it costs under 0.1 point.

## Third-party software (not included; fetched at the pinned commits in `versions.env`, or installed from PyPI)
| Component | Version | License | Role |
|---|---|---|---|
| unitree_rl_mjlab (Unitree Robotics) | commit f954f6e | Apache-2.0 | G1 23-DoF model, tracking task, train script |
| unitree_mujoco / unitree_ros (Unitree Robotics) | 1eb6642 / 42af079 | see repos | robot description assets |
| mjlab | 1.6.0 | see package | RL environment framework |
| rsl_rl (rsl-rl-lib, ETH RSL) | 5.4.2 | BSD-3-Clause | PPO |
| MuJoCo / MuJoCo-Warp (Google DeepMind) | 3.11.0 | Apache-2.0 | training physics |
| PyTorch | 2.9.1 | BSD-3-Clause | networks |
| ONNX / onnxruntime | 1.23.2 | Apache-2.0 / MIT | export and check |
Organizer files (`kit/runner.py`, `interface.json`, `reference-R1.json`, `practice.json`) are not included and are used unchanged.
Code was written with AI assistance (Claude), as the rules allow.
