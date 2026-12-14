#!/usr/bin/env python3
"""Bundle ONE checkpoint into a self-contained folder to hand to someone else.
  python tools/package_policy.py RUN_DIR [model_N.pt] [--out submission/NAME]
Contains: policy.onnx, policy_meta.json, motion .npz (+ .csv), deploy runner, README with exact usage."""
import argparse, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.export_policy import export, latest_ckpt  # noqa: E402

README = """# G1 23-DoF motion-tracking policy

Files
- policy.onnx       actor network, observation normalizer included. input `obs` [1,{obs_dim}] -> output `actions` [1,23]
- policy_meta.json  joint names (policy order), kp, kd, effort limits, default pose, action scale, dt, decimation, obs layout
- {motion}          reference motion (npz). Policy observation needs its joint_pos/joint_vel and torso orientation.
- mujoco_runner.py  plain CPU MuJoCo + onnxruntime reference implementation (observation math + explicit PD loop)

Run (needs only: numpy, mujoco, onnxruntime)
    python mujoco_runner.py --onnx policy.onnx --motion {motion} --mjcf <23-dof scene.xml> --dt 0.005 --video out.mp4

Contract (what any other simulator must reproduce)
- policy rate = 1/control_dt (see meta: physics_dt {pdt} x decimation {dec} = {cdt} s). Robot must START at motion frame 0 (pose AND heading).
- obs ({obs_dim}) = [ref joint_pos(23), ref joint_vel(23)] at step t, torso-anchor orientation of the reference in the robot torso frame
  (first two columns of the 3x3 rotation matrix, row-major, 6), pelvis gyro (3), joint_pos - default (23), joint_vel (23), previous raw action (23)
- target q = default_joint_pos + action_scale * action     (all arrays by joint NAME order in policy_meta.json)
- torque = kp*(q_target - q) - kd*qd, clipped to the effort limits, applied every physics step
- checkpoint: {ckpt} (iteration {it}) from run {run}
"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("checkpoint", nargs="?"); ap.add_argument("--out")
    a = ap.parse_args()
    run = Path(a.run_dir).resolve()
    ck = Path(a.checkpoint) if a.checkpoint else Path(latest_ckpt(run))
    if not ck.is_absolute() and not ck.exists(): ck = run / ck
    out = Path(a.out) if a.out else ROOT / "submission" / f"{run.name}_{ck.stem}"
    out.mkdir(parents=True, exist_ok=True)
    onnx = export(run, ck, out_name="policy")           # writes into run dir
    import json
    meta = json.load(open(run / "policy_meta.json"))
    shutil.copy(onnx, out / "policy.onnx"); shutil.copy(run / "policy_meta.json", out / "policy_meta.json")
    motion = next(run.glob("*.npz")); shutil.copy(motion, out / motion.name)
    csv = motion.with_suffix(".csv")
    if (ROOT / "motions/processed" / csv.name).exists(): shutil.copy(ROOT / "motions/processed" / csv.name, out / csv.name)
    shutil.copy(ROOT / "deploy" / "mujoco_runner.py", out / "mujoco_runner.py")
    (out / "README.md").write_text(README.format(obs_dim=meta["obs_dim"], motion=motion.name, pdt=meta["physics_dt"], dec=meta["decimation"],
                                                  cdt=meta["control_dt"], ckpt=ck.name, it=meta["iteration"], run=run.name))
    print("packaged ->", out); [print("  ", p.name, f"{p.stat().st_size/1024:.0f} KB") for p in sorted(out.iterdir())]


if __name__ == "__main__":
    main()
