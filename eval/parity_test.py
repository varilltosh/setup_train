#!/usr/bin/env python3
"""Observation parity: training env (mjlab, GPU) vs deploy/mujoco_runner.py (CPU MuJoCo, NumPy obs).
Puts the SAME random-perturbed state into both and compares the actor observation vector term by term.
  python eval/parity_test.py RUN_DIR [--mjcf scene.xml] [--frames 0 80 400]
Needs the training stack (torch/mjlab), so run it inside the project venv."""
import argparse, json, os, sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "deploy"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--mjcf", default=str(ROOT / "third_party/unitree_mujoco/unitree_robots/g1/scene_23dof.xml"))
    ap.add_argument("--frames", type=int, nargs="*", default=[0, 80, 400]); ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()
    import torch
    from tools import expcfg
    import mjlab.tasks, src.tasks  # noqa
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    run = Path(a.run_dir)
    cfg = yaml.safe_load(open(run / "resolved_config.yaml"))
    for k in ("com", "bias", "push"): pass
    D = cfg["domain_randomization"]
    D["torso_com_m"]["enabled"] = False; D["encoder_bias_rad"]["enabled"] = False; D["push"]["enabled"] = False
    D["friction"]["enabled"] = False
    cfg["observations"]["noise"]["enabled"] = False; cfg["observations"]["delay_steps"] = [0, 0]; cfg["action"]["delay_steps"] = [0, 0]
    cfg["training"]["num_envs"] = 1
    env_cfg = load_env_cfg(cfg["task"]); rl = load_rl_cfg(cfg["task"])
    expcfg.apply_to_mjlab(cfg, env_cfg, rl)
    motion = ROOT / cfg["motions"]["files"][0] if not Path(cfg["motions"]["files"][0]).is_absolute() else Path(cfg["motions"]["files"][0])
    if not motion.exists(): motion = next(run.glob("*.npz"))
    env_cfg.commands["motion"].motion_file = str(motion)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    env.reset()
    robot = env.scene["robot"]; term = env.command_manager.get_term("motion")

    meta = json.load(open(run / "policy_meta.json")) if (run / "policy_meta.json").exists() else json.load(open(run / "policy_meta.json"))
    from mujoco_runner import PolicySim, qmat
    sim = PolicySim(a.mjcf, run / "policy.onnx", meta, motion, dt=cfg["timing"]["physics_dt"])
    rng = np.random.default_rng(0)
    mo = np.load(motion)
    worst = 0.0
    names = [t["name"] for t in sim.layout]
    for k in a.frames:
        k = min(k, len(mo["joint_pos"]) - 1)
        # --- write perturbed motion frame k into the training env
        root = robot.data.default_root_state.clone()
        pos = mo["body_pos_w"][k, 0].copy(); quat = mo["body_quat_w"][k, 0].copy()
        pos += rng.normal(0, 0.02, 3)
        dq = np.array([1.0, *rng.normal(0, 0.05, 3)]); dq /= np.linalg.norm(dq)
        from deploy_helpers import qmul_np as qm
        quat = qm(quat, dq)
        lin = mo["body_lin_vel_w"][k, 0] + rng.normal(0, 0.1, 3); ang = mo["body_ang_vel_w"][k, 0] + rng.normal(0, 0.1, 3)
        jp = mo["joint_pos"][k] + rng.normal(0, 0.03, 23); jv = mo["joint_vel"][k] + rng.normal(0, 0.3, 23)
        root[:, 0:3] = torch.tensor(pos, device=root.device, dtype=root.dtype); root[:, 3:7] = torch.tensor(quat, device=root.device, dtype=root.dtype)
        root[:, 7:10] = torch.tensor(lin, device=root.device, dtype=root.dtype); root[:, 10:13] = torch.tensor(ang, device=root.device, dtype=root.dtype)
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(torch.tensor(jp[None], device=root.device, dtype=root.dtype), torch.tensor(jv[None], device=root.device, dtype=root.dtype))
        term.time_steps[:] = k
        env.sim.forward(); env.scene.update(env.physics_dt)
        last = torch.tensor(rng.normal(0, 0.5, (1, 23)), device=root.device, dtype=root.dtype)
        env.action_manager._action[:] = last if hasattr(env.action_manager, "_action") else 0
        obs_env = env.observation_manager.compute(update_history=True)["actor"][0].cpu().numpy()
        # --- same state into the CPU runner
        d = sim.data
        d.qpos[:3] = pos; d.qpos[3:7] = quat; d.qpos[sim.qadr] = jp
        d.qvel[:3] = lin; d.qvel[3:6] = qmat(quat).T @ ang; d.qvel[sim.dadr] = jv
        import mujoco; mujoco.mj_forward(sim.model, d)
        sim.t = k; sim.last_action = last[0].cpu().numpy().astype(float)
        sim.obs_hist = {t["name"]: __import__("collections").deque(maxlen=max(1, t["history"])) for t in sim.layout}
        obs_run = sim.observe()
        diff = np.abs(obs_env - obs_run)
        # per-term breakdown
        i = 0; parts = []
        for t in sim.layout:
            n = t["dim"] * max(1, t["history"]); parts.append((t["name"], float(diff[i:i + n].max()))); i += n
        worst = max(worst, diff.max())
        print(f"frame {k:4d}: max|diff|={diff.max():.2e}  " + "  ".join(f"{n}={v:.1e}" for n, v in parts))
    ok = worst < a.tol
    print(f"PARITY {'PASS' if ok else 'FAIL'}: worst max-abs diff {worst:.3e} (tol {a.tol:g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
