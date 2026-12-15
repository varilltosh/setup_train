#!/usr/bin/env python3
"""Export a checkpoint of a run to ONNX (obs normalizer INCLUDED) + policy_meta.json.
  python tools/export_policy.py RUN_DIR [CHECKPOINT.pt] [--out-name policy]
Builds the actor MLP directly from the state dict, so any checkpoint can be exported without a simulator."""
import argparse, glob, json, re, sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TERM_DIMS = {"command": 46, "motion_anchor_pos_b": 3, "motion_anchor_ori_b": 6, "base_lin_vel": 3,
             "base_ang_vel": 3, "joint_pos": 23, "joint_vel": 23, "actions": 23,
             "projected_gravity": 3, "zero_command": 3, "phase": 2}
ACT = {"elu": torch.nn.ELU, "relu": torch.nn.ReLU, "tanh": torch.nn.Tanh, "selu": torch.nn.SELU,
       "lrelu": torch.nn.LeakyReLU, "leaky_relu": torch.nn.LeakyReLU, "gelu": torch.nn.GELU}


class Actor(torch.nn.Module):
    def __init__(self, sd, act, eps=1e-2):
        super().__init__()
        self.register_buffer("mean", sd["obs_normalizer._mean"].float())
        self.register_buffer("std", sd["obs_normalizer._std"].float())
        self.eps = eps
        layers, i = [], 0
        while f"mlp.{i}.weight" in sd:
            w, b = sd[f"mlp.{i}.weight"], sd[f"mlp.{i}.bias"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0]); lin.weight.data = w.float(); lin.bias.data = b.float()
            layers.append(lin)
            if f"mlp.{i + 2}.weight" in sd: layers.append(ACT[act]())
            i += 2
        self.mlp = torch.nn.Sequential(*layers)
        self.obs_dim = sd["mlp.0.weight"].shape[1]

    def forward(self, obs):
        return self.mlp((obs - self.mean) / (self.std + self.eps))


COMMITTEE_80 = ["base_ang_vel", "projected_gravity", "zero_command", "phase", "joint_pos", "joint_vel", "actions"]


def actor_layout(cfg):
    """Actor observation layout (order matters) after applying the experiment config."""
    if cfg.get("committee", {}).get("enabled"):
        lay = [dict(name=n, dim=TERM_DIMS[n], history=0) for n in COMMITTEE_80]
        assert sum(t["dim"] for t in lay) == 80
        return lay
    from tools import expcfg
    import mjlab.tasks, src.tasks  # noqa
    from mjlab.tasks.registry import load_env_cfg
    task = cfg["task"]
    if cfg["observations"]["actor_privileged"]:
        task = task.replace("-No-State-Estimation", "")
    env = load_env_cfg(task)
    h = cfg["observations"]["history_length"]
    return [dict(name=n, dim=TERM_DIMS[n], history=h) for n in env.observations["actor"].terms]


def latest_ckpt(run):
    cks = sorted(glob.glob(str(Path(run) / "model_*.pt")), key=lambda s: int(re.findall(r"model_(\d+)\.pt", s)[0]))
    if not cks: raise FileNotFoundError(f"no model_*.pt in {run}")
    return cks[-1]


def export(run_dir, ckpt=None, out_name="policy"):
    import onnx
    run_dir = Path(run_dir)
    cfg = yaml.safe_load(open(run_dir / "resolved_config.yaml"))
    ckpt = Path(ckpt) if ckpt else Path(latest_ckpt(run_dir))
    if not ckpt.is_absolute() and not ckpt.exists(): ckpt = run_dir / ckpt
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor = Actor(sd, cfg["training"]["activation"]).eval()
    layout = actor_layout(cfg)
    exp_dim = sum(t["dim"] * max(1, t["history"]) for t in layout)
    assert exp_dim == actor.obs_dim, f"obs layout dim {exp_dim} != network input {actor.obs_dim}: {layout}"
    onnx_path = run_dir / f"{out_name}.onnx"
    torch.onnx.export(actor, torch.zeros(1, actor.obs_dim), str(onnx_path), export_params=True, opset_version=18,
                      input_names=["obs"], output_names=["actions"], dynamic_axes={}, dynamo=False)

    spec = json.load(open(run_dir / "robot_spec.json"))[0] if (run_dir / "robot_spec.json").exists() else json.load(open(ROOT / "robot_spec.json"))[0]
    J = spec["joints"]
    mult = cfg["action"]["scale_multiplier"]
    from tools.robot_fk import get_fk
    fk = get_fk()
    body_names = [n for n in fk.body_ids if n not in ("world", "terrain")]  # npz body order == entity body order
    meta = dict(
        policy_file=onnx_path.name, checkpoint=ckpt.name, iteration=int(torch.load(ckpt, map_location="cpu", weights_only=False)["iter"]),
        run=run_dir.name, task=cfg["task"], joint_names=[j["name"] for j in J],
        kp=[j["kp"] for j in J], kd=[j["kd"] for j in J], effort_limit=[j["effort_limit"] for j in J],
        joint_range=[j["range"] for j in J], armature=[j["armature"] for j in J], default_joint_pos=[j["default_pos"] for j in J],
        action_scale=[j["action_scale"] * mult for j in J],
        physics_dt=cfg["timing"]["physics_dt"], decimation=cfg["timing"]["decimation"],
        control_dt=cfg["timing"]["physics_dt"] * cfg["timing"]["decimation"],
        ema_filter=cfg["action"]["ema_filter"], ema_alpha=cfg["action"]["ema_alpha"],
        obs_layout=layout, obs_dim=actor.obs_dim, obs_normalizer="(obs-mean)/(std+0.01) baked into ONNX",
        action_semantics="q_target = default_joint_pos + action_scale * action (action EMA-filtered if ema_filter)",
        anchor_body_name=spec.get("anchor_body", "torso_link"), motion_body_names=body_names,
        motion_npz_keys=["fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"],
        base_ang_vel_source="gyro at pelvis imu site (== free-joint local angular velocity qvel[3:6])",
        pd_law="tau = kp*(q_target-q) - kd*qd, clipped to +/-effort_limit (explicit); training used MuJoCo implicit position actuators",
        motion_file=cfg["motions"]["files"][0] if cfg["motions"]["files"] else None,
    )
    m = onnx.load(str(onnx_path))
    for k, v in meta.items():
        p = m.metadata_props.add(); p.key = k; p.value = json.dumps(v) if not isinstance(v, str) else v
    onnx.save(m, str(onnx_path))
    (run_dir / f"{out_name}_meta.json").write_text(json.dumps(meta, indent=1))
    return onnx_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("checkpoint", nargs="?"); ap.add_argument("--out-name", default="policy")
    a = ap.parse_args()
    p = export(a.run_dir, a.checkpoint, a.out_name)
    print("exported", p)
