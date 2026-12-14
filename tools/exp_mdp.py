"""Custom mjlab MDP pieces used by the config system (kept out of third_party)."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import torch
import warp as wp

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


# ------------------------------------------------------------------ EMA action filter
class EmaJointPositionAction(JointPositionAction):
    """target = default + scale * a_f,  a_f = alpha*a_t + (1-alpha)*a_f_prev  (a_f_prev=0 at reset).
    raw_action (what the policy sees as 'last action') stays the UNfiltered policy output."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._filt = torch.zeros_like(self._raw_actions)

    def process_actions(self, actions):
        a = self.cfg.ema_alpha
        self._filt = a * actions + (1.0 - a) * self._filt
        super().process_actions(self._filt)
        self._raw_actions[:] = actions

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self._filt[env_ids] = 0.0


@dataclass(kw_only=True)
class EmaJointPositionActionCfg(JointPositionActionCfg):
    ema_alpha: float = 0.6

    def build(self, env):
        return EmaJointPositionAction(self, env)


# ------------------------------------------------------------------ rewards
def foot_slip(env, height_thresh: float = 0.07, body_names=("left_ankle_roll_link", "right_ankle_roll_link")):
    """Penalize horizontal speed^2 of ankle links while they are near the ground (contact proxy)."""
    asset = env.scene["robot"]
    ids = getattr(foot_slip, "_ids", None)
    if ids is None:
        ids = asset.find_bodies(body_names, preserve_order=True)[0]
        foot_slip._ids = ids
    z = asset.data.body_link_pos_w[:, ids, 2]
    v = asset.data.body_link_lin_vel_w[:, ids, :2].norm(dim=-1)
    return torch.sum(v.square() * (z < height_thresh).float(), dim=1)


# ------------------------------------------------------------------ ramped domain randomization
RAMP_T0 = {"steps": 0}   # set to the restored common_step_counter after a checkpoint load (see train_exp.py)


def make_ramped(fn, nominal: dict, ramp_env_steps: int):
    """Wrap a dr.* event so range kwargs in `nominal` move linearly nominal -> target over `ramp_env_steps`.
    Copies the model_fields/recompute attributes mjlab uses to allocate per-world memory."""

    def wrapped(env, env_ids, **kw):
        s = 1.0 if ramp_env_steps <= 0 else min(1.0, max(0, env.common_step_counter - RAMP_T0["steps"]) / ramp_env_steps)
        for k, nom in nominal.items():
            lo, hi = kw[k]
            kw[k] = (nom[0] + (lo - nom[0]) * s, nom[1] + (hi - nom[1]) * s)
        return fn(env, env_ids, **kw)

    for attr in ("model_fields", "recompute"):
        if hasattr(fn, attr):
            setattr(wrapped, attr, getattr(fn, attr))
    wrapped.__name__ = getattr(fn, "__name__", "ramped")
    return wrapped


# ------------------------------------------------------------------ privileged critic obs
def _t(field, nworld):
    t = field._tensor if hasattr(field, "_tensor") else (field if isinstance(field, torch.Tensor) else wp.to_torch(field))
    return t.expand(nworld, *t.shape[1:]) if t.shape[0] == 1 else t


def dr_params(env):
    """Critic-only: sampled physics parameters relative to nominal (mass delta kg, ratios, foot friction)."""
    m, mj = env.sim.model, env.sim.mj_model
    n = env.num_envs
    dev = env.device
    nom = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)
    mass = _t(m.body_mass, n) - nom(mj.body_mass)[None]
    kp = _t(m.actuator_gainprm, n)[..., 0] / nom(mj.actuator_gainprm[:, 0])[None].clamp(min=1e-6)
    kd = _t(m.actuator_biasprm, n)[..., 2] / nom(mj.actuator_biasprm[:, 2])[None].clamp(max=-1e-6) if (mj.actuator_biasprm[:, 2] != 0).any() else torch.zeros_like(kp)
    ef = _t(m.actuator_forcerange, n)[..., 1] / nom(mj.actuator_forcerange[:, 1])[None].clamp(min=1e-6)
    fl = _t(m.dof_frictionloss, n)
    dm = _t(m.dof_damping, n)
    ar = _t(m.dof_armature, n) / nom(mj.dof_armature)[None].clamp(min=1e-6)
    gf = _t(m.geom_friction, n)[..., 0]
    return torch.cat([mass, kp, kd, ef, fl, dm, ar, gf.mean(1, keepdim=True)], dim=1)
