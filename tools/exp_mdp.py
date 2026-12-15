"""Custom mjlab MDP pieces used by the config system (kept out of third_party)."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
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


# ====================================================================================================
# Committee interface (80-input actor, evaluator-matched rewards/terminations/starts)
# ====================================================================================================
import math
from dataclasses import field

from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg

COMMITTEE = {"ref_file": None, "period": 896, "start_ticks": (0, 256, 448, 640)}   # set by expcfg.apply_to_mjlab
_REF: dict = {}


def _ref(env):
    """Reference arrays at the evaluator's own ticks: joints (T,23), base_up (T,3), stance (T,2) on env.device."""
    key = str(env.device)
    if key not in _REF:
        d = np.load(COMMITTEE["ref_file"])
        _REF[key] = {k: torch.as_tensor(d[k], device=env.device).float() for k in ("joints", "base_up")}
        _REF[key]["stance"] = torch.as_tensor(d["stance"], device=env.device)
    return _REF[key]


def _cmd(env):
    return env.command_manager.get_term("motion")


# ------------------------------------------------------------------ observations (committee order: gyro, gravity, command, phase, ...)
def zero_command(env):
    """Committee 'command' block (indices 6-8): stationary twist, always zero."""
    return torch.zeros(env.num_envs, 3, device=env.device)


def phase(env, period: int = 896):
    """Committee 'phase' block (indices 9-10): sin, cos of 2*pi*tick/period; tick = absolute motion tick (pose starts keep theirs)."""
    a = 2.0 * math.pi * (_cmd(env).time_steps.float() % period) / period
    return torch.stack([torch.sin(a), torch.cos(a)], dim=1)


# ------------------------------------------------------------------ rewards matched to the committee's five criteria
def joint_pos_exp(env, std: float = 0.15):
    """Joint-angle accuracy (45 pts): exp(-mean|q - q_ref| / std), mean over the 23 joints, rad."""
    c = _cmd(env)
    err = (c.robot_joint_pos - c.joint_pos).abs().mean(dim=-1)
    return torch.exp(-err / std)


def tilt_exp(env, std: float = 0.3):
    """Torso tilt (15 pts): angle between the pelvis up-direction and the reference base_up (rad)."""
    c = _cmd(env)
    q = c.robot_body_quat_w[:, 0]                                   # body 0 = pelvis (the evaluator's 'base')
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    up = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=1)
    ref_up = _ref(env)["base_up"][c.time_steps.clamp(max=_ref(env)["base_up"].shape[0] - 1)]
    ang = torch.acos((up * ref_up).sum(-1).clamp(-1.0, 1.0))
    return torch.exp(-(ang / std) ** 2)


def _foot_force_z(env, sensor_name):
    return env.scene[sensor_name].data.force[..., 2]                # (N, 2 feet [left,right]) net normal force, N


def contact_match(env, sensor_name: str = "feet_ground_contact", thresh: float = 5.0):
    """Foot-contact timing (10 pts): fraction of the two feet whose (force > 5 N) state equals the reference stance."""
    c = _cmd(env)
    st = _ref(env)["stance"][c.time_steps.clamp(max=_ref(env)["stance"].shape[0] - 1)]
    return ((_foot_force_z(env, sensor_name) > thresh) == st).float().mean(dim=-1)


def stance_slip(env, sensor_name: str = "feet_ground_contact", thresh: float = 5.0, v_full: float = 0.03, v_zero: float = 0.15,
                body_names=("left_ankle_roll_link", "right_ankle_roll_link")):
    """Foot slip (10 pts): horizontal speed of a foot that is loaded AND expected in stance. 0 below 3 cm/s, 1 at 15 cm/s."""
    c = _cmd(env)
    asset = env.scene["robot"]
    ids = getattr(stance_slip, "_ids", None)
    if ids is None:
        ids = asset.find_bodies(body_names, preserve_order=True)[0]
        stance_slip._ids = ids
    st = _ref(env)["stance"][c.time_steps.clamp(max=_ref(env)["stance"].shape[0] - 1)]
    gate = ((_foot_force_z(env, sensor_name) > thresh) & st).float()
    v = asset.data.body_link_lin_vel_w[:, ids, :2].norm(dim=-1)
    return (gate * ((v - v_full) / (v_zero - v_full)).clamp(0.0, 1.0)).sum(dim=1)


# ------------------------------------------------------------------ terminations (evaluator stop rules + end of the clip)
def root_low(env, min_height: float = 0.42):
    return env.scene["robot"].data.root_link_pos_w[:, 2] < min_height


def torso_tilt_fall(env, min_up: float = 0.45, body_name: str = "torso_link"):
    asset = env.scene["robot"]
    i = getattr(torso_tilt_fall, "_i", None)
    if i is None:
        i = asset.find_bodies(body_name)[0][0]
        torso_tilt_fall._i = i
    q = asset.data.body_link_quat_w[:, i]
    x, y = q[:, 1], q[:, 2]
    return (1 - 2 * (x * x + y * y)) < min_up                       # world-z component of the torso z axis (evaluator xmat[8])


def joint_err_max(env, threshold: float = 0.9):
    c = _cmd(env)
    return (c.robot_joint_pos - c.joint_pos).abs().mean(dim=-1) > threshold


def motion_end(env):
    """The evaluator runs the remaining frames and stops: end the episode (time-out, not a failure) at the last tick."""
    c = _cmd(env)
    return c.time_steps >= c.motion.time_step_total - 1


# ------------------------------------------------------------------ start states: the 4 official starts (standing + 3 pose starts)
class CommitteeMotionCommand(MotionCommand):
    def _inject_starts(self, env_ids):
        cfg = self.cfg
        if cfg.start_prob <= 0 or len(env_ids) == 0:
            return
        pick = torch.rand(len(env_ids), device=self.device) < cfg.start_prob
        ids = env_ids[pick]
        if len(ids):
            ticks = torch.as_tensor(cfg.start_ticks, device=self.device, dtype=torch.long)
            self.time_steps[ids] = ticks[torch.randint(0, len(ticks), (len(ids),), device=self.device)]

    def _adaptive_sampling(self, env_ids):
        super()._adaptive_sampling(env_ids)
        self._inject_starts(env_ids)

    def _uniform_sampling(self, env_ids):
        super()._uniform_sampling(env_ids)
        self._inject_starts(env_ids)


@dataclass(kw_only=True)
class CommitteeMotionCommandCfg(MotionCommandCfg):
    start_ticks: tuple = (0, 256, 448, 640)
    start_prob: float = 0.4          # fraction of resets that begin exactly at an official start

    def build(self, env):
        return CommitteeMotionCommand(self, env)


# ------------------------------------------------------------------ failure / disturbance events (harsh stage 2)
def _kick(env, env_ids, mag_lo, mag_hi, up, yaw):
    """Add a velocity kick of magnitude U[mag_lo, mag_hi] in a random horizontal direction (+ vertical / yaw)."""
    if env_ids is None: env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0 or mag_hi <= 0: return
    asset = env.scene["robot"]; dev = env.device
    vel = asset.data.root_link_vel_w[env_ids].clone()
    mag = mag_lo + (mag_hi - mag_lo) * torch.rand(n, device=dev)
    ang = 2 * torch.pi * torch.rand(n, device=dev)
    vel[:, 0] += mag * torch.cos(ang); vel[:, 1] += mag * torch.sin(ang)
    if up > 0: vel[:, 2] += up * (2 * torch.rand(n, device=dev) - 1)
    if yaw > 0: vel[:, 5] += yaw * (2 * torch.rand(n, device=dev) - 1)
    asset.write_root_link_velocity_to_sim(vel, env_ids=env_ids)


def banded_push(env, env_ids, mag_range=(0.3, 1.2), up: float = 0.0, yaw: float = 0.0):
    """Interval event: sudden shove whose SIZE is drawn from a medium-to-high band (never a tiny nudge)."""
    _kick(env, env_ids, mag_range[0], mag_range[1], up, yaw)


def committee_push(env, env_ids, mag_range=(0.2, 1.0), period: int = 100, offset: int = 10):
    """Step event: shove at the evaluator's schedule (control step k % 100 == 10: 0.25 s after start, then every 2.5 s),
    random horizontal direction, size U[mag_range]."""
    hit = (env.episode_length_buf % period) == offset
    ids = hit.nonzero(as_tuple=False).squeeze(-1)
    if len(ids): _kick(env, ids, mag_range[0], mag_range[1], 0.0, 0.0)


def weak_motors(env, env_ids, prob: float = 0.3, max_joints: int = 3, scale_range=(0.2, 0.6)):
    """Reset event (after pd_gains): with probability `prob`, 1..max_joints random joints get a failing motor:
    kp and kd multiplied by U[scale_range] (worn gearbox / overheated / damaged motor)."""
    if env_ids is None: env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0: return
    dev = env.device; asset = env.scene["robot"]
    ctrl = torch.cat([torch.as_tensor(a.global_ctrl_ids, device=dev) for a in asset.actuators])
    J = len(ctrl)
    bad = torch.rand(n, device=dev) < prob
    k = torch.randint(1, max_joints + 1, (n,), device=dev)
    order = torch.rand(n, J, device=dev).argsort(dim=1)
    rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(J, device=dev).expand(n, J))
    sel = (rank < k[:, None]) & bad[:, None]
    s = scale_range[0] + (scale_range[1] - scale_range[0]) * torch.rand(n, J, device=dev)
    f = torch.where(sel, s, torch.ones_like(s))
    e = env_ids.to(dev)[:, None]
    m = env.sim.model
    m.actuator_gainprm[e, ctrl, 0] = m.actuator_gainprm[e, ctrl, 0] * f
    m.actuator_biasprm[e, ctrl, 1] = m.actuator_biasprm[e, ctrl, 1] * f
    m.actuator_biasprm[e, ctrl, 2] = m.actuator_biasprm[e, ctrl, 2] * f


try:
    from mjlab.managers.event_manager import requires_model_fields
    weak_motors = requires_model_fields("actuator_gainprm", "actuator_biasprm")(weak_motors)
except Exception:  # older mjlab: pd_gains already allocates these fields
    pass
