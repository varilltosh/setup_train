"""YAML experiment configs -> mjlab env/agent cfg. Strict: unknown keys raise."""
from __future__ import annotations

import copy, glob, math, re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "base.yaml"
PRESETS = ROOT / "configs" / "presets"


# ---------------------------------------------------------------- load / merge / validate
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def coerce_types(base, over):
    """Overrides typed by hand or sent by the web page lose int/float distinction (1.0 -> 1). Restore the default's type."""
    if isinstance(over, dict) and isinstance(base, dict):
        return {k: coerce_types(base.get(k), v) if k in base else v for k, v in over.items()}
    if isinstance(base, float) and isinstance(over, int) and not isinstance(over, bool):
        return float(over)
    if isinstance(base, list) and isinstance(over, list) and len(base) == len(over):
        return [coerce_types(b, o) for b, o in zip(base, over)]
    return over


def check_keys(base: dict, over: dict, path="") -> None:
    for k, v in over.items():
        if k not in base:
            near = [x for x in base if x.startswith(k[:3])] or list(base)[:8]
            raise KeyError(f"unknown config key '{path}{k}'. Valid keys here: {sorted(base)} (did you mean one of {near}?)")
        if isinstance(v, dict) and isinstance(base[k], dict) and base[k]:
            check_keys(base[k], v, f"{path}{k}.")
        elif isinstance(v, dict) and not isinstance(base[k], dict) and base[k] is not None:
            raise TypeError(f"config key '{path}{k}' must not be a mapping")


def load_config(exp_path: str | Path | None, overrides: dict | None = None) -> dict:
    base = yaml.safe_load(open(BASE))
    exp = yaml.safe_load(open(exp_path)) if exp_path else {}
    exp = coerce_types(base, deep_merge(exp or {}, overrides or {}))
    check_keys(base, exp)
    stage = exp.get("stage", base["stage"])
    pre_path = PRESETS / f"{stage}.yaml"
    if not pre_path.exists():
        raise FileNotFoundError(f"stage preset not found: {pre_path}")
    pre = yaml.safe_load(open(pre_path)) or {}
    check_keys(base, pre)
    cfg = deep_merge(deep_merge(base, pre), exp)
    if exp_path and "name" not in exp:
        cfg["name"] = Path(exp_path).stem
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    if cfg["stage"] not in ("stage1", "stage2"):
        raise ValueError("stage must be stage1 or stage2")
    if len(cfg["motions"]["files"]) > 1:
        raise NotImplementedError("motions.files: only ONE motion per run is supported in v1 (specialist). Generalist not implemented.")
    if cfg["observations"]["future_frames"] != 1:
        raise NotImplementedError("observations.future_frames != 1 is not supported by mjlab's MotionCommand (current frame only)")
    if cfg["training"]["init_checkpoint"] and cfg["training"]["resume_run"]:
        raise ValueError("set only one of training.init_checkpoint / training.resume_run")
    for k, v in cfg["domain_randomization"].items():
        if isinstance(v, dict) and "range" in v and not (len(v["range"]) == 2 and v["range"][0] <= v["range"][1]):
            raise ValueError(f"domain_randomization.{k}.range must be [lo, hi] with lo<=hi")
    if not (len(cfg["action"]["delay_ms"]) == 2 and 0 <= cfg["action"]["delay_ms"][0] <= cfg["action"]["delay_ms"][1]):
        raise ValueError("action.delay_ms must be [min,max] with 0<=min<=max")
    for k in ("delay_steps",):
        for sec in ("observations", "action"):
            d = cfg[sec][k]
            if not (len(d) == 2 and 0 <= d[0] <= d[1]):
                raise ValueError(f"{sec}.{k} must be [min,max] with 0<=min<=max")
    if not (0.0 < cfg["action"]["ema_alpha"] <= 1.0):
        raise ValueError("action.ema_alpha must be in (0,1]")


# ---------------------------------------------------------------- apply to mjlab cfg
def apply_to_mjlab(cfg: dict, env, agent):
    """Mutates env (ManagerBasedRlEnvCfg) and agent (RslRlOnPolicyRunnerCfg) in place."""
    import mjlab.envs.mdp as mdp_core
    from mjlab.envs.mdp import dr
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import ObservationTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from mjlab.tasks.tracking.mdp import MotionCommandCfg
    from mjlab.utils.noise import UniformNoiseCfg as Unoise

    from tools import exp_mdp

    t, ti, ob, rw = cfg["training"], cfg["timing"], cfg["observations"], cfg["rewards"]
    dr_cfg = cfg["domain_randomization"]
    A = agent.algorithm

    # --- training
    env.scene.num_envs = t["num_envs"]
    agent.max_iterations = t["max_iterations"]; agent.seed = t["seed"]; env.seed = t["seed"]
    agent.num_steps_per_env = t["num_steps_per_env"]; agent.save_interval = t["save_interval"]
    agent.run_name = ""
    A.learning_rate = t["learning_rate"]; A.schedule = t["lr_schedule"]; A.desired_kl = t["desired_kl"]
    A.entropy_coef = t["entropy_coef"]; A.num_learning_epochs = t["num_learning_epochs"]
    A.num_mini_batches = t["num_mini_batches"]; A.gamma = t["gamma"]; A.lam = t["lam"]
    A.clip_param = t["clip_param"]; A.max_grad_norm = t["max_grad_norm"]; A.value_loss_coef = t["value_loss_coef"]
    agent.actor.hidden_dims = tuple(t["actor_hidden"]); agent.critic.hidden_dims = tuple(t["critic_hidden"])
    agent.actor.activation = t["activation"]; agent.critic.activation = t["activation"]
    agent.actor.distribution_cfg["init_std"] = t["init_noise_std"]

    # --- timing
    env.sim.mujoco.timestep = ti["physics_dt"]; env.decimation = ti["decimation"]; env.episode_length_s = ti["episode_length_s"]
    ctrl_dt = ti["physics_dt"] * ti["decimation"]
    ramp_steps = int(dr_cfg["ramp_iterations"] * t["num_steps_per_env"])

    # --- committee interface: official start ticks (command subclass) + foot force sensor for contact/slip terms
    C = cfg["committee"]
    if C["enabled"]:
        import dataclasses
        from mjlab.sensor import ContactMatch, ContactSensorCfg
        if not C["ref_file"]: raise ValueError("committee.enabled needs committee.ref_file (tools/make_ref_motion.py writes NAME.ref.npz)")
        rf = Path(C["ref_file"]).expanduser(); rf = rf if rf.is_absolute() else ROOT / rf
        if not rf.is_file(): raise FileNotFoundError(f"committee.ref_file not found: {rf}")
        exp_mdp.COMMITTEE.update(ref_file=str(rf), period=int(C["period_ticks"]), start_ticks=tuple(C["start_ticks"]))
        old = env.commands["motion"]
        kw = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.init}
        env.commands["motion"] = exp_mdp.CommitteeMotionCommandCfg(start_ticks=tuple(C["start_ticks"]), start_prob=C["start_prob"], **kw)
        env.scene.sensors = tuple(env.scene.sensors or ()) + (ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(mode="subtree", pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1),)

    # --- command / sampling
    mc = env.commands["motion"]; s = cfg["sampling"]
    mc.sampling_mode = s["mode"]; mc.adaptive_kernel_size = s["kernel_size"]; mc.adaptive_lambda = s["lambda"]
    mc.adaptive_uniform_ratio = s["uniform_ratio"]; mc.adaptive_alpha = s["alpha"]
    mc.pose_range = {k: (-v, v) for k, v in s["pose_range"].items()}
    mc.joint_position_range = (-s["joint_position_range"], s["joint_position_range"])

    # --- terminations
    tm = cfg["terminations"]
    if C["enabled"]:   # the evaluator stops a run on root z < 0.42 or torso alignment < 0.45, and at the end of the clip; nothing else
        from mjlab.managers.termination_manager import TerminationTermCfg
        for k in ("anchor_pos", "anchor_ori", "ee_body_pos"): env.terminations.pop(k, None)
        env.terminations["root_low"] = TerminationTermCfg(func=exp_mdp.root_low, params={"min_height": C["root_min_height"]})
        env.terminations["torso_tilt_fall"] = TerminationTermCfg(func=exp_mdp.torso_tilt_fall, params={"min_up": C["torso_min_up"]})
        if C["joint_err_max"] > 0:
            env.terminations["joint_err_max"] = TerminationTermCfg(func=exp_mdp.joint_err_max, params={"threshold": C["joint_err_max"]})
        env.terminations["motion_end"] = TerminationTermCfg(func=exp_mdp.motion_end, time_out=True)
    else:
        env.terminations["anchor_pos"].params["threshold"] = tm["anchor_pos_z"]
        env.terminations["anchor_ori"].params["threshold"] = tm["anchor_ori"]
        env.terminations["ee_body_pos"].params["threshold"] = tm["ee_body_pos_z"]

    # --- rewards (existing: set weight/std; weight 0 removes; extras: added when weight != 0)
    for name, spec in rw.items():
        spec = dict(spec)
        w = spec.pop("weight")
        if name in env.rewards:
            if w == 0:
                del env.rewards[name]; continue
            env.rewards[name].weight = w
            if "std" in spec: env.rewards[name].params["std"] = spec.pop("std")
            if spec: raise KeyError(f"rewards.{name}: unsupported keys {list(spec)}")
        elif w != 0:
            robot = SceneEntityCfg("robot", joint_names=(".*",))
            if name == "joint_acc_l2": rt = RewardTermCfg(func=mdp_core.joint_acc_l2, weight=w, params={"asset_cfg": robot})
            elif name == "joint_torques_l2": rt = RewardTermCfg(func=mdp_core.joint_torques_l2, weight=w, params={"asset_cfg": robot})
            elif name == "action_acc_l2": rt = RewardTermCfg(func=mdp_core.action_acc_l2, weight=w)
            elif name == "foot_slip": rt = RewardTermCfg(func=exp_mdp.foot_slip, weight=w, params={"height_thresh": spec["height_thresh"]})
            elif name in ("joint_pos_exp", "tilt_exp", "contact_match", "stance_slip"):
                if not C["enabled"]: raise ValueError(f"rewards.{name} needs committee.enabled: true")
                rt = RewardTermCfg(func=getattr(exp_mdp, name), weight=w, params=dict(spec))
            else: raise KeyError(f"rewards.{name}: no such reward term")
            env.rewards[name] = rt

    # --- observations
    if C["enabled"]:   # actor = EXACTLY the committee's 80 inputs, in order: gyro 3, gravity 3, command 3, clock 2, q-default 23, dq 23, last action 23
        from mjlab.managers.observation_manager import ObservationGroupCfg
        env.observations["actor"] = ObservationGroupCfg(terms={
            "base_ang_vel": ObservationTermCfg(func=mdp_core.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}),
            "projected_gravity": ObservationTermCfg(func=mdp_core.projected_gravity),
            "zero_command": ObservationTermCfg(func=exp_mdp.zero_command),
            "phase": ObservationTermCfg(func=exp_mdp.phase, params={"period": int(C["period_ticks"])}),
            "joint_pos": ObservationTermCfg(func=mdp_core.joint_pos_rel, params={"biased": True}),
            "joint_vel": ObservationTermCfg(func=mdp_core.joint_vel_rel),
            "actions": ObservationTermCfg(func=mdp_core.last_action),
        }, concatenate_terms=True, enable_corruption=True)
    actor = env.observations["actor"]; critic = env.observations["critic"]
    noise_map = {"motion_anchor_ori_b": "anchor_ori", "motion_anchor_pos_b": "anchor_pos", "base_lin_vel": "base_lin_vel",
                 "base_ang_vel": "base_ang_vel", "joint_pos": "joint_pos", "joint_vel": "joint_vel", "projected_gravity": "anchor_ori"}
    actor.enable_corruption = bool(ob["noise"]["enabled"])
    for term, key in noise_map.items():
        if term in actor.terms:
            v = ob["noise"][key]
            actor.terms[term].noise = Unoise(n_min=-v, n_max=v) if v > 0 else None
    ib = cfg["domain_randomization"]["imu_bias"]
    if ib["enabled"]:                                  # constant per-episode IMU offset on top of the white noise
        from mjlab.utils.noise.noise_cfg import NoiseModelWithAdditiveBiasCfg
        for term, key, b in (("base_ang_vel", "base_ang_vel", ib["gyro"]), ("projected_gravity", "anchor_ori", ib["gravity"])):
            if term in actor.terms:
                v = ob["noise"][key]
                actor.terms[term].noise = NoiseModelWithAdditiveBiasCfg(noise_cfg=Unoise(n_min=-v, n_max=v), bias_noise_cfg=Unoise(n_min=-b, n_max=b))
    for name, term in actor.terms.items():           # sensor delay: only measured channels (not the clock / last action)
        if name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            term.delay_min_lag, term.delay_max_lag = ob["delay_steps"]
    if ob["history_length"] > 0:
        actor.history_length = ob["history_length"]
    if ob["critic_dr_params"]:
        critic.terms["dr_params"] = ObservationTermCfg(func=exp_mdp.dr_params)

    # --- action
    ja = env.actions["joint_pos"]
    base_scale = ja.scale
    ja.scale = {k: v * cfg["action"]["scale_multiplier"] for k, v in base_scale.items()} if isinstance(base_scale, dict) else base_scale * cfg["action"]["scale_multiplier"]
    if cfg["action"]["ema_filter"]:
        d = {f: getattr(ja, f) for f in ("entity_name", "actuator_names", "scale", "offset", "preserve_order", "use_default_offset", "clip")}
        env.actions["joint_pos"] = exp_mdp.EmaJointPositionActionCfg(ema_alpha=cfg["action"]["ema_alpha"], **d)
    lo, hi = cfg["action"]["delay_steps"]
    lo, hi = lo * ti["decimation"], hi * ti["decimation"]
    if cfg["action"]["delay_ms"][1] > 0:                 # milliseconds -> physics steps
        dt_ms = ti["physics_dt"] * 1000.0
        lo, hi = int(round(cfg["action"]["delay_ms"][0] / dt_ms)), int(round(cfg["action"]["delay_ms"][1] / dt_ms))
    if hi > 0:
        for act in env.scene.entities["robot"].articulation.actuators:
            act.delay_min_lag, act.delay_max_lag = lo, hi

    # --- domain randomization (events)
    ev = env.events
    robot = lambda **k: SceneEntityCfg("robot", **k)
    def add(name, fn, mode, nominal, params, ramp=True):
        func = exp_mdp.make_ramped(fn, nominal, ramp_steps) if ramp and nominal else fn
        ev[name] = EventTermCfg(func=func, mode=mode, params=params)
    D = dr_cfg
    # stage-1 events that exist in the task: honor enable flags and ranges
    if not D["torso_com_m"]["enabled"]: ev.pop("base_com", None)
    else:
        lo_, hi_ = D["torso_com_m"]["range"]; ev["base_com"].params["ranges"] = {0: (lo_, hi_), 1: (lo_, hi_), 2: (lo_, hi_)}
    if not D["encoder_bias_rad"]["enabled"]: ev.pop("encoder_bias", None)
    else: ev["encoder_bias"].params["bias_range"] = tuple(D["encoder_bias_rad"]["range"])
    if not D["friction"]["enabled"]: ev.pop("foot_friction", None)
    else:
        ev["foot_friction"].params["ranges"] = tuple(D["friction"]["range"]); ev["foot_friction"].mode = "reset"
        ev["foot_friction"].func = exp_mdp.make_ramped(dr.geom_friction, {"ranges": (0.6, 0.6)}, ramp_steps)
    if D["push"]["enabled"]:
        p = D["push"]; lv, av = p["lin_vel"], p["ang_vel"]
        vr = {"x": (-lv, lv), "y": (-lv, lv)}
        if av > 0: vr.update({"roll": (-av, av), "pitch": (-av, av), "yaw": (-av, av)})
        ev["push_robot"].interval_range_s = tuple(p["interval_s"]); ev["push_robot"].params["velocity_range"] = vr
    else:
        ev.pop("push_robot", None)

    if D["link_mass_scale"]["enabled"]:
        a, b = D["link_mass_scale"]["range"]
        add("link_mass", dr.pseudo_inertia, "reset", {"alpha_range": (0.0, 0.0)},
            {"alpha_range": (0.5 * math.log(a), 0.5 * math.log(b)), "asset_cfg": robot()})
    if D["torso_payload_kg"]["enabled"]:
        add("torso_payload", dr.body_mass, "reset", {"ranges": (0.0, 0.0)},
            {"ranges": tuple(D["torso_payload_kg"]["range"]), "operation": "add", "asset_cfg": robot(body_names=("torso_link",))})
    if D["wrist_mass_kg"]["enabled"]:
        for side in ("left", "right"):
            add(f"wrist_mass_{side}", dr.body_mass, "reset", {"ranges": (0.0, 0.0)},
                {"ranges": tuple(D["wrist_mass_kg"]["range"]), "operation": "add",
                 "asset_cfg": robot(body_names=(f"{side}_wrist_roll_rubber_hand",))})
    if D["kp_scale"]["enabled"] or D["kd_scale"]["enabled"]:
        kp = D["kp_scale"]["range"] if D["kp_scale"]["enabled"] else [1.0, 1.0]
        kd = D["kd_scale"]["range"] if D["kd_scale"]["enabled"] else [1.0, 1.0]
        add("pd_gains", dr.pd_gains, "reset", {"kp_range": (1.0, 1.0), "kd_range": (1.0, 1.0)},
            {"kp_range": tuple(kp), "kd_range": tuple(kd), "asset_cfg": robot()})
    if D["effort_scale"]["enabled"]:
        add("effort", dr.effort_limits, "reset", {"effort_limit_range": (1.0, 1.0)},
            {"effort_limit_range": tuple(D["effort_scale"]["range"]), "asset_cfg": robot()})
    if D["joint_frictionloss"]["enabled"]:
        add("jfric", dr.joint_friction, "reset", {"ranges": (0.0, 0.0)}, {"ranges": tuple(D["joint_frictionloss"]["range"]), "asset_cfg": robot()})
    if D["joint_damping"]["enabled"]:
        add("jdamp", dr.joint_damping, "reset", {"ranges": (0.0, 0.0)}, {"ranges": tuple(D["joint_damping"]["range"]), "asset_cfg": robot()})
    if D["floor_bumps_m"]["enabled"]:
        from tools import exp_terrain
        fb = D["floor_bumps_m"]
        env.scene.terrain = exp_terrain.terrain_cfg(float(fb["spawn_height"]), 2 if D["floor_patch_friction"]["enabled"] else 0)
        hh = exp_terrain.HALF_HEIGHT; lo_, hi_ = fb["range"]
        add("floor_bumps", dr.geom_pos, "reset", {"ranges": (-hh, -hh)},
            {"ranges": (-hh + lo_, -hh + hi_), "axes": [2], "operation": "abs",
             "asset_cfg": SceneEntityCfg("terrain", geom_names=(r"bump_.*",))})
    if D["floor_patch_friction"]["enabled"]:
        if not D["floor_bumps_m"]["enabled"]: raise ValueError("floor_patch_friction needs floor_bumps_m.enabled")
        add("patch_friction", dr.geom_friction, "reset", {"ranges": (1.0, 1.0)},
            {"ranges": tuple(D["floor_patch_friction"]["range"]), "operation": "abs",
             "asset_cfg": SceneEntityCfg("terrain", geom_names=(r"bump_.*",))})
    if D["floor_slope_deg"]["enabled"]:
        if not D["floor_bumps_m"]["enabled"]: raise ValueError("floor_slope_deg needs floor_bumps_m.enabled (named floor)")
        a, b = (math.radians(x) for x in D["floor_slope_deg"]["range"])
        add("floor_slope", dr.geom_quat, "reset", {"roll_range": (0.0, 0.0), "pitch_range": (0.0, 0.0)},
            {"roll_range": (a, b), "pitch_range": (a, b), "asset_cfg": SceneEntityCfg("terrain", geom_names=("floor_plane",))})
    if D["steady_force_n"]["enabled"]:
        from mjlab.envs.mdp.events import apply_body_impulse
        f = float(D["steady_force_n"]["force"])
        ev["steady_force"] = EventTermCfg(func=apply_body_impulse, mode="step", params={
            "force_range": (-f, f), "torque_range": (0.0, 0.0), "duration_s": tuple(D["steady_force_n"]["duration_s"]),
            "cooldown_s": tuple(D["steady_force_n"]["cooldown_s"]), "asset_cfg": robot(body_names=("torso_link",))})
    if D["weak_motor"]["enabled"]:                   # must come after pd_gains (multiplies the gains pd_gains just set)
        w = D["weak_motor"]
        add("weak_motor", exp_mdp.weak_motors, "reset", {"scale_range": (1.0, 1.0)},
            {"prob": float(w["prob"]), "max_joints": int(w["max_joints"]), "scale_range": tuple(w["scale"])})
    if D["sudden_push"]["enabled"]:
        sp_ = D["sudden_push"]
        ev["sudden_push"] = EventTermCfg(func=exp_mdp.make_ramped(exp_mdp.banded_push, {"mag_range": (0.0, 0.0)}, ramp_steps),
            mode="interval", interval_range_s=tuple(sp_["interval_s"]),
            params={"mag_range": tuple(sp_["mag"]), "up": float(sp_["up"]), "yaw": float(sp_["yaw"])})
    if D["committee_push"]["enabled"]:
        add("committee_push", exp_mdp.committee_push, "step", {"mag_range": (0.0, 0.0)}, {"mag_range": tuple(D["committee_push"]["mag"])})
    if D["friction_change"]["enabled"] and "foot_friction" in ev:
        ff = ev["foot_friction"]
        ev["friction_change"] = EventTermCfg(func=ff.func, mode="interval", interval_range_s=tuple(D["friction_change"]["interval_s"]),
                                             params=dict(ff.params))
    if D["payload_change"]["enabled"]:
        pc = D["payload_change"]
        ev["payload_change"] = EventTermCfg(func=exp_mdp.make_ramped(dr.body_mass, {"ranges": (0.0, 0.0)}, ramp_steps), mode="interval",
            interval_range_s=tuple(pc["interval_s"]),
            params={"ranges": tuple(pc["range"]), "operation": "add", "asset_cfg": robot(body_names=("torso_link",))})
    if D["joint_armature_scale"]["enabled"]:
        add("jarm", dr.joint_armature, "reset", {"ranges": (1.0, 1.0)},
            {"ranges": tuple(D["joint_armature_scale"]["range"]), "operation": "scale", "asset_cfg": robot()})
    return env, agent


def resolve_resume(cfg: dict) -> Path | None:
    t = cfg["training"]
    if t["init_checkpoint"]:
        p = Path(t["init_checkpoint"]).expanduser()
        if not p.is_file(): raise FileNotFoundError(f"training.init_checkpoint not found: {p}")
        return p.resolve()
    if t["resume_run"]:
        rd = Path(t["resume_run"]).expanduser()
        cks = sorted(glob.glob(str(rd / "model_*.pt")), key=lambda s: int(re.findall(r"model_(\d+)\.pt", s)[0]))
        if not cks: raise FileNotFoundError(f"no model_*.pt in {rd}")
        return Path(cks[-1]).resolve()
    return None
