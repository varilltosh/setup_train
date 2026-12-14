#!/usr/bin/env python3
"""Dump the 23-DoF robot spec used by the mjlab tracking task and any other MJCFs.

  python tools/dump_robot_spec.py [--mjcf path ...] [--out robot_spec.json]

Everything is read from the compiled models (never typed in by hand).
"""
import argparse, json, re, sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTRA = [
    ROOT / "third_party/unitree_mujoco/unitree_robots/g1/scene_23dof.xml",
    ROOT / "third_party/unitree_ros/robots/g1_description/g1_23dof_rev_1_0.xml",
    ROOT / "third_party/unitree_ros/robots/g1_description/g1_23dof.xml",
]


def joint_table(m, kind):
    """Per-hinge-joint table from a compiled MjModel. Actuator gains read if present."""
    rows = []
    act_by_joint = {}
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            act_by_joint[int(m.actuator_trnid[a, 0])] = a
    order = 0
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        dof = m.jnt_dofadr[j]
        r = dict(name=name, order=order, range=[float(x) for x in m.jnt_range[j]],
                 armature=float(m.dof_armature[dof]), damping=float(m.dof_damping[dof]),
                 frictionloss=float(m.dof_frictionloss[dof]),
                 jnt_limited=bool(m.jnt_limited[j]))
        a = act_by_joint.get(j)
        if a is not None:
            gp, bp = m.actuator_gainprm[a], m.actuator_biasprm[a]
            r["actuator_kind"] = "position(kp,kd)" if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE else "motor/general"
            if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE:
                r["kp"], r["kd"] = float(gp[0]), float(-bp[2])
            r["effort_limit"] = float(m.actuator_forcerange[a, 1]) if m.actuator_forcelimited[a] else (
                float(m.actuator_ctrlrange[a, 1]) if m.actuator_ctrllimited[a] and m.actuator_gainprm[a, 0] == 1 else None)
        rows.append(r); order += 1
    return rows


def body_table(m):
    out = []
    for b in range(1, m.nbody):
        out.append(dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b),
                        mass=float(m.body_mass[b]), inertia_diag=[float(x) for x in m.body_inertia[b]]))
    return out


def foot_geoms(m):
    res = []
    for g in range(m.ngeom):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if "ankle_roll" in b and m.geom_contype[g] + m.geom_conaffinity[g] > 0:
            res.append(dict(geom=n or f"#{g}", body=b, type=int(m.geom_type[g]), friction=[float(x) for x in m.geom_friction[g]]))
    return res


def model_summary(m, label, path):
    joints = joint_table(m, label)
    bodies = body_table(m)
    return dict(label=label, path=str(path), timestep=float(m.opt.timestep), n_joints=len(joints),
                joints=joints, bodies=bodies, total_mass=float(sum(b["mass"] for b in bodies)),
                foot_geoms=foot_geoms(m))


def mjlab_model():
    import mjlab.tasks  # noqa
    import src.tasks  # noqa
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg
    from src.assets.robots.unitree_g1.g1_23dof_constants import G1_23DOF_ACTION_SCALE
    task = "Unitree-G1-23DOF-Tracking-No-State-Estimation"
    cfg = load_env_cfg(task)
    scene = Scene(cfg.scene, device="cpu")
    m = scene.compile()
    s = model_summary(m, "mjlab-task:" + task, "third_party/unitree_rl_mjlab (compiled by mjlab)")
    # action scale + default pose
    ent = cfg.scene.entities["robot"]
    for r in s["joints"]:
        short = r["name"].split("/")[-1]
        r["name"] = short
        r["action_scale"] = next((v for k, v in G1_23DOF_ACTION_SCALE.items() if re.fullmatch(k, short)), None)
        dp = 0.0
        for k, v in ent.init_state.joint_pos.items():
            if re.fullmatch(k, short): dp = v
        r["default_pos"] = dp
    s["compiled_default_timestep"] = s["timestep"]  # Scene.compile() does not apply sim cfg
    s["timestep"] = float(cfg.sim.mujoco.timestep)
    s["decimation"] = cfg.decimation
    s["control_dt"] = cfg.decimation * s["timestep"]
    s["episode_length_s"] = cfg.episode_length_s
    s["task"] = task
    s["anchor_body"] = cfg.commands["motion"].anchor_body_name
    s["tracked_bodies"] = list(cfg.commands["motion"].body_names)
    s["note"] = "kp/kd/effort read from mjlab built-in position actuators; ankle effort is 2x5020."
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mjcf", nargs="*", default=[str(p) for p in DEFAULT_EXTRA if p.exists()])
    ap.add_argument("--out", default=str(ROOT / "robot_spec.json"))
    a = ap.parse_args()
    specs = [mjlab_model()]
    for p in a.mjcf:
        try:
            specs.append(model_summary(mujoco.MjModel.from_xml_path(p), Path(p).name, p))
        except Exception as e:
            print(f"!! could not load {p}: {e}", file=sys.stderr)
    Path(a.out).write_text(json.dumps(specs, indent=1))
    ref = specs[0]
    print(f"\n=== {ref['label']}  dt={ref['timestep']} decimation={ref['decimation']} control_dt={ref['control_dt']} total_mass={ref['total_mass']:.3f} kg")
    hdr = f"{'#':>2} {'joint':<24}{'range':<20}{'kp':>8}{'kd':>7}{'effort':>8}{'armat':>9}{'damp':>6}{'fric':>6}{'a_scale':>9}{'default':>8}"
    print(hdr)
    for r in ref["joints"]:
        print(f"{r['order']:>2} {r['name']:<24}[{r['range'][0]:+.2f},{r['range'][1]:+.2f}]   {r.get('kp',float('nan')):8.2f}{r.get('kd',float('nan')):7.2f}{(r.get('effort_limit') or float('nan')):8.1f}{r['armature']:9.4f}{r['damping']:6.2f}{r['frictionloss']:6.2f}{(r['action_scale'] or float('nan')):9.4f}{r['default_pos']:8.2f}")
    # cross-model comparison
    names = [r["name"] for r in ref["joints"]]
    for s in specs[1:]:
        print(f"\n=== {s['label']} dt={s['timestep']} joints={s['n_joints']} total_mass={s['total_mass']:.3f} kg")
        by = {r["name"]: r for r in s["joints"]}
        miss = [n for n in names if n not in by]; extra = [n for n in by if n not in names]
        if miss or extra: print("  joint-name diff: missing", miss, "extra", extra)
        same_order = [r["name"] for r in s["joints"]] == names
        print("  same joint order as mjlab:", same_order)
        for n in names:
            if n in by:
                o, r = ref["joints"][names.index(n)], by[n]
                d = []
                if not np.allclose(o["range"], r["range"], atol=1e-3): d.append(f"range {o['range']} vs {r['range']}")
                if r.get("effort_limit") and o.get("effort_limit") and abs(o["effort_limit"]-r["effort_limit"])>1e-3: d.append(f"effort {o['effort_limit']} vs {r['effort_limit']}")
                if abs(o["armature"]-r["armature"])>1e-5: d.append(f"armature {o['armature']:.4f} vs {r['armature']:.4f}")
                if d: print(f"  {n}: " + "; ".join(d))
        bm = {b["name"]: b["mass"] for b in ref["bodies"]}
        for b in s["bodies"]:
            if b["name"] in bm and abs(bm[b["name"]]-b["mass"])>1e-3:
                print(f"  mass {b['name']}: {bm[b['name']]:.3f} vs {b['mass']:.3f}")
    for sp in specs[1:]:
        fl = {j["name"]: (j["damping"], j["frictionloss"], j["armature"]) for j in sp["joints"]}
        print(f"{sp['label']}: sample joint damping/frictionloss/armature = {fl.get('left_knee_joint')}")
    print("\nfoot collision geoms (mjlab):", [f["geom"] for f in ref["foot_geoms"]])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
