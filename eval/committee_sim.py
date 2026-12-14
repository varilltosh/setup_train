#!/usr/bin/env python3
"""Committee-style evaluator: plain CPU MuJoCo + onnxruntime, randomized physics.

  python eval/committee_sim.py --onnx run/policy.onnx --motion m.npz [--meta ..] [--mjcf a.xml b.xml] [--dt 0.002 0.005]
         [--episodes 200] [--seed 0] [--workers 8] [--nominal] [--out DIR]
Outputs DIR/episodes.csv, DIR/summary.json (+ DIR/videos/worst_*.mp4).
"""
import argparse, csv, json, multiprocessing as mp, os, sys, time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy")); sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

METRICS = ["completed_frac", "time_to_fall_s", "mpjpe_mm", "global_root_err_m", "joint_err_rad", "anchor_ori_err_deg",
           "action_rate", "jerk", "torque_rms", "hf_ratio", "foot_slip"]
LOWER_BETTER = {m: True for m in METRICS}; LOWER_BETTER.update(completed_frac=False, time_to_fall_s=False)


def sample_params(cfg, seed, ep, nominal):
    """Fixed draw order -> identical parameters on every machine for the same (seed, episode)."""
    R = cfg["randomization"]; rng = np.random.default_rng([seed, ep])
    u = lambda k: rng.uniform(*R[k])
    p = dict(friction=u("friction"), payload=u("payload_kg"), effort=u("effort_scale"), tilt=u("gravity_tilt_deg"),
             tilt_dir=rng.uniform(0, 2 * np.pi), latency=int(rng.integers(R["latency_steps"][0], R["latency_steps"][1] + 1)),
             push_speed=u("push_speed"), push_phase=rng.uniform(0, 1), com=rng.uniform(*R["com_m"], 3),
             link_mass=rng.uniform(*R["link_mass_scale"], 64), kp=rng.uniform(*R["kp_scale"], 32), kd=rng.uniform(*R["kd_scale"], 32),
             frictionloss=rng.uniform(*R["frictionloss"], 32), armature=rng.uniform(*R["armature_scale"], 32),
             push_seed=int(rng.integers(0, 2**31)))
    if nominal:
        p = dict(friction=None, payload=0.0, effort=1.0, tilt=0.0, tilt_dir=0.0, latency=0, push_speed=0.0, push_phase=0.0,
                 com=np.zeros(3), link_mass=np.ones(64), kp=np.ones(32), kd=np.ones(32), frictionloss=None, armature=np.ones(32), push_seed=0)
    return p


def apply_params(sim, p, cfg):
    import mujoco
    m = sim.model
    if p["friction"] is not None:
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if b == 0 or "ankle_roll" in nm or "foot" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""):
                m.geom_friction[g, 0] = p["friction"]
    nb = m.nbody
    for b in range(1, nb):
        s = p["link_mass"][(b - 1) % 64]
        m.body_mass[b] *= s; m.body_inertia[b] *= s
    tid = sim.anchor_body
    m.body_mass[tid] += p["payload"]
    m.body_ipos[tid] += p["com"]
    n = len(sim.names)
    sim.kp = sim.kp * p["kp"][:n]; sim.kd = sim.kd * p["kd"][:n]; sim.effort = sim.effort * p["effort"]
    if p["armature"] is not None:
        m.dof_armature[sim.dadr] *= p["armature"][:n]
    if p["frictionloss"] is not None:
        m.dof_frictionloss[sim.dadr] = p["frictionloss"][:n]
    th = np.radians(p["tilt"]); g = 9.81
    m.opt.gravity[:] = [g * np.sin(th) * np.cos(p["tilt_dir"]), g * np.sin(th) * np.sin(p["tilt_dir"]), -g * np.cos(th)]
    sim.act_latency = p["latency"]


def hf_ratio(q, fs):
    if len(q) < 32: return 0.0
    x = q - q.mean(0, keepdims=True)
    P = np.abs(np.fft.rfft(x, axis=0)) ** 2; f = np.fft.rfftfreq(len(q), 1 / fs)
    tot = P[1:].sum(0) + 1e-12
    return float(np.mean(P[f > 5].sum(0) / tot))


def run_episode(job):
    import mujoco
    from mujoco_runner import PolicySim, qmat, qmul, qconj
    cfg, onnx, meta, motion, mjcf, dt, seed, ep, nominal, video, max_s = job
    p = sample_params(cfg, seed, ep, nominal)
    sim = PolicySim(mjcf, onnx, meta, motion, dt=dt, providers=("CPUExecutionProvider",))
    sim.sess = __import__("onnxruntime").InferenceSession(str(onnx), __import__("onnxruntime").SessionOptions(), providers=["CPUExecutionProvider"])
    apply_params(sim, p, cfg)
    sim.reset()
    F = cfg["fall"]; fs = 1.0 / sim.control_dt
    n_total = sim.T if not max_s else min(sim.T, int(max_s * fs))
    prng = np.random.default_rng(p["push_seed"]); R = cfg["randomization"]
    next_push = (R["push_interval_s"][0] + p["push_phase"] * (R["push_interval_s"][1] - R["push_interval_s"][0])) if not nominal else 1e9
    gdir = -np.array(sim.model.opt.gravity) / np.linalg.norm(sim.model.opt.gravity)
    mo = sim.mo; bn = sim.meta["motion_body_names"]
    body_ids = [mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in bn]
    rec = {k: [] for k in ("q", "ref_q", "act", "tau", "slip", "root", "ref_root", "anch_err", "mpjpe")}
    fell_at = None; below = 0.0
    rend = None; frames = []
    if video:
        sim.model.vis.global_.offheight, sim.model.vis.global_.offwidth = 360, 480
        rend = mujoco.Renderer(sim.model, 360, 480); cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 3.0, -10, 140
    for i in range(n_total):
        info = sim.step(); t = min(sim.t, sim.T - 1) ; d = sim.data
        now = i * sim.control_dt
        if now >= next_push:
            ang = prng.uniform(0, 2 * np.pi); sp = p["push_speed"]
            sim.push((sp * np.cos(ang), sp * np.sin(ang)))
            next_push += prng.uniform(*R["push_interval_s"])
        pel = d.xpos[sim.pelvis_body]; Rp = qmat(d.xquat[sim.pelvis_body])
        tilt = np.degrees(np.arccos(np.clip(Rp[:, 2] @ gdir, -1, 1)))
        ref_pel = mo["body_pos_w"][t, sim.pelvis_i]
        below = below + sim.control_dt if (ref_pel[2] - pel[2]) > F["below_ref_m"] else 0.0
        # local MPJPE: bodies relative to pelvis in a yaw-aligned frame
        def yaw_frame(q):
            w, x, y, z = q; yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)); c, s = np.cos(yaw), np.sin(yaw)
            return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])   # world->heading
        Hs = yaw_frame(d.xquat[sim.pelvis_body]); Hr = yaw_frame(mo["body_quat_w"][t, sim.pelvis_i])
        ps = (d.xpos[body_ids] - pel) @ Hs.T; pr = (mo["body_pos_w"][t] - ref_pel) @ Hr.T
        rec["mpjpe"].append(np.linalg.norm(ps - pr, axis=1).mean() * 1000)
        qa = d.xquat[sim.anchor_body]; qr = mo["body_quat_w"][t, sim.anchor_i]
        rel = qmul(qconj(qa), qr); rec["anch_err"].append(np.degrees(2 * np.arctan2(np.linalg.norm(rel[1:]), abs(rel[0]))))
        rec["q"].append(d.qpos[sim.qadr].copy()); rec["ref_q"].append(mo["joint_pos"][t]); rec["act"].append(info["action"])
        rec["tau"].append(info["tau_rms"]); rec["slip"].append(info["slip"]); rec["root"].append(pel.copy()); rec["ref_root"].append(ref_pel)
        if rend is not None and i % 2 == 0:
            cam.lookat[:] = [pel[0], pel[1], 0.8]; rend.update_scene(d, cam); frames.append(rend.render().copy())
        if pel[2] < F["pelvis_z_min"] or tilt > F["tilt_deg"] or below > F["below_ref_s"]:
            fell_at = now; break
    n = len(rec["q"]); q = np.array(rec["q"]); a = np.array(rec["act"])
    jerk = np.abs(np.diff(q, 3, axis=0)).mean() * fs ** 3 if n > 4 else 0.0
    out = dict(motion=Path(motion).stem, mjcf=Path(mjcf).name, dt=dt, mode="nominal" if nominal else "randomized", episode=ep,
               success=int(fell_at is None), completed_frac=n / n_total, time_to_fall_s=(fell_at if fell_at is not None else n_total / fs),
               mpjpe_mm=float(np.mean(rec["mpjpe"])), global_root_err_m=float(np.linalg.norm(np.array(rec["root"]) - np.array(rec["ref_root"]), axis=1).mean()),
               joint_err_rad=float(np.abs(q - np.array(rec["ref_q"])).mean()), anchor_ori_err_deg=float(np.mean(rec["anch_err"])),
               action_rate=float(np.abs(np.diff(a, axis=0)).mean()) if n > 1 else 0.0, jerk=float(jerk),
               torque_rms=float(np.mean(rec["tau"])), hf_ratio=hf_ratio(q, fs), foot_slip=float(np.mean(rec["slip"])),
               friction=p["friction"] if p["friction"] is not None else float("nan"), payload=p["payload"], latency=p["latency"], tilt_deg=p["tilt"])
    if video and frames:
        import imageio; imageio.mimsave(video, frames, fps=fs / 2, macro_block_size=1)
    return out


def summarize(rows):
    S = {}
    groups = {}
    for r in rows: groups.setdefault((r["motion"], r["mjcf"], r["dt"], r["mode"]), []).append(r)
    for (mo, mj, dt, mode), rs in groups.items():
        key = f"{mo}|{mj}|dt={dt}|{mode}"
        g = dict(episodes=len(rs), success_rate=float(np.mean([r["success"] for r in rs])))
        for m in METRICS:
            v = np.array([r[m] for r in rs], float)
            g[m] = dict(mean=float(v.mean()), worst5=float(np.percentile(v, 5 if not LOWER_BETTER[m] else 95)))
        S[key] = g
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--meta"); ap.add_argument("--motion", nargs="+", required=True)
    ap.add_argument("--mjcf", nargs="+"); ap.add_argument("--dt", nargs="+", type=float); ap.add_argument("--episodes", type=int)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--nominal", action="store_true", help="only nominal (no randomization), 1 episode per config")
    ap.add_argument("--also-nominal", action="store_true", help="run nominal in addition to randomized")
    ap.add_argument("--config", default=str(ROOT / "configs" / "committee_sim.yaml")); ap.add_argument("--out", required=True)
    ap.add_argument("--no-video", action="store_true"); ap.add_argument("--max-seconds", type=float)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    mjcfs = a.mjcf or [str(ROOT / m) for m in cfg["mjcfs"]]; dts = a.dt or cfg["dts"]; eps = a.episodes or cfg["episodes"]
    max_s = a.max_seconds if a.max_seconds is not None else cfg["max_seconds"]
    meta = a.meta or str(Path(a.onnx).with_name(Path(a.onnx).stem + "_meta.json"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for motion in a.motion:
        for mj in mjcfs:
            for dt in dts:
                if a.nominal or a.also_nominal: jobs.append((cfg, a.onnx, meta, motion, mj, dt, a.seed, 0, True, None, max_s))
                if not a.nominal:
                    jobs += [(cfg, a.onnx, meta, motion, mj, dt, a.seed, e, False, None, max_s) for e in range(eps)]
    print(f"[committee_sim] {len(jobs)} episodes, workers={a.workers}, mjcfs={[Path(m).name for m in mjcfs]}, dts={dts}")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    rows = []
    with ctx.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_episode, jobs)):
            rows.append(r)
            if (i + 1) % max(1, len(jobs) // 10) == 0: print(f"  {i + 1}/{len(jobs)}  ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: (r["motion"], r["mjcf"], r["dt"], r["mode"], r["episode"]))
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = dict(onnx=str(a.onnx), seed=a.seed, episodes=eps, config=a.config, wall_s=time.time() - t0, groups=summarize(rows))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    # videos of the 3 worst randomized episodes
    if not a.no_video and not a.nominal:
        rr = [r for r in rows if r["mode"] == "randomized"]
        worst = sorted(rr, key=lambda r: (r["completed_frac"], -r["mpjpe_mm"]))[:3]
        (out / "videos").mkdir(exist_ok=True)
        for k, r in enumerate(worst):
            mj = next(m for m in mjcfs if Path(m).name == r["mjcf"]); mo = next(m for m in a.motion if Path(m).stem == r["motion"])
            run_episode((cfg, a.onnx, meta, mo, mj, r["dt"], a.seed, r["episode"], False, str(out / "videos" / f"worst_{k + 1}_ep{r['episode']}.mp4"), max_s))
    for k, g in summ["groups"].items():
        print(f"{k}: success={g['success_rate']:.3f} mpjpe={g['mpjpe_mm']['mean']:.1f}mm joint_err={g['joint_err_rad']['mean']:.3f} jerk={g['jerk']['mean']:.0f} act_rate={g['action_rate']['mean']:.3f}")
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
