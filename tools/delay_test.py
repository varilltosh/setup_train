#!/usr/bin/env python3
"""Committee physics (kit/runner.py rollout) + optional ACTION delay and SENSOR (observation) delay, in physics substeps of 2.5 ms.
  kit/.venv/bin/python tools/delay_test.py --onnx X.onnx [--suite kit/practice.json] --act-ms 0,10,25,40 --obs-ms 0,20,40
Scores with the runner's own score formula (same five criteria), 4 starts per environment."""
import argparse, collections, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; KIT = ROOT / "kit"; sys.path.insert(0, str(KIT))
import numpy as np, mujoco as m
import runner as R

def rollout(c, ref, sc, infer, sub, act_steps, obs_steps):
    model = R.scene(R.ASSETS / "g1_23dof.xml", sc); data = m.MjData(model)
    if sc.get("mass", 1.0) != 1.0:
        model.body_mass[1:] *= sc["mass"]; model.body_inertia[1:] *= sc["mass"]; m.mj_setConst(model, data)
    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]; vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    data.qpos[:3] = c["reset"]["base_xyz_m"]; data.qpos[3:7] = c["reset"]["base_quaternion_wxyz"]; data.qpos[qi] = c["reset"]["joint_rad"]
    tick0 = sub.get("offset", 0)
    if tick0:
        data.qpos[:] = sub["initial"]["qpos"]; data.qvel[:] = sub["initial"]["qvel"]; data.qpos[2] += sc["roughness"]
    kp = np.asarray(c["kp"]) * sc.get("gain", 1.0); kd = np.asarray(c["kd"]) * sc.get("gain", 1.0)
    rand = np.random.default_rng(sc["domain_seed"] + tick0); push_rng = np.random.default_rng(sc["domain_seed"] + tick0 + 7165)
    torso = m.mj_name2id(model, m.mjtObj.mjOBJ_BODY, "torso_link"); m.mj_forward(model, data)
    sub_n = c["physics_hz"] // c["control_hz"]
    prev = np.zeros(23, np.float32); n = len(sub["joints"])
    # delay lines at physics-substep resolution
    target_q = collections.deque([R.targets(c, prev)] * (act_steps + 1), maxlen=act_steps + 1)
    snap = collections.deque([(data.qpos.copy(), data.qvel.copy(), data.sensordata.copy())] * (obs_steps + 1), maxlen=obs_steps + 1)
    done = 0; jsum = 0.0
    for k in range(n):
        if sc.get("push", 0) > 0 and k % 100 == 10:
            ang = push_rng.uniform(0, 2 * math.pi); data.qvel[:2] += sc["push"] * np.asarray([math.cos(ang), math.sin(ang)])
        # observation from the state obs_steps substeps ago
        q_now, v_now, s_now = data.qpos.copy(), data.qvel.copy(), data.sensordata.copy()
        qo, vo, so = snap[0]
        data.qpos[:], data.qvel[:], data.sensordata[:] = qo, vo, so
        obs = R.observation(data, qi, vi, rand, sc["noise_rad"], prev, tick0 + k, "R1")
        data.qpos[:], data.qvel[:], data.sensordata[:] = q_now, v_now, s_now
        prev = infer(obs); new_t = R.targets(c, prev)
        for _ in range(sub_n):
            target_q.append(new_t); tgt = target_q[0]
            data.ctrl[:] = kp * (tgt - data.qpos[qi]) - kd * data.qvel[vi]; m.mj_step(model, data)
            snap.append((data.qpos.copy(), data.qvel.copy(), data.sensordata.copy()))
        if (not np.isfinite(data.qpos).all()) or data.qpos[2] < 0.42 or data.xmat[torso, 8] < 0.45: break
        done += 1
        jsum += R.qscore(math.degrees(float(np.mean(np.abs(data.qpos[qi] - np.asarray(sub["joints"][k]))))), 5., 25.)
    return done, n, 45 * jsum / n

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--onnx", required=True); ap.add_argument("--suite", default=str(KIT / "practice.json"))
    ap.add_argument("--act-ms", default="0,10,25,40"); ap.add_argument("--obs-ms", default="0"); ap.add_argument("--envs", default="")
    a = ap.parse_args()
    c = R.verify_feature_contract(R.read(KIT / "interface.json")); infer = R.preflight(Path(a.onnx), c); ref = R.read(KIT / "reference-R1.json")
    envs = [s for s in R.read(a.suite)["scenarios"] if not a.envs or s["label"] in a.envs.split(",")]
    dt_ms = 1000.0 / c["physics_hz"]
    for am in [float(x) for x in a.act_ms.split(",")]:
        for om in [float(x) for x in a.obs_ms.split(",")]:
            fin = tot = 0; frames = []; jsc = []
            for sc in envs:
                for sub in R.start_refs(ref):
                    d, n, j = rollout(c, ref, sc, infer, sub, int(round(am / dt_ms)), int(round(om / dt_ms)))
                    fin += d == n; tot += 1; frames.append(f"{d}/{n}"); jsc.append(j)
            print(f"action delay {am:4.0f} ms  sensor delay {om:4.0f} ms   finished {fin}/{tot}   joint score {np.mean(jsc):4.1f}/45   frames {' '.join(frames)}", flush=True)

if __name__ == "__main__":
    main()
