#!/usr/bin/env python3
"""LIVE MuJoCo window: watch an ONNX policy dance in the committee's physics (same code path as kit/runner.py rollout).
  kit/.venv/bin/python tools/live_policy.py --onnx runs/<run>/scores/model_750/policy.onnx [--env Baseline|"Practice A"|"Practice B"|all]
        [--start 0|256|448|640|all] [--speed 1.0] [--once]
Cycles through the chosen environments x starts, real time (40 Hz control, 400 Hz physics), and repeats until the window is closed.
Overlay: env, start, tick/time, joint error vs the reference, FELL when the evaluator would stop.
Mouse: drag to rotate, right-drag to pan, scroll to zoom; double-click a body to track it. Close the window to quit."""
import argparse, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; KIT = ROOT / "kit"; sys.path.insert(0, str(KIT))
import numpy as np
import mujoco as m
import mujoco.viewer
import runner as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--env", default="all"); ap.add_argument("--start", default="all")
    ap.add_argument("--suite", default=str(KIT / "practice.json")); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    c = R.verify_feature_contract(R.read(KIT / "interface.json")); infer = R.preflight(Path(a.onnx), c)
    ref = R.read(KIT / "reference-R1.json"); suite = R.read(a.suite)
    envs = [s for s in suite["scenarios"] if a.env == "all" or s["label"] == a.env]
    starts = [s for s in R.start_refs(ref) if a.start == "all" or s.get("offset", 0) == int(a.start)]
    if not envs or not starts: sys.exit("no matching env/start")
    jobs = [(sc, sub) for sc in envs for sub in starts]
    asset = R.ASSETS / "g1_23dof.xml"
    # one viewer per environment model (friction/roughness are baked into the model): reuse the window by swapping model data in place
    model = R.scene(asset, jobs[0][0]); data = m.MjData(model)
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.type = m.mjtCamera.mjCAMERA_TRACKING; v.cam.trackbodyid = int(model.jnt_bodyid[0]); v.cam.distance = 3.0; v.cam.elevation = -10; v.cam.azimuth = 135
        while v.is_running():
            for sc, sub in jobs:
                if not v.is_running(): break
                fresh = R.scene(asset, sc)
                if sc.get("mass", 1.0) != 1.0:
                    fresh.body_mass[1:] *= sc["mass"]; fresh.body_inertia[1:] *= sc["mass"]
                with v.lock():                                     # copy the scenario's physical parameters into the displayed model
                    for f in ("geom_friction", "geom_pos", "geom_size", "geom_rgba", "body_mass", "body_inertia", "hfield_data"):
                        if hasattr(model, f) and getattr(model, f).shape == getattr(fresh, f).shape: getattr(model, f)[:] = getattr(fresh, f)
                    m.mj_setConst(model, data); m.mj_resetData(model, data)
                    qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]; vi = model.jnt_dofadr[model.actuator_trnid[:, 0]]
                    data.qpos[:3] = c["reset"]["base_xyz_m"]; data.qpos[3:7] = c["reset"]["base_quaternion_wxyz"]; data.qpos[qi] = c["reset"]["joint_rad"]
                    tick0 = sub.get("offset", 0)
                    if tick0:
                        data.qpos[:] = sub["initial"]["qpos"]; data.qvel[:] = sub["initial"]["qvel"]; data.qpos[2] += sc["roughness"]
                    m.mj_forward(model, data)
                kp = np.asarray(c["kp"]) * sc.get("gain", 1.0); kd = np.asarray(c["kd"]) * sc.get("gain", 1.0)
                rand = np.random.default_rng(sc["domain_seed"] + tick0); push_rng = np.random.default_rng(sc["domain_seed"] + tick0 + 7165)
                torso = m.mj_name2id(model, m.mjtObj.mjOBJ_BODY, "torso_link")
                previous = np.zeros(23, dtype=np.float32); status = "dancing"; errs = []
                dt = 1.0 / c["control_hz"] / a.speed; t_next = time.perf_counter()
                for k in range(len(sub["joints"])):
                    if not v.is_running(): break
                    with v.lock():
                        pushed = sc.get("push", 0) > 0 and k % 100 == 10
                        if pushed:
                            ang = push_rng.uniform(0, 2 * math.pi); data.qvel[:2] += sc["push"] * np.asarray([math.cos(ang), math.sin(ang)])
                        obs = R.observation(data, qi, vi, rand, sc["noise_rad"], previous, tick0 + k, ref["round"])
                        previous = infer(obs); action = R.targets(c, previous)
                        for _ in range(c["physics_hz"] // c["control_hz"]):
                            data.ctrl[:] = kp * (action - data.qpos[qi]) - kd * data.qvel[vi]; m.mj_step(model, data)
                        err = math.degrees(float(np.mean(np.abs(data.qpos[qi] - np.asarray(sub["joints"][k]))))); errs.append(err)
                        fell = (not np.isfinite(data.qpos).all()) or data.qpos[2] < 0.42 or data.xmat[torso, 8] < 0.45
                    t = tick0 + k
                    if fell: status = f"FELL at {t / 40:.1f}s"
                    v.set_texts((m.mjtFontScale.mjFONTSCALE_150, m.mjtGridPos.mjGRID_TOPLEFT,
                                 f"{sc['label']}  (friction {sc['friction']}, gain {sc['gain']}, push {sc['push']} m/s)\nstart {tick0 / 40:.1f}s   tick {t}   t={t / 40:5.1f}s\njoint error {err:4.1f} deg   mean {np.mean(errs):4.1f}" + ("\nPUSH!" if pushed else ""),
                                 status))
                    v.sync()
                    t_next += dt; time.sleep(max(0.0, t_next - time.perf_counter()))
                    if fell: break
                print(f"{sc['label']:11s} start {tick0 / 40:4.1f}s  {status:22s} mean joint error {np.mean(errs):.1f} deg", flush=True)
                end = time.perf_counter() + 1.5
                while v.is_running() and time.perf_counter() < end: v.sync(); time.sleep(0.03)
            if a.once: break


if __name__ == "__main__":
    main()
