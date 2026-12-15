#!/usr/bin/env python3
"""Plain CPU MuJoCo + onnxruntime policy runner. No torch / mjlab / mujoco_warp needed.

  python deploy/mujoco_runner.py --onnx policy.onnx --motion motion.npz --mjcf scene.xml [--dt 0.005] [--video out.mp4]

Joint mapping is BY NAME (policy_meta.json / ONNX metadata). Explicit PD loop:
    tau = kp*(q_target - q) - kd*qd, clipped to effort limits, at the chosen physics dt.
Joints in the MJCF that the policy does not control (e.g. 29-DoF models) are held at 0 with a PD law.
"""
import argparse, json, sys, time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

HOLD_GAINS = {"waist_roll": (28.5, 1.8, 50.0), "waist_pitch": (28.5, 1.8, 50.0), "wrist": (14.25, 0.91, 5.0)}


# ---------------------------------------------------------------- small quaternion helpers (wxyz)
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])

def qconj(q): return np.array([q[0], -q[1], -q[2], -q[3]])

def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def load_model(mjcf, dt=None):
    """Load an MJCF; add a ground plane if the file has none (e.g. unitree_ros g1_23dof*.xml)."""
    spec = mujoco.MjSpec.from_file(str(mjcf))
    has_plane = any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms)
    if not has_plane:
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], rgba=[0.3, 0.35, 0.4, 1],
                                friction=[0.8, 0.005, 0.0001])
        spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], diffuse=[0.7, 0.7, 0.7])
    if dt is not None:
        spec.option.timestep = dt
    return spec.compile()


class PolicySim:
    def __init__(self, mjcf, onnx_path, meta, motion, dt=None, effort_source="auto", providers=("CPUExecutionProvider",)):
        self.meta = json.load(open(meta)) if isinstance(meta, (str, Path)) else meta
        M = self.meta
        self.model = load_model(mjcf, dt if dt else M["physics_dt"])
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.dt = m.opt.timestep
        self.control_dt = M["control_dt"]
        self.decimation = max(1, int(round(self.control_dt / self.dt)))
        if abs(self.decimation * self.dt - self.control_dt) > 1e-9:
            print(f"[runner] WARNING: control dt {self.control_dt} not a multiple of physics dt {self.dt}; using decimation {self.decimation}")
        self.sess = ort.InferenceSession(str(onnx_path), providers=list(providers))
        self.names = M["joint_names"]
        nj = len(self.names)
        jid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(m.njnt)}
        missing = [n for n in self.names if n not in jid]
        if missing: raise ValueError(f"MJCF lacks policy joints {missing}")
        self.qadr = np.array([m.jnt_qposadr[jid[n]] for n in self.names]); self.dadr = np.array([m.jnt_dofadr[jid[n]] for n in self.names])
        self.jrange = np.array([m.jnt_range[jid[n]] for n in self.names])
        # Explicit PD (kd*dt/inertia) diverges on MJCFs without joint armature (e.g. unitree_ros g1_23dof*.xml at dt=0.005).
        zero = m.dof_armature[self.dadr] == 0.0
        if zero.any() and "armature" in self.meta:
            m.dof_armature[self.dadr[zero]] = np.array(self.meta["armature"])[zero]
            print(f"[runner] WARNING: MJCF has zero armature on {int(zero.sum())} policy joints; using training armature (explicit PD is unstable otherwise)")
        # extra (uncontrolled-by-policy) hinge joints: hold at 0
        self.extra = [(n, j) for n, j in jid.items() if n and n not in self.names and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        self.ex_qadr = np.array([m.jnt_qposadr[j] for _, j in self.extra], int); self.ex_dadr = np.array([m.jnt_dofadr[j] for _, j in self.extra], int)
        g = [next((v for k, v in HOLD_GAINS.items() if k in n), (14.25, 0.91, 25.0)) for n, _ in self.extra]
        self.ex_kp, self.ex_kd, self.ex_eff = (np.array([x[i] for x in g]) for i in range(3)) if g else (np.zeros(0),) * 3
        # actuators: motor on the joint -> ctrl ; else qfrc_applied
        act = {}
        for a in range(m.nu):
            if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_biastype[a] == 0 and m.actuator_gainprm[a, 0] == 1.0:
                act[int(m.actuator_trnid[a, 0])] = a
        self.act_ids = [act.get(jid[n], -1) for n in self.names]
        self.ex_act = [act.get(j, -1) for _, j in self.extra]
        self.kp = np.array(M["kp"], float); self.kd = np.array(M["kd"], float)
        self.effort = np.array(M["effort_limit"], float)
        if effort_source == "auto":
            for i, a in enumerate(self.act_ids):
                if a >= 0 and m.actuator_ctrllimited[a]: self.effort[i] = min(self.effort[i], m.actuator_ctrlrange[a, 1])
        self.default = np.array(M["default_joint_pos"], float); self.scale = np.array(M["action_scale"], float)
        self.ema = M["ema_filter"]; self.alpha = M["ema_alpha"]
        # motion
        z = np.load(motion)
        self.mo = {k: z[k] for k in z.files}
        self.T = len(self.mo["joint_pos"])
        bn = M["motion_body_names"]; self.pelvis_i = bn.index("pelvis"); self.anchor_i = bn.index(M["anchor_body_name"])
        self.anchor_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, M["anchor_body_name"])
        self.pelvis_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.foot_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.gyro = next((s for s in range(m.nsensor) if m.sensor_type[s] == mujoco.mjtSensor.mjSENS_GYRO and
                          mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, m.sensor_objid[s]) == "imu_in_pelvis"), None)
        self.layout = M["obs_layout"]
        for t in self.layout:
            if t["name"] not in ("command", "motion_anchor_ori_b", "base_ang_vel", "joint_pos", "joint_vel", "actions"):
                raise NotImplementedError(f"obs term {t['name']} needs a state estimator; not supported in plain runner")
        # randomization hooks (set by committee_sim)
        self.encoder_bias = np.zeros(nj); self.act_latency = 0; self.obs_latency = 0
        self.gravity_tilt = None
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        m, d, mo = self.model, self.data, self.mo
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = mo["body_pos_w"][0, self.pelvis_i]; d.qpos[3:7] = mo["body_quat_w"][0, self.pelvis_i]
        d.qpos[self.qadr] = mo["joint_pos"][0]
        d.qvel[:3] = mo["body_lin_vel_w"][0, self.pelvis_i]
        d.qvel[3:6] = qmat(d.qpos[3:7]).T @ mo["body_ang_vel_w"][0, self.pelvis_i]
        d.qvel[self.dadr] = mo["joint_vel"][0]
        mujoco.mj_forward(m, d)
        self.t = 0; self.last_action = np.zeros(len(self.names)); self.filt = np.zeros(len(self.names))
        self.act_q = deque([np.zeros(len(self.names))] * (self.act_latency + 1), maxlen=self.act_latency + 1)
        self.obs_hist = {t["name"]: deque(maxlen=max(1, t["history"])) for t in self.layout}
        self.obs_delay_buf = deque(maxlen=self.obs_latency + 1)

    def _term(self, name):
        d, mo, t = self.data, self.mo, min(self.t, self.T - 1)
        if name == "command":
            return np.concatenate([mo["joint_pos"][t], mo["joint_vel"][t]])
        if name == "motion_anchor_ori_b":
            q_r = d.xquat[self.anchor_body].copy(); q_m = mo["body_quat_w"][t, self.anchor_i]
            R = qmat(qmul(qconj(q_r), q_m))
            return R[:, :2].reshape(-1)
        if name == "base_ang_vel":
            if self.gyro is not None:
                a = self.model.sensor_adr[self.gyro]; return d.sensordata[a:a + 3].copy()
            return d.qvel[3:6].copy()
        if name == "joint_pos":
            return d.qpos[self.qadr] + self.encoder_bias - self.default
        if name == "joint_vel":
            return d.qvel[self.dadr].copy()
        if name == "actions":
            return self.last_action.copy()
        raise KeyError(name)

    def observe(self):
        parts = []
        for t in self.layout:
            x = self._term(t["name"]); h = self.obs_hist[t["name"]]
            if t["history"] > 0:
                if not h: [h.append(x) for _ in range(t["history"])]
                else: h.append(x)
                x = np.concatenate(list(h))        # oldest -> newest (assumed; verify with parity test if history used)
            parts.append(x)
        o = np.concatenate(parts).astype(np.float32)
        self.obs_delay_buf.append(o)
        return self.obs_delay_buf[0] if len(self.obs_delay_buf) else o

    def policy(self, obs):
        return self.sess.run(None, {"obs": obs[None]})[0][0].astype(float)

    # ------------------------------------------------------------ stepping
    def apply_pd(self, target):
        d = self.data
        q, qd = d.qpos[self.qadr], d.qvel[self.dadr]
        tau = np.clip(self.kp * (target - q) - self.kd * qd, -self.effort, self.effort)
        for i, a in enumerate(self.act_ids):
            if a >= 0: d.ctrl[a] = tau[i]
        d.qfrc_applied[self.dadr[[i for i, a in enumerate(self.act_ids) if a < 0]]] = tau[[i for i, a in enumerate(self.act_ids) if a < 0]]
        if len(self.extra):
            qe, qde = d.qpos[self.ex_qadr], d.qvel[self.ex_dadr]
            te = np.clip(self.ex_kp * (0 - qe) - self.ex_kd * qde, -self.ex_eff, self.ex_eff)
            for i, a in enumerate(self.ex_act):
                if a >= 0: d.ctrl[a] = te[i]
                else: d.qfrc_applied[self.ex_dadr[i]] = te[i]
        return tau

    def step(self, action=None):
        """One policy step. Returns dict of per-step logs."""
        if action is None:
            action = self.policy(self.observe())
        self.last_action = action.copy()
        if self.ema:
            self.filt = self.alpha * action + (1 - self.alpha) * self.filt; a_used = self.filt
        else:
            a_used = action
        self.act_q.append(a_used.copy()); a_used = self.act_q[0]          # command latency (policy steps)
        target = self.default + self.scale * a_used
        m, d = self.model, self.data
        tau_sq = 0.0; slip = 0.0; nc = 0
        for _ in range(self.decimation):
            tau = self.apply_pd(target)
            mujoco.mj_step(m, d)
            tau_sq += float(np.mean(tau ** 2))
        # foot slip (policy rate): horizontal speed of ankle links that touch the ground
        vel = np.zeros(6)
        for c in range(d.ncon):
            con = d.contact[c]
            for g, o in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                b = m.geom_bodyid[g]
                if b in self.foot_bodies and m.geom_bodyid[o] == 0:
                    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
                    slip += np.linalg.norm(vel[3:5]); nc += 1
        self.t += 1
        return dict(tau_rms=np.sqrt(tau_sq / self.decimation), slip=slip / max(nc, 1) if nc else 0.0,
                    action=action.copy(), tau_last=tau.copy())

    def state(self):
        d = self.data
        return dict(q=d.qpos[self.qadr].copy(), qd=d.qvel[self.dadr].copy(), root_pos=d.qpos[:3].copy(), root_quat=d.qpos[3:7].copy(),
                    anchor_quat=d.xquat[self.anchor_body].copy(), anchor_pos=d.xpos[self.anchor_body].copy(), xpos=d.xpos.copy(), xquat=d.xquat.copy())

    def push(self, lin_xy=(0.0, 0.0), ang=(0.0, 0.0, 0.0)):
        self.data.qvel[0] += lin_xy[0]; self.data.qvel[1] += lin_xy[1]
        self.data.qvel[3:6] += qmat(self.data.qpos[3:7]).T @ np.asarray(ang)


def run(sim: PolicySim, seconds=None, video=None, log_prefix=None, render_size=(480, 640)):
    n = int(round((seconds or (sim.T * sim.control_dt)) / sim.control_dt))
    rend = None
    frames = []
    if video:
        sim.model.vis.global_.offheight, sim.model.vis.global_.offwidth = render_size
        rend = mujoco.Renderer(sim.model, *render_size); cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 3.0, -10, 140
    logs = {k: [] for k in ("q", "qd", "action", "tau_rms", "root_pos", "ref_root_pos", "ref_q")}
    t0 = time.time()
    for i in range(n):
        info = sim.step(); s = sim.state(); t = min(sim.t - 1, sim.T - 1)
        logs["q"].append(s["q"]); logs["qd"].append(s["qd"]); logs["action"].append(info["action"]); logs["tau_rms"].append(info["tau_rms"])
        logs["root_pos"].append(s["root_pos"]); logs["ref_root_pos"].append(sim.mo["body_pos_w"][t, sim.pelvis_i]); logs["ref_q"].append(sim.mo["joint_pos"][t])
        if rend is not None and i % 2 == 0:
            cam.lookat[:] = [s["root_pos"][0], s["root_pos"][1], 0.8]; rend.update_scene(sim.data, cam); frames.append(rend.render().copy())
        if s["root_pos"][2] < 0.25:
            print(f"[runner] FELL at t={i * sim.control_dt:.2f}s (pelvis z={s['root_pos'][2]:.2f})"); break
    out = {k: np.array(v) for k, v in logs.items()}
    out["wall_s"] = time.time() - t0
    if video and frames:
        import imageio; imageio.mimsave(video, frames, fps=1 / sim.control_dt / 2, macro_block_size=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--motion", required=True); ap.add_argument("--mjcf", required=True)
    ap.add_argument("--meta"); ap.add_argument("--dt", type=float); ap.add_argument("--seconds", type=float)
    ap.add_argument("--video"); ap.add_argument("--log")
    a = ap.parse_args()
    meta = a.meta or str(Path(a.onnx).with_name(Path(a.onnx).stem + "_meta.json"))
    sim = PolicySim(a.mjcf, a.onnx, meta, a.motion, dt=a.dt)
    print(f"[runner] mjcf={a.mjcf} physics dt={sim.dt} decimation={sim.decimation} control dt={sim.control_dt} extra held joints={[n for n,_ in sim.extra]}")
    out = run(sim, a.seconds, a.video)
    err = np.abs(out["q"] - out["ref_q"]).mean()
    print(f"[runner] steps={len(out['q'])} mean |q-q_ref|={err:.4f} rad  pelvis z end={out['root_pos'][-1,2]:.3f}  wall={out['wall_s']:.1f}s")
    if a.log: np.savez(a.log, **out)


if __name__ == "__main__":
    main()
