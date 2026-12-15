#!/usr/bin/env python3
"""Watch a policy in the COMMITTEE's MuJoCo (kit/runner.py physics) next to the reference pose.   Run with the kit python:

  kit/.venv/bin/python tools/view_policy.py --onnx runs/<run>/scores/model_500/policy.onnx --out dance.mp4 \
        [--env Baseline|"Practice A"|"Practice B"] [--start 0|256|448|640] [--motion motions/processed/ref_R1.npz] [--suite kit/practice.json]

Left = the policy's robot simulated exactly like the evaluator (same MJCF, 400 Hz, gains, noise, pushes, friction).
Right = the reference pose (joints from reference-R1.json) drawn kinematically. Text shows tick, time and mean joint error in degrees.
The video stops where the robot loses balance (root < 0.42 m or torso up < 0.45), as the evaluator would."""
import argparse, math, os, sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
sys.path.insert(0, str(KIT))
import numpy as np
import mujoco as m
import runner as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--out", default="policy_vs_ref.mp4")
    ap.add_argument("--env", default="Baseline"); ap.add_argument("--start", type=int, default=0, choices=[0, 256, 448, 640])
    ap.add_argument("--suite", default=str(KIT / "practice.json")); ap.add_argument("--motion", default=str(ROOT / "motions/processed/ref_R1v2.npz"))
    ap.add_argument("--width", type=int, default=520); ap.add_argument("--height", type=int, default=420)
    ap.add_argument("--snap", default="", help="comma list of ticks to also save as PNG next to the video (the stop frame is always saved)")
    ap.add_argument("--azimuth", type=float, default=135.0); ap.add_argument("--stride", type=int, default=1, help="render every Nth control tick (40 Hz / N)")
    a = ap.parse_args()

    c = R.verify_feature_contract(R.read(KIT / "interface.json"))
    infer = R.preflight(Path(a.onnx), c)
    ref = R.read(KIT / "reference-R1.json")
    suite = R.read(a.suite)
    sc = next(s for s in suite["scenarios"] if s["label"] == a.env)
    sub = next(s for s in R.start_refs(ref) if s.get("offset", 0) == a.start)
    mot = np.load(a.motion)
    ref_pos, ref_quat = mot["body_pos_w"][:, 0], mot["body_quat_w"][:, 0]          # synthesised pelvis pose (tilt from base_up), wxyz

    asset = R.ASSETS / "g1_23dof.xml"
    model = R.scene(asset, sc); data = m.MjData(model); dref = m.MjData(model)
    joints = model.actuator_trnid[:, 0]; qi = model.jnt_qposadr[joints]; vi = model.jnt_dofadr[joints]
    if sc.get("mass", 1.0) != 1.0:
        model.body_mass[1:] *= sc["mass"]; model.body_inertia[1:] *= sc["mass"]; m.mj_setConst(model, data)
    data.qpos[:3] = c["reset"]["base_xyz_m"]; data.qpos[3:7] = c["reset"]["base_quaternion_wxyz"]; data.qpos[qi] = c["reset"]["joint_rad"]
    tick0 = sub.get("offset", 0)
    if tick0:
        data.qpos[:] = sub["initial"]["qpos"]; data.qvel[:] = sub["initial"]["qvel"]; data.qpos[2] += sc["roughness"]
    kp = np.asarray(c["kp"]) * sc.get("gain", 1.0); kd = np.asarray(c["kd"]) * sc.get("gain", 1.0)
    rand = np.random.default_rng(sc["domain_seed"] + tick0); push_rng = np.random.default_rng(sc["domain_seed"] + tick0 + 7165)
    torso = m.mj_name2id(model, m.mjtObj.mjOBJ_BODY, "torso_link"); pelvis = int(model.jnt_bodyid[0])
    m.mj_forward(model, data)
    # the reference root has its own world heading; rotate the DISPLAYED reference so it faces the same way as the policy robot at the start
    def heading_of(q):
        w_, x_, y_, z_ = q; fx = 1 - 2 * (y_ * y_ + z_ * z_); fy = 2 * (x_ * y_ + w_ * z_); return math.atan2(fy, fx)
    yaw_off = heading_of(data.qpos[3:7]) - heading_of(ref_quat[tick0])
    qz = np.array([math.cos(yaw_off / 2), 0, 0, math.sin(yaw_off / 2)])
    def qmul(a_, b_):
        return np.array([a_[0]*b_[0]-a_[1]*b_[1]-a_[2]*b_[2]-a_[3]*b_[3], a_[0]*b_[1]+a_[1]*b_[0]+a_[2]*b_[3]-a_[3]*b_[2],
                         a_[0]*b_[2]-a_[1]*b_[3]+a_[2]*b_[0]+a_[3]*b_[1], a_[0]*b_[3]+a_[1]*b_[2]-a_[2]*b_[1]+a_[3]*b_[0]])

    W, H = a.width, a.height
    rend = m.Renderer(model, height=H, width=W)
    def cam():
        k = m.MjvCamera(); k.type = m.mjtCamera.mjCAMERA_TRACKING; k.trackbodyid = pelvis
        k.distance = 2.7; k.azimuth = a.azimuth; k.elevation = -8.0; k.lookat[:] = [0, 0, 0.1]; return k
    cam_p, cam_r = cam(), cam()
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        Image = None
    import imageio_ffmpeg as ff
    stream = ff.write_frames(a.out, (2 * W, H + 34), fps=40 // a.stride, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
                             macro_block_size=2, ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])
    stream.send(None)
    snaps = {int(x) for x in a.snap.split(",") if x}
    previous = np.zeros(23, dtype=np.float32); stop = "reached the end of the clip"; errs = []
    n = len(sub["joints"])
    for k in range(n):
        if sc.get("push", 0) > 0 and k % 100 == 10:
            ang = push_rng.uniform(0, 2 * math.pi); data.qvel[:2] += sc["push"] * np.asarray([math.cos(ang), math.sin(ang)])
        obs = R.observation(data, qi, vi, rand, sc["noise_rad"], previous, tick0 + k, ref["round"])
        previous = infer(obs); action = R.targets(c, previous)
        for _ in range(c["physics_hz"] // c["control_hz"]):
            data.ctrl[:] = kp * (action - data.qpos[qi]) - kd * data.qvel[vi]; m.mj_step(model, data)
        t = tick0 + k
        err = math.degrees(float(np.mean(np.abs(data.qpos[qi] - np.asarray(sub["joints"][k]))))); errs.append(err)
        fell = (not np.isfinite(data.qpos).all()) or data.qpos[2] < 0.42 or data.xmat[torso, 8] < 0.45
        if k % a.stride == 0 or fell:
            rend.update_scene(data, camera=cam_p); left = rend.render().copy()
            dref.qpos[:3] = ref_pos[t]; dref.qpos[3:7] = qmul(qz, ref_quat[t]); dref.qpos[qi] = ref["joints"][t]; m.mj_forward(model, dref)
            rend.update_scene(dref, camera=cam_r); right = rend.render().copy()
            frame = np.zeros((H + 34, 2 * W, 3), np.uint8); frame[34:, :W] = left; frame[34:, W:] = right
            if Image is not None:
                im = Image.fromarray(frame); d = ImageDraw.Draw(im)
                d.text((8, 10), f"POLICY   {a.env}   tick {t}   t={t / 40:5.1f}s   joint err {err:4.1f} deg" + ("   FELL" if fell else ""), fill=(255, 90, 90) if fell else (120, 230, 150))
                d.text((W + 8, 10), "REFERENCE pose (reference-R1.json)", fill=(150, 190, 255))
                frame = np.asarray(im)
            stream.send(np.ascontiguousarray(frame).tobytes())
            if Image is not None and (t in snaps or fell):
                Image.fromarray(frame).save(str(Path(a.out).with_suffix("")) + f"_tick{t}.png")
        if fell:
            stop = f"LOST BALANCE at tick {t} ({t / 40:.1f} s)"; break
    stream.close()
    print(f"wrote {a.out}   env={a.env} start={a.start}   {stop}   mean joint error {np.mean(errs):.1f} deg over {len(errs)} ticks")


if __name__ == "__main__":
    main()
