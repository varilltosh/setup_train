#!/usr/bin/env python3
"""Show the CORRECT committee reference (what the evaluator scores against), front + side view, in the committee's own MuJoCo model.
  kit/.venv/bin/python tools/show_committee_pose.py [--out committee_pose.mp4] [--sheet committee_pose_sheet.png]
Joints = reference-R1.json (exact). Root = official at ticks 256/448/640 and tick 0 (interface.json reset); elsewhere synthesised so stance feet stand on the floor."""
import argparse, json, os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]; KIT = ROOT / "kit"; sys.path.insert(0, str(KIT))
import numpy as np, mujoco as m
import runner as R
from PIL import Image, ImageDraw
import imageio_ffmpeg as ff
ap = argparse.ArgumentParser()
ap.add_argument("--motion", default=str(ROOT / "motions/processed/ref_R1v2.npz")); ap.add_argument("--out", default="committee_pose.mp4")
ap.add_argument("--sheet", default="committee_pose_sheet.png"); ap.add_argument("--stride", type=int, default=2)
a = ap.parse_args()
ref = R.read(KIT / "reference-R1.json"); sc = R.read(KIT / "practice.json")["scenarios"][0]
model = R.scene(R.ASSETS / "g1_23dof.xml", sc); d = m.MjData(model)
qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]; pelvis = int(model.jnt_bodyid[0])
floor = m.mj_name2id(model, m.mjtObj.mjOBJ_GEOM, "pilot_floor")
feet = [m.mj_name2id(model, m.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link") for s in ("left", "right")]
fg = [g for g in range(model.ngeom) if model.geom_bodyid[g] in feet and model.geom_contype[g] + model.geom_conaffinity[g] > 0]
st = np.array(ref["stance"], bool); T = len(st); ft = np.zeros(6)
mo = np.load(a.motion); pos, quat = mo["body_pos_w"][:, 0], mo["body_quat_w"][:, 0]
official = {p["tick"]: p for p in ref["pose_starts"]}; ds, de = ref["dance_ticks"]
W, H, BAR = 460, 440, 58
rend = m.Renderer(model, height=H, width=W)
def cam(az):
    c = m.MjvCamera(); c.type = m.mjtCamera.mjCAMERA_TRACKING; c.trackbodyid = pelvis; c.distance = 2.7; c.azimuth = az; c.elevation = -6; c.lookat[:] = [0, 0, 0.1]; return c
cams = [cam(294), cam(204)]            # front view, side view (the dancer faces ~114 deg in the world)
def pose(t):
    d.qpos[:3] = pos[t]; d.qpos[3:7] = quat[t]; d.qpos[qi] = ref["joints"][t]; m.mj_forward(model, d)
def draw(t, views=(0, 1)):
    pose(t); gap = [100 * min(m.mj_geomDistance(model, d, g, floor, 1.0, ft) for g in fg if model.geom_bodyid[g] == b) for b in feet]
    fr = np.zeros((H + BAR, W * len(views), 3), np.uint8)
    for k, v in enumerate(views):
        rend.update_scene(d, camera=cams[v]); fr[BAR:, k * W:(k + 1) * W] = rend.render()
    im = Image.fromarray(fr); dr = ImageDraw.Draw(im)
    phase = "intro (walk-in)" if t < ds else ("DANCE" if t < de else "outro (walk-out)")
    tag = "  <- OFFICIAL committee pose start" if t in official else ("  <- OFFICIAL reset pose (interface.json)" if t == 0 else "")
    dr.text((8, 6), f"committee reference R1   tick {t}/{T-1}   {t/40:5.1f}s   {phase}{tag}", fill=(255, 255, 255))
    for i, name in enumerate(("LEFT foot", "RIGHT foot")):
        on = st[t, i]; x = 8 + i * 225
        dr.rectangle([x, 24, x + 14, 38], fill=(70, 200, 110) if on else (200, 70, 70))
        dr.text((x + 20, 25), f"{name}: " + ("ON ground" if on else "lifted") + f" (now {gap[i]:.1f} cm)", fill=(235, 235, 235))
    dr.text((8, 42), "front view" + " " * 58 + ("side view" if len(views) > 1 else ""), fill=(160, 170, 190))
    return im, gap
stream = ff.write_frames(a.out, (2 * W, H + BAR), fps=40 // a.stride, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=2, ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])
stream.send(None); worst = 0.0
for t in range(0, T, a.stride):
    im, gap = draw(t); worst = max(worst, max(g for g, s in zip(gap, st[t]) if s) if st[t].any() else 0)
    stream.send(np.ascontiguousarray(np.asarray(im)).tobytes())
stream.close(); print("wrote", a.out, f"| highest stance foot over the clip (frames shown): {worst:.2f} cm")
# contact sheet: 4 official starts + dance highlights, front view only
ticks = [0, 80, 160, 256, 352, 448, 528, 640, 736, 820]; cols = 5; w2 = W; sheet = Image.new("RGB", (cols * w2, 2 * (H + BAR)))
for i, t in enumerate(ticks):
    im, _ = draw(t, views=(0,)); sheet.paste(im, ((i % cols) * w2, (i // cols) * (H + BAR)))
sheet.save(a.sheet); print("wrote", a.sheet)
