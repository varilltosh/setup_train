#!/usr/bin/env python3
"""Reference pose preview in the committee's MuJoCo model (run with kit/.venv/bin/python): two root versions side by side.
  kit/.venv/bin/python tools/view_ref.py --left motions/processed/ref_R1.npz --right motions/processed/ref_R1v2.npz --out ref_compare.mp4 [--snap 256,448]
Joints are always the official reference-R1.json; only the (synthesised) pelvis pose differs. Text shows the height of the stance feet above the floor."""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]; KIT = ROOT / "kit"; sys.path.insert(0, str(KIT))
import numpy as np, mujoco as m
import runner as R
from PIL import Image, ImageDraw
import imageio_ffmpeg as ff

ap = argparse.ArgumentParser()
ap.add_argument("--left", required=True); ap.add_argument("--right", required=True); ap.add_argument("--out", default="ref_compare.mp4")
ap.add_argument("--snap", default=""); ap.add_argument("--stride", type=int, default=2); ap.add_argument("--azimuth", type=float, default=135)
ap.add_argument("--ll", default="OLD root (floating)"); ap.add_argument("--rl", default="NEW root (feet on floor)")
a = ap.parse_args()
ref = R.read(KIT / "reference-R1.json"); sc = R.read(KIT / "practice.json")["scenarios"][0]
model = R.scene(R.ASSETS / "g1_23dof.xml", sc); d = m.MjData(model)
qi = model.jnt_qposadr[model.actuator_trnid[:, 0]]; pelvis = int(model.jnt_bodyid[0])
floor = m.mj_name2id(model, m.mjtObj.mjOBJ_GEOM, "pilot_floor")
feet = [b for b in range(model.nbody) if m.mj_id2name(model, m.mjtObj.mjOBJ_BODY, b) in ("left_ankle_roll_link", "right_ankle_roll_link")]
fg = [g for g in range(model.ngeom) if model.geom_bodyid[g] in feet and model.geom_contype[g] + model.geom_conaffinity[g] > 0]
st = np.array(ref["stance"], bool); ft = np.zeros(6)
mots = [np.load(a.left), np.load(a.right)]
W, H = 520, 420; rend = m.Renderer(model, height=H, width=W)
cam = m.MjvCamera(); cam.type = m.mjtCamera.mjCAMERA_TRACKING; cam.trackbodyid = pelvis; cam.distance = 2.7; cam.azimuth = a.azimuth; cam.elevation = -8; cam.lookat[:] = [0, 0, 0.1]
snaps = {int(x) for x in a.snap.split(",") if x}
stream = ff.write_frames(a.out, (2 * W, H + 34), fps=40 // a.stride, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=2, ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])
stream.send(None)
for t in range(len(st)):
    if t % a.stride and t not in snaps: continue
    frame = np.zeros((H + 34, 2 * W, 3), np.uint8); labels = []
    for k, mo in enumerate(mots):
        d.qpos[:3] = mo["body_pos_w"][t, 0]; d.qpos[3:7] = mo["body_quat_w"][t, 0]; d.qpos[qi] = ref["joints"][t]; m.mj_forward(model, d)
        gap = [100 * min(m.mj_geomDistance(model, d, g, floor, 1.0, ft) for g in fg if model.geom_bodyid[g] == b) for b in feet]
        bad = [f"{g:.1f}" for g, s in zip(gap, st[t]) if s and g > 1.0]
        rend.update_scene(d, camera=cam); frame[34:, k * W:(k + 1) * W] = rend.render()
        labels.append(f"stance foot in the air: {', '.join(bad)} cm" if bad else "stance feet on the floor")
    im = Image.fromarray(frame); dr = ImageDraw.Draw(im)
    for k, name in enumerate((a.ll, a.rl)):
        dr.text((k * W + 8, 6), f"{name}   tick {t} ({t / 40:.1f}s)", fill=(255, 255, 255))
        dr.text((k * W + 8, 19), labels[k], fill=(255, 110, 110) if "air" in labels[k] else (120, 230, 150))
    frame = np.asarray(im); stream.send(np.ascontiguousarray(frame).tobytes())
    if t in snaps: im.save(str(Path(a.out).with_suffix("")) + f"_tick{t}.png")
stream.close(); print("wrote", a.out)
