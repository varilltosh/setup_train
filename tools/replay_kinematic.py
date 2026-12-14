#!/usr/bin/env python3
"""Render a processed motion CSV (root xyz, quat xyzw, 23 joints, 50 Hz) to MP4 — qpos set directly, no physics.
  python tools/replay_kinematic.py motions/processed/NAME.csv [--out NAME.mp4] [--stride 2] [--max-seconds 20]
"""
import argparse, sys
from pathlib import Path

import imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.robot_fk import get_fk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--out"); ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-seconds", type=float, default=0); ap.add_argument("--fps", type=float, default=50)
    ap.add_argument("--size", type=int, nargs=2, default=[480, 640])
    a = ap.parse_args()
    arr = np.loadtxt(a.csv, delimiter=",")
    if a.max_seconds: arr = arr[: int(a.max_seconds * a.fps)]
    fk = get_fk(); m, d = fk.model, fk.data
    m.vis.global_.offheight, m.vis.global_.offwidth = a.size
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 3.0, -10, 140
    r = mujoco.Renderer(m, *a.size)
    frames = []
    for t in range(0, len(arr), a.stride):
        fk.set_state(arr[t, :3], arr[t, [6, 3, 4, 5]], arr[t, 7:])
        cam.lookat[:] = [arr[t, 0], arr[t, 1], 0.8]
        r.update_scene(d, cam); frames.append(r.render().copy())
    out = a.out or str(Path(a.csv).with_suffix(".mp4"))
    imageio.mimsave(out, frames, fps=a.fps / a.stride, macro_block_size=1)
    print("wrote", out, len(frames), "frames")


if __name__ == "__main__":
    main()
