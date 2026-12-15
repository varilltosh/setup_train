#!/usr/bin/env python3
"""Official committee reference (reference-R1.json / reference-R2.json) -> training motion, UNALTERED.

  python tools/make_ref_motion.py /path/to/reference-R1.json [--name ref_R1]

Outputs in motions/processed/:
  NAME.npz       mjlab motion at the evaluator's own 40 Hz grid: frame k == evaluator tick k (no resampling,
                 no low-pass filter, no padding, no joint clipping). joint_pos == the json `joints` exactly.
  NAME.ref.npz   joints (T,23), base_up (T,3), stance (T,2), pose_ticks, period, fps  -> used by the rewards.
The json has NO root pose. The root is synthesised only so the body-pose rewards/critic have something to look at:
upright-tilted by `base_up` (yaw 0), x/y = 0, height so the lowest foot point touches the floor each frame.
The policy never sees it (actor = 80 committee inputs).
"""
import argparse, json, shutil, subprocess, sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def tilt_rotation(up):
    """Minimal rotation taking +z to the unit vector `up` (no yaw)."""
    up = np.asarray(up, float); up = up / np.linalg.norm(up, axis=1, keepdims=True)
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(np.tile(z, (len(up), 1)), up)
    s = np.linalg.norm(axis, axis=1)
    ang = np.arctan2(s, up @ z)
    axis = np.where(s[:, None] > 1e-9, axis / np.maximum(s[:, None], 1e-9), np.array([1.0, 0.0, 0.0]))
    return R.from_rotvec(axis * ang[:, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference"); ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "motions" / "processed"))
    a = ap.parse_args()
    ref = json.load(open(a.reference))
    name = a.name or f"ref_{ref['round']}"
    from tools.robot_fk import JOINT_NAMES_23, get_fk
    assert list(ref["joint_order"]) == JOINT_NAMES_23, "reference joint order != training joint order"
    assert ref["fps"] == 40
    q = np.asarray(ref["joints"], float); up = np.asarray(ref["base_up"], float); stance = np.asarray(ref["stance"], bool)
    T = len(q)
    assert q.shape == (T, 23) and up.shape == (T, 3) and stance.shape == (T, 2)

    rot = tilt_rotation(up)
    quat_wxyz = rot.as_quat()[:, [3, 0, 1, 2]]
    fk = get_fk()
    z = np.zeros(T)
    for t in range(T):
        fk.set_state([0, 0, 0.8], quat_wxyz[t], q[t])
        z[t] = 0.8 - (fk.foot_points_z().min() - 0.002)       # root height that puts the lowest foot point at +2 mm
    root = np.column_stack([np.zeros(T), np.zeros(T), z])
    csv = np.hstack([root, rot.as_quat(), q])             # root xyz, quat xyzw, 23 joints
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"{name}.csv"
    np.savetxt(csv_path, csv, delimiter=",", fmt="%.8f")

    ur = ROOT / "third_party" / "unitree_rl_mjlab"
    cmd = [sys.executable, str(ur / "scripts" / "csv_to_npz.py"), "--robot", "g1_23dof", "--input-file", str(csv_path),
           "--output-name", name, "--input-fps", "40", "--output-fps", "40"]
    print("running repo converter csv_to_npz at 40 Hz (GPU)", flush=True)
    r = subprocess.run(cmd, cwd=ur, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("csv_to_npz failed:\n" + r.stdout[-1500:] + r.stderr[-2500:])
    produced = ur / "src" / "assets" / "motions" / "g1_23dof" / f"{name}.npz"
    shutil.copy(produced, outdir / f"{name}.npz")

    m = dict(np.load(outdir / f"{name}.npz"))
    if m["joint_pos"].shape[0] == T - 1:          # csv_to_npz drops the last interpolation frame: restore it so frame k == tick k
        for k, v in m.items():
            if k != "fps" and v.ndim >= 1 and v.shape[0] == T - 1:
                m[k] = np.concatenate([v, v[-1:]], axis=0)
        m["joint_pos"][-1] = q[-1]
        np.savez(outdir / f"{name}.npz", **m)
    assert m["joint_pos"].shape == (T, 23), f"converter changed the frame count: {m['joint_pos'].shape}"
    err = np.abs(m["joint_pos"] - q).max()
    assert err < 1e-5, f"converter altered joint angles (max diff {err})"
    np.savez(outdir / f"{name}.ref.npz", joints=q.astype(np.float32), base_up=up.astype(np.float32), stance=stance,
             pose_ticks=np.array([p["tick"] for p in ref["pose_starts"]]), period=T, fps=40)
    print(f"OK {outdir / (name + '.npz')}  frames={T}  fps={int(m['fps'])}  joint diff vs json = {err:.2e}")
    print(f"   ref arrays: {outdir / (name + '.ref.npz')}")


if __name__ == "__main__":
    main()
