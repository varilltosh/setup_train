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


def synth_root(q, up, stance, fk, official=None):
    """Pelvis orientation for every frame. base_up fixes the pelvis z axis in the world but NOT the heading about it; the wrong heading
    tilts the body the wrong way relative to the legs (a stance foot then hangs several cm above the floor). Heading psi (about the pelvis z)
    is solved per frame so that both stance feet sit on the floor equally; when it is unconstrained (one-foot frames) it is held from the
    previous frame. `official` = {tick: wxyz} (the three pose-start root quaternions) is only used to report the error."""
    import mujoco
    T = len(q); Rup = tilt_rotation(up)
    names = [mujoco.mj_id2name(fk.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in fk.foot_geoms]
    left = np.array(["left" in n for n in names]); right = ~left
    grid = np.linspace(0, 2 * np.pi, 120, endpoint=False)

    def gaps(t, psi):
        rot = Rup[t] * R.from_euler("z", psi)
        fk.set_state([0, 0, 0.8], rot.as_quat()[[3, 0, 1, 2]], q[t])
        fz = fk.foot_points_z()
        return fz[left].min(), fz[right].min(), rot

    # Heading about the vertical is NOT in the data, except at the 3 pose starts (official quaternions: ~114, 104, 113 deg). The dancer does not
    # spin in between, so the world heading target is those official headings interpolated (held constant before the first / after the last).
    # psi (rotation about the pelvis z axis) is then the one DOF left: where the feet pin it down (both stance feet, heights not equal for every psi)
    # take the planted-feet solution closest to the target heading; everywhere else take exactly the target heading.
    def heading(rot):
        f = rot.apply([1.0, 0.0, 0.0]); return np.arctan2(f[..., 1], f[..., 0])
    cd = lambda a_, b_: np.abs((a_ - b_ + np.pi) % (2 * np.pi) - np.pi)
    official = official or {}
    otick = sorted(official)
    ohead = [float(heading(R.from_quat(np.array(official[t])[[1, 2, 3, 0]]))) for t in otick]
    h_tgt = (np.interp(np.arange(T), otick, np.unwrap(ohead)) if otick else np.zeros(T))
    dense = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    psi_all = np.zeros(T)
    for t in range(T):
        if t in official:
            psi_all[t] = float((Rup[t].inv() * R.from_quat(np.array(official[t])[[1, 2, 3, 0]])).as_rotvec()[2]); continue
        cand = None
        if stance[t].all():
            g = np.array([abs(np.subtract(*gaps(t, p_)[:2])) for p_ in grid])
            if (g < 0.01).mean() <= 0.4:             # the feet pin psi down (a few discrete solutions)
                loc = [i for i in range(len(grid)) if g[i] <= g[i - 1] and g[i] <= g[(i + 1) % len(grid)]]
                cand = []
                for i in loc:
                    fine = grid[i] + np.linspace(-0.06, 0.06, 25)
                    gf = np.array([abs(np.subtract(*gaps(t, p_)[:2])) for p_ in fine]); j = int(np.argmin(gf))
                    if gf[j] < 0.01: cand.append(float(fine[j]))
        if not cand:
            cand = list(dense)
        hs = heading(Rup[t] * R.from_euler("z", np.array(cand)))
        psi_all[t] = float(np.array(cand)[int(np.argmin(cd(hs, h_tgt[t])))])
    out, info = [], []
    for t in range(T):
        gl, gr, rot = gaps(t, float(psi_all[t]))
        out.append(rot); info.append(abs(gl - gr))
    rots = R.concatenate(out)
    rep = {"stance_feet_height_mismatch_cm_max": float(100 * max(i for i, s_ in zip(info, stance) if s_.all()))}
    if official:
        rep["angle_to_official_root_deg_at_pose_starts"] = {t: round(float(np.degrees((rots[t].inv() * R.from_quat(np.array(w)[[1, 2, 3, 0]])).magnitude())), 2) for t, w in official.items()}
    return rots, rep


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

    fk = get_fk()
    official = {p["tick"]: p["qpos"][3:7] for p in ref["pose_starts"]}
    rot, rep = synth_root(q, up, stance, fk, official)
    print("root synthesis:", rep)
    quat_wxyz = rot.as_quat()[:, [3, 0, 1, 2]]
    import mujoco
    fk_names = [mujoco.mj_id2name(fk.model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in fk.foot_geoms]
    z = np.zeros(T)
    for t in range(T):
        fk.set_state([0, 0, 0.8], quat_wxyz[t], q[t])
        fz = fk.foot_points_z()
        lowest = fz.min()
        if stance[t].any() and not stance[t].all():       # one-foot frame: the loaded foot touches the floor, the other is allowed to hang
            names_ = [fk_names[i] for i in range(len(fz))]
            side = "left" if stance[t][0] else "right"
            lowest = min(v for v, n_ in zip(fz, names_) if side in n_)
        z[t] = 0.8 - (lowest - 0.002)                      # root height that puts the stance foot at +2 mm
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
