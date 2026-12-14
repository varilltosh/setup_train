#!/usr/bin/env python3
"""Committee pose file (CSV/NPZ/PKL) -> clean 50 Hz motion + NPZ for the mjlab tracking task.

  python tools/load_motion.py INPUT --name NAME [--fps F] [--quat-order auto|xyzw|wxyz]
         [--cutoff 7] [--pad-start 1.0] [--pad-end 1.0] [--no-npz] [--outdir motions/processed]

Outputs in OUTDIR: NAME.csv (root xyz, quat xyzw, 23 joints @50Hz; same layout as the repo's csv_to_npz),
NAME.npz (via the repo's own converter, i.e. identical FK), NAME.report.json.
"""
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R, Slerp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.motion_io import FPS_CANDIDATES, read_any, to_23  # noqa: E402
from tools.robot_fk import JOINT_NAMES_23, get_fk  # noqa: E402

OUT_FPS = 50.0
JOINT_MARGIN = 0.02


# ---------------------------------------------------------------- quaternions
def normalize(q):
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def to_rot(q, order):
    q = normalize(np.asarray(q, float))
    return R.from_quat(q if order == "xyzw" else q[:, [1, 2, 3, 0]])


def ang_speed(rot, fps):
    rel = rot[:-1].inv() * rot[1:]
    return rel.magnitude() * fps


def detect_quat_order(q, fps):
    """Pick xyzw/wxyz. NOTE: frame-to-frame angular speed is invariant under component
    permutation (|q1.q2| is unchanged), so it cannot discriminate. The robot stays roughly
    upright for the whole clip, so the mean z-axis tilt over ALL frames is the signal."""
    res = {}
    for order in ("xyzw", "wxyz"):
        rot = to_rot(q, order)
        up = rot.apply([0, 0, 1])[:, 2]
        res[order] = dict(upright0=float(up[0]), mean_tilt_deg=float(np.degrees(np.arccos(np.clip(up, -1, 1))).mean()),
                          score=float(np.mean(1 - up)))
    pick = min(res, key=lambda k: res[k]["score"])
    ambiguous = abs(res["xyzw"]["score"] - res["wxyz"]["score"]) < 1e-3
    if ambiguous:
        pick = "xyzw"
    return pick, res, ambiguous


def hemisphere(q):
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


# ---------------------------------------------------------------- fps / resample
def infer_fps(joints, root_pos):
    stats = {}
    plaus = []
    for f in FPS_CANDIDATES:
        jv = np.abs(np.diff(joints, axis=0)) * f
        pv = np.linalg.norm(np.diff(root_pos, axis=0), axis=1) * f if root_pos is not None else np.zeros(1)
        jp, pp = float(np.percentile(jv, 99)), float(np.percentile(pv, 99))
        ok = jp < 15 and pp < 4
        stats[f] = dict(joint_vel_p99=jp, root_speed_p99=pp, plausible=ok)
        if ok:
            plaus.append(f)
    # speed = diff * fps, so a too-HIGH guess inflates speeds and fails the check; a too-low guess
    # still looks plausible. The true fps is therefore the LARGEST plausible candidate (inherently
    # ambiguous for very slow motion -> always confirm).
    pick = max(plaus) if plaus else min(FPS_CANDIDATES)
    return pick, stats


def resample(t_in, arr, t_out):
    return np.stack([np.interp(t_out, t_in, arr[:, i]) for i in range(arr.shape[1])], axis=1)


def resample_rot(t_in, rot, t_out):
    return Slerp(t_in, rot)(t_out)


# ---------------------------------------------------------------- smoothing
def lowpass(x, cutoff, fs, order=4):
    if cutoff is None or cutoff <= 0 or cutoff >= fs / 2 or len(x) < 3 * (order + 1) * 2:
        return x
    b, a = butter(order, cutoff / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def smooth_rot(rot, cutoff, fs):
    """Filter the cumulative rotation-vector increments (no wrap problems), recompose."""
    if cutoff is None or cutoff <= 0 or len(rot) < 30:
        return rot
    inc = (rot[:-1].inv() * rot[1:]).as_rotvec()
    cum = np.vstack([np.zeros(3), np.cumsum(inc, axis=0)])
    cum_f = lowpass(cum, cutoff, fs)
    inc_f = np.diff(cum_f, axis=0)
    out = [rot[0]]
    for v in inc_f:
        out.append(out[-1] * R.from_rotvec(v))
    return R.concatenate(out)


# ---------------------------------------------------------------- FK based analysis
def fk_pass(fk, root_pos, rot, q):
    T = len(q)
    foot_lo = np.zeros((T, 2)); com = np.zeros((T, 3)); foot_xy = []
    quat_wxyz = rot.as_quat()[:, [3, 0, 1, 2]]
    left = [i for i, g in enumerate(fk.foot_geoms) if "left" in _gname(fk, g)]
    right = [i for i, g in enumerate(fk.foot_geoms) if "right" in _gname(fk, g)]
    pts = np.zeros((T, len(fk.foot_geoms), 3))
    for t in range(T):
        fk.set_state(root_pos[t], quat_wxyz[t], q[t])
        z = fk.foot_points_z()
        foot_lo[t] = (z[left].min(), z[right].min())
        com[t] = fk.com()
        pts[t] = fk.data.geom_xpos[fk.foot_geoms]
        pts[t, :, 2] = z
    return foot_lo, com, pts, left, right


def _gname(fk, g):
    import mujoco
    return mujoco.mj_id2name(fk.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""


def self_collision_frames(fk, root_pos, rot, q):
    import mujoco
    m, d = fk.model, fk.data
    quat_wxyz = rot.as_quat()[:, [3, 0, 1, 2]]
    bad = []
    for t in range(len(q)):
        d.qpos[:3] = root_pos[t]; d.qpos[3:7] = quat_wxyz[t]; d.qpos[fk.qadr] = q[t]
        mujoco.mj_forward(m, d)
        for c in range(d.ncon):
            con = d.contact[c]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) or ""
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) or ""
            if "terrain" in (n1, n2) or "world" in (n1, n2) or b1 == 0 or b2 == 0:
                continue
            if con.dist < -0.003:
                bad.append(t); break
    return bad


def com_outside_support(com, pts, ground, fs, margin=0.0):
    from scipy.spatial import ConvexHull
    T = len(com); out = np.zeros(T, bool); flight = np.zeros(T, bool); sparse = np.zeros(T, bool)
    for t in range(T):
        contact = pts[t, :, 2] < ground + 0.02
        P = pts[t, contact, :2]
        if len(P) == 0:
            flight[t] = True; continue           # no foot point within 2 cm of the ground: real flight phase
        if len(P) < 3:
            sparse[t] = True; continue           # tilted/one-edge stance: too few points for a support polygon, CoM check skipped
        try:
            h = ConvexHull(P)
        except Exception:
            continue
        out[t] = np.any(h.equations[:, :2] @ com[t, :2] + h.equations[:, 2] > margin)
    segs, start = [], None
    for t in range(T + 1):
        v = out[t] if t < T else False
        if v and start is None: start = t
        if not v and start is not None:
            if (t - start) / fs > 0.2: segs.append((start / fs, t / fs))
            start = None
    return segs, int(flight.sum()), int(sparse.sum())


# ---------------------------------------------------------------- main pipeline
def process(path, name, fps=None, quat_order="auto", cutoff=7.0, pad_start=1.0, pad_end=1.0,
            fk=None, log=print, ground_mode="percentile"):
    _t0 = time.time()
    _step = lambda msg: log(f"  [{time.time() - _t0:5.1f}s] {msg}")
    _step("building robot model (first call imports mjlab, can take 10-30 s)")
    fk = fk or get_fk()
    _step("model ready")
    rep = dict(input=str(path), name=name, warnings=[])
    raw = read_any(path)
    for n in raw.notes: log("  [detect]", n)
    q = to_23(raw)
    for n in raw.notes[len(raw.notes):]: pass
    rep["detected"] = raw.notes
    T0 = len(q)

    # fps
    if raw.fps:
        src_fps, how = float(raw.fps), "file"
    elif fps:
        src_fps, how = float(fps), "--fps"
    else:
        src_fps, fstats = infer_fps(q, raw.root_pos)
        how = "inferred"; rep["fps_candidates"] = fstats
        rep["warnings"].append(f"fps not in file; inferred {src_fps} (plausibility). CONFIRM at briefing.")
    if raw.fps and fps and abs(raw.fps - fps) > 1e-6:
        rep["warnings"].append(f"file fps {raw.fps} != --fps {fps}; using --fps override")
        src_fps, how = float(fps), "--fps override"
    rep["fps_in"], rep["fps_source"] = src_fps, how
    log(f"  [fps] {src_fps} ({how}), {T0} frames = {T0 / src_fps:.2f} s")

    t_in = np.arange(T0) / src_fps
    t_out = np.arange(0, t_in[-1] + 1e-9, 1.0 / OUT_FPS)

    # root
    if raw.root_pos is None or raw.root_quat is None:
        rep["warnings"].append("no root pose in file: root synthesized (upright, origin xy, height from foot FK). Check this is intended.")
        root_pos = np.tile([0.0, 0.0, fk.default_root_z], (T0, 1)); rot = R.from_quat(np.tile([0, 0, 0, 1.0], (T0, 1)))
        has_root = False
        rep["quat_order"] = "n/a"
    else:
        has_root = True
        if quat_order == "auto":
            qo, qres, amb = detect_quat_order(raw.root_quat, src_fps)
            rep["quat_order"], rep["quat_detect"] = qo, qres
            log(f"  [quat] auto -> {qo}  {json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in qres.items()})}")
            if amb: rep["warnings"].append("quaternion order ambiguous (static root?); assumed xyzw")
        else:
            qo = quat_order; rep["quat_order"] = qo
        root_pos = raw.root_pos
        rot = to_rot(hemisphere(normalize(raw.root_quat)), qo)

    # resample to 50 Hz
    q = resample(t_in, q, t_out); root_pos = resample(t_in, root_pos, t_out)
    rot = resample_rot(t_in, rot, t_out) if len(t_out) > 1 else rot[:1]

    # clip -> smooth -> clip
    lo, hi = fk.jnt_range[:, 0] + JOINT_MARGIN, fk.jnt_range[:, 1] - JOINT_MARGIN
    def clip_log(x, tag):
        c = (x < lo) | (x > hi)
        d = {JOINT_NAMES_23[j]: int(c[:, j].sum()) for j in range(23) if c[:, j].any()}
        if d: log(f"  [clip:{tag}] frames clipped per joint: {d}")
        return np.clip(x, lo, hi), d
    q, clip_report = clip_log(q, "raw")
    rep["clipped_frames_per_joint"] = clip_report
    q = lowpass(q, cutoff, OUT_FPS); root_pos = lowpass(root_pos, cutoff, OUT_FPS) if has_root else root_pos
    rot = smooth_rot(rot, cutoff, OUT_FPS) if has_root else rot
    q, _ = clip_log(q, "post-smooth")

    _step(f"resampled/smoothed {len(q)} frames; ground fix: forward kinematics on every frame (CPU)")
    # ground fix (FK)
    foot_lo, com, pts, left, right = fk_pass(fk, root_pos, rot, q)
    h = foot_lo.min(1)
    ground = float(np.percentile(h, 2))
    if not has_root or ground_mode == "per_frame":
        root_pos[:, 2] += (0.002 - h)       # per-frame: lowest foot sits at +2 mm (removes real jumps/flight phases!)
        root_pos[:, 2] = lowpass(root_pos[:, 2:3], cutoff, OUT_FPS)[:, 0]
    else:
        root_pos[:, 2] -= (ground - 0.002)
    foot_lo, com, pts, left, right = fk_pass(fk, root_pos, rot, q)
    h = foot_lo.min(1); ground = 0.002 if has_root else float(np.percentile(h, 2))
    if h.max() - h.min() > 0.15 and has_root:
        pass
    med = float(np.median(h))
    rep["ground"] = dict(mode="per_frame" if (not has_root or ground_mode == "per_frame") else "percentile",
                         median_lowest_foot_m=med, fraction_frames_lowest_foot_within_2cm=float((h < 0.022).mean()), shift_applied=True, lowest_foot_min=float(h.min()), p2=float(np.percentile(h, 2)),
                         max_foot_height=float(h.max()))
    # foot skate (reported only; correcting it needs IK which we deliberately do not do)
    skate = {}
    for side, idx in (("left", left), ("right", right)):
        zf = foot_lo[:, 0 if side == "left" else 1]
        c = (zf[1:] < 0.012) & (zf[:-1] < 0.012)
        xy = pts[:, idx, :2].mean(1)
        v = np.linalg.norm(np.diff(xy, axis=0), axis=1) * OUT_FPS
        skate[side] = dict(contact_frames=int(c.sum()), mean_slide_mps=float(v[c].mean()) if c.any() else 0.0,
                           p95_slide_mps=float(np.percentile(v[c], 95)) if c.any() else 0.0)
    rep["foot_skate"] = skate

    _step("feasibility: joint velocities, center-of-mass support, self-collision (CPU, slowest part)")
    # feasibility
    from src.assets.robots.unitree_g1 import g1_23dof_constants as C
    vlim = np.array([C.ACTUATOR_7520_22.velocity_limit if ("hip_roll" in n or "knee" in n) else
                     C.ACTUATOR_7520_14.velocity_limit if ("hip_pitch" in n or "hip_yaw" in n or "waist" in n) else
                     C.ACTUATOR_5020.velocity_limit for n in JOINT_NAMES_23])
    jv = np.gradient(q, 1 / OUT_FPS, axis=0)
    over = {JOINT_NAMES_23[j]: dict(max=float(np.abs(jv[:, j]).max()), limit=float(vlim[j]),
                                    frames_over=int((np.abs(jv[:, j]) > vlim[j]).sum()))
            for j in range(23) if (np.abs(jv[:, j]) > vlim[j]).any()}
    segs, nflight, nsparse = com_outside_support(com, pts, 0.002, OUT_FPS)
    sc = self_collision_frames(fk, root_pos, rot, q)
    pv = np.linalg.norm(np.gradient(root_pos, 1 / OUT_FPS, axis=0), axis=1)
    rep["feasibility"] = dict(joint_vel_over_limit=over, max_joint_vel=float(np.abs(jv).max()),
                              max_root_speed=float(pv.max()), com_outside_support_segments_s=segs,
                              flight_frames=nflight, frames_without_support_polygon=nsparse, self_collision_frames=len(sc),
                              self_collision_frame_idx_head=sc[:20])
    if has_root and ground_mode != "per_frame" and med > 0.03:
        rep["warnings"].append(f"FLOATING: after the ground fix the lowest foot is {med * 100:.1f} cm above the floor in the median frame "
                               f"(within 2 cm in only {100 * float((h < 0.022).mean()):.0f}% of frames). The root height in the file does not match this robot's legs. "
                               "If the feet should stay on the ground, re-run with --ground per_frame (puts the lowest foot on the floor every frame; also removes real jumps).")
    if over: rep["warnings"].append(f"joint velocity above actuator limit: {list(over)}")
    if segs: rep["warnings"].append(f"CoM outside support > 0.2 s in {len(segs)} segment(s): {segs[:5]}")
    if sc: rep["warnings"].append(f"{len(sc)} frames with self-collision penetration")

    _step("feasibility done; adding start/end padding")
    # padding
    z_stand = fk.default_root_z
    fk.set_state([0, 0, z_stand], [1, 0, 0, 0], fk.default_joint_pos)
    z_stand -= (fk.foot_points_z().min() - 0.002)
    yaw0 = rot[0].as_euler("ZYX")[0]
    nb, ne = int(round(pad_start * OUT_FPS)), int(round(pad_end * OUT_FPS))
    if nb > 0:
        s = np.linspace(0, 1, nb, endpoint=False); s = (s * s * (3 - 2 * s))[:, None]
        q0 = fk.default_joint_pos[None]
        rp0 = np.array([root_pos[0, 0], root_pos[0, 1], z_stand])
        pre_q = q0 * (1 - s) + q[0][None] * s
        pre_p = rp0[None] * (1 - s) + root_pos[0][None] * s
        r_a = R.from_euler("ZYX", [yaw0, 0, 0]); r_b = rot[0]
        pre_r = Slerp([0, 1], R.concatenate([r_a, r_b]))(s[:, 0])
        q = np.vstack([pre_q, q]); root_pos = np.vstack([pre_p, root_pos]); rot = R.concatenate([pre_r, rot])
    if ne > 0:
        q = np.vstack([q, np.tile(q[-1], (ne, 1))]); root_pos = np.vstack([root_pos, np.tile(root_pos[-1], (ne, 1))])
        rot = R.concatenate([rot, R.concatenate([rot[-1]] * ne)])
    rep["frames_out"] = int(len(q)); rep["duration_s"] = len(q) / OUT_FPS
    rep["pad"] = dict(start_s=pad_start, end_s=pad_end)
    rep["standing_root_z"] = float(z_stand)
    quat_xyzw = hemisphere(rot.as_quat())
    return dict(root_pos=root_pos, quat_xyzw=quat_xyzw, q=q, report=rep)


def write_csv(path, res):
    arr = np.hstack([res["root_pos"], res["quat_xyzw"], res["q"]])
    np.savetxt(path, arr, delimiter=",", fmt="%.8f")


def run_converter(csv_path, name, outdir):
    ur = ROOT / "third_party" / "unitree_rl_mjlab"
    cmd = [sys.executable, str(ur / "scripts" / "csv_to_npz.py"), "--robot", "g1_23dof", "--input-file", str(csv_path),
           "--output-name", name, "--input-fps", "50", "--output-fps", "50"]
    print("  running repo converter csv_to_npz on GPU (first run in a fresh machine compiles GPU kernels: can take 1-3 min)", flush=True)
    r = subprocess.run(cmd, cwd=ur, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("csv_to_npz failed:\n" + r.stdout[-1500:] + r.stderr[-2500:])
    produced = ur / "src" / "assets" / "motions" / "g1_23dof" / f"{name}.npz"
    dst = Path(outdir) / f"{name}.npz"
    shutil.copy(produced, dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input"); ap.add_argument("--name"); ap.add_argument("--fps", type=float)
    ap.add_argument("--quat-order", choices=["auto", "xyzw", "wxyz"], default="auto")
    ap.add_argument("--cutoff", type=float, default=7.0, help="Butterworth low-pass Hz (0 = off)")
    ap.add_argument("--pad-start", type=float, default=1.0); ap.add_argument("--pad-end", type=float, default=1.0)
    ap.add_argument("--ground", choices=["percentile", "per_frame"], default="percentile",
                    help="percentile: one constant height shift (keeps real jumps). per_frame: lowest foot on the floor in every frame")
    ap.add_argument("--no-npz", action="store_true"); ap.add_argument("--outdir", default=str(ROOT / "motions" / "processed"))
    ap.add_argument("--config", help="experiment yaml: takes motions.loader.* (cutoff_hz, pad_*_s, fps, quat_order) unless given on the CLI")
    a = ap.parse_args()
    if a.config:
        from tools.expcfg import load_config
        L = load_config(a.config)["motions"]["loader"]
        if a.fps is None: a.fps = L["fps"]
        if a.quat_order == "auto": a.quat_order = L["quat_order"]
        a.cutoff = L["cutoff_hz"] if a.cutoff == 7.0 else a.cutoff
        a.pad_start = L["pad_start_s"] if a.pad_start == 1.0 else a.pad_start
        a.pad_end = L["pad_end_s"] if a.pad_end == 1.0 else a.pad_end
    name = a.name or Path(a.input).stem
    Path(a.outdir).mkdir(parents=True, exist_ok=True)
    print(f"== loading {a.input}")
    res = process(a.input, name, a.fps, a.quat_order, a.cutoff, a.pad_start, a.pad_end, ground_mode=a.ground)
    csv_path = Path(a.outdir) / f"{name}.csv"; write_csv(csv_path, res)
    rep = res["report"]
    if not a.no_npz:
        rep["npz"] = str(run_converter(csv_path, name, a.outdir))
    (Path(a.outdir) / f"{name}.report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(f"== done: {rep['frames_out']} frames @50Hz ({rep['duration_s']:.2f}s) -> {a.outdir}/{name}.[csv|npz|report.json]")
    for w in rep["warnings"]: print("  WARNING:", w)


if __name__ == "__main__":
    main()
