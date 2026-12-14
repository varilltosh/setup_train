"""Motion file sniffing: CSV / NPZ / PKL -> RawMotion. No physics here."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tools.robot_fk import JOINT_NAMES_23, JOINT_NAMES_29

FPS_CANDIDATES = (30, 50, 60, 100, 120)
KEY_ROOT_POS = ("root_pos", "root_trans_offset", "root_trans", "base_pos", "trans", "root_position")
KEY_ROOT_ROT = ("root_rot", "root_quat", "base_quat", "root_orient", "root_rotation", "base_rot")
KEY_DOF = ("dof_pos", "dof", "joint_pos", "joint_positions", "qpos_joints", "dof_positions")
KEY_NAMES = ("joint_names", "dof_names", "joint_name")
KEY_FPS = ("fps", "frame_rate", "framerate", "mocap_framerate")


@dataclass
class RawMotion:
    joints: np.ndarray                   # (T, n)
    joint_names: list | None = None
    root_pos: np.ndarray | None = None   # (T, 3)
    root_quat: np.ndarray | None = None  # (T, 4) in file order (unknown until detected)
    fps: float | None = None
    source: str = ""
    notes: list = field(default_factory=list)


def _first(d, keys):
    for k in keys:
        if k in d:
            return k, d[k]
    return None, None


def _from_dict(d, source):
    d = {k: v for k, v in d.items()}
    notes = []
    kj, dof = _first(d, KEY_DOF)
    if dof is None:
        raise ValueError(f"{source}: no joint array found; keys={list(d)[:20]} (looked for {KEY_DOF})")
    kp, rp = _first(d, KEY_ROOT_POS)
    kr, rr = _first(d, KEY_ROOT_ROT)
    _, names = _first(d, KEY_NAMES)
    _, fps = _first(d, KEY_FPS)
    dof = np.asarray(dof, dtype=np.float64)
    if dof.ndim == 3 and dof.shape[1] == 1:
        dof = dof[:, 0]
    if names is not None:
        names = [str(x) for x in np.asarray(names).ravel()]
        names = [n if n.endswith("_joint") else n + "_joint" for n in names]
    if fps is not None:
        fps = float(np.asarray(fps).ravel()[0])
    notes.append(f"keys: joints='{kj}' root_pos='{kp}' root_rot='{kr}' names={'yes' if names else 'no'} fps={fps}")
    return RawMotion(dof, names, None if rp is None else np.asarray(rp, np.float64).reshape(len(dof), 3),
                     None if rr is None else np.asarray(rr, np.float64).reshape(len(dof), 4), fps, source, notes)


def read_csv(path):
    with open(path) as f:
        first = f.readline().strip()
    toks = [t.strip() for t in first.replace(";", ",").split(",")]
    has_header = False
    try:
        [float(t) for t in toks]
    except ValueError:
        has_header = True
    if has_header:
        arr = np.genfromtxt(path, delimiter=",", skip_header=1)
        cols = [c.strip().strip('"') for c in toks]
        jn = [c for c in cols if c.endswith("_joint") or c.replace("_joint", "") + "_joint" in JOINT_NAMES_29]
        jn = [c if c.endswith("_joint") else c + "_joint" for c in jn]
        rm = {"root_pos": None, "root_quat": None}
        idx_j = [i for i, c in enumerate(cols) if (c if c.endswith("_joint") else c + "_joint") in JOINT_NAMES_29]
        if idx_j:
            names = [(cols[i] if cols[i].endswith("_joint") else cols[i] + "_joint") for i in idx_j]
            lead = [i for i in range(len(cols)) if i not in idx_j]
            root_pos = root_quat = None
            if len(lead) >= 7:
                root_pos = arr[:, lead[:3]]; root_quat = arr[:, lead[3:7]]
            elif len(lead) == 3:
                root_pos = arr[:, lead[:3]]
            note = f"CSV with header: {len(idx_j)} joint columns by name, {len(lead)} non-joint columns"
            return RawMotion(arr[:, idx_j], names, root_pos, root_quat, None, str(path), [note])
        # header without recognizable names: treat as headerless but skip row
        notes = ["CSV header present but column names not recognized as G1 joints; falling back to column count"]
    else:
        arr = np.loadtxt(path, delimiter=",")
        notes = []
    arr = np.atleast_2d(arr)
    n = arr.shape[1]
    if n == 30:
        return RawMotion(arr[:, 7:], None, arr[:, :3], arr[:, 3:7], None, str(path), notes + ["headerless CSV, 30 cols = root xyz + quat + 23 joints"])
    if n == 36:
        return RawMotion(arr[:, 7:], None, arr[:, :3], arr[:, 3:7], None, str(path), notes + ["headerless CSV, 36 cols = root xyz + quat + 29 joints"])
    if n == 23:
        return RawMotion(arr, None, None, None, None, str(path), notes + ["headerless CSV, 23 cols = joints only (no root: WARNING root synthesized at standing height)"])
    if n == 29:
        return RawMotion(arr, None, None, None, None, str(path), notes + ["headerless CSV, 29 cols = 29 joints only (projected to 23)"])
    raise ValueError(f"{path}: unsupported CSV width {n} (expected 30/36 with root, 23/29 joints only)")


def read_npz(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    # unwrap 0-d object arrays containing dicts
    if len(d) == 1:
        v = next(iter(d.values()))
        if v.dtype == object and v.shape == ():
            d = v.item()
    return _from_dict(d, str(path))


def read_pkl(path):
    import pickle
    with open(path, "rb") as f:  # NOTE: pickle can execute code; only load files you trust.
        obj = pickle.load(f)
    if isinstance(obj, dict) and not any(k in obj for k in KEY_DOF):
        if len(obj) == 1:  # e.g. {"motion_name": {...}}
            obj = next(iter(obj.values()))
    return _from_dict(obj, str(path))


def read_any(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".csv", ".txt"):
        return read_csv(p)
    if ext == ".npz":
        return read_npz(p)
    if ext in (".pkl", ".pickle"):
        return read_pkl(p)
    raise ValueError(f"unsupported extension {ext}")


def to_23(raw: RawMotion):
    """Return (T,23) joints in policy order. Name-based. 29->23 is a pure projection."""
    n = raw.joints.shape[1]
    names = raw.joint_names
    if names is None:
        if n == 23:
            names = JOINT_NAMES_23
            raw.notes.append("no joint names: assuming mjlab 23-DoF order")
        elif n == 29:
            names = JOINT_NAMES_29
            raw.notes.append("no joint names: assuming Unitree 29-DoF order -> projecting to 23 (dropped waist_roll/pitch, wrist_pitch/yaw)")
        else:
            raise ValueError(f"{raw.source}: {n} joints without names; expected 23 or 29")
    missing = [j for j in JOINT_NAMES_23 if j not in names]
    if missing:
        raise ValueError(f"{raw.source}: missing joints {missing}. File has {names}")
    if len(names) != 23:
        dropped = [x for x in names if x not in JOINT_NAMES_23]
        raw.notes.append(f"projected {len(names)}->23 by name; dropped {dropped}")
    if len(names) == 23 and list(names) != JOINT_NAMES_23:
        raw.notes.append("joint order differs from mjlab; reordered by name")
    return raw.joints[:, [names.index(j) for j in JOINT_NAMES_23]]
