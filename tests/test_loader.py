import pickle
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from tools.load_motion import process, detect_quat_order, to_rot
from tools.robot_fk import JOINT_NAMES_23, JOINT_NAMES_29, get_fk


@pytest.fixture(scope="module")
def fk():
    return get_fk()


def synth(fk, fps=50.0, T=150, amp=0.15, freq=0.5):
    t = np.arange(T) / fps
    rng = np.random.default_rng(0)
    ph = rng.uniform(0, 6, 23)
    q = fk.default_joint_pos[None] + amp * np.sin(2 * np.pi * freq * t[:, None] + ph[None])
    q = np.clip(q, fk.jnt_range[:, 0] + 0.1, fk.jnt_range[:, 1] - 0.1)
    pos = np.stack([0.2 * t, 0.05 * t, 0.78 + 0 * t], 1)
    rot = R.from_euler("ZYX", np.stack([0.3 * t + 0.4, 0.03 * np.sin(t), 0.02 * np.cos(t)], 1))
    return t, q, pos, rot


def run(fk, path, **kw):
    kw.setdefault("cutoff", 0); kw.setdefault("pad_start", 0); kw.setdefault("pad_end", 0)
    return process(path, "t", fk=fk, log=lambda *a: None, **kw)


def check_roundtrip(res, q, pos, rot, atol=1e-6):
    n = min(len(q), len(res["q"]))
    # clip margin can only matter at limits; synth keeps >0.1 rad away
    np.testing.assert_allclose(res["q"][:n], q[:n], atol=atol)
    np.testing.assert_allclose(res["root_pos"][:n, :2], pos[:n, :2], atol=atol)
    qo = R.from_quat(res["quat_xyzw"][:n])
    assert (qo.inv() * rot[:n]).magnitude().max() < 1e-5


def csv_save(path, pos, quat_xyzw, q, header=None, names=None):
    arr = np.hstack([pos, quat_xyzw, q])
    np.savetxt(path, arr, delimiter=",", header=header or "", comments="")


def test_csv_headerless_30col_xyzw(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    p = tmp_path / "a.csv"; csv_save(p, pos, rot.as_quat(), q)
    res = run(fk, p, fps=50)
    assert res["report"]["quat_order"] == "xyzw"
    check_roundtrip(res, q, pos, rot)


def test_csv_with_header(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    cols = ["root_x", "root_y", "root_z", "qx", "qy", "qz", "qw"] + JOINT_NAMES_23
    p = tmp_path / "h.csv"; csv_save(p, pos, rot.as_quat(), q, header=",".join(cols))
    res = run(fk, p, fps=50)
    check_roundtrip(res, q, pos, rot)


def test_csv_shuffled_header_reordered_by_name(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    perm = np.random.default_rng(1).permutation(23)
    cols = ["x", "y", "z", "qx", "qy", "qz", "qw"] + [JOINT_NAMES_23[i] for i in perm]
    p = tmp_path / "s.csv"; csv_save(p, pos, rot.as_quat(), q[:, perm], header=",".join(cols))
    check_roundtrip(run(fk, p, fps=50), q, pos, rot)


def test_csv_joints_only_warns_and_synthesizes_root(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    p = tmp_path / "j.csv"; np.savetxt(p, q, delimiter=",")
    res = run(fk, p, fps=50)
    assert any("no root pose" in w for w in res["report"]["warnings"])
    np.testing.assert_allclose(res["q"][:len(q)], q, atol=1e-6)
    # synthesized root puts the lowest foot at +2 mm
    fkk = fk
    fkk.set_state(res["root_pos"][0], res["quat_xyzw"][0][[3, 0, 1, 2]], res["q"][0])
    assert abs(fkk.foot_points_z().min() - 0.002) < 3e-3


@pytest.mark.parametrize("order", ["xyzw", "wxyz"])
def test_npz_gmr_style_both_quat_orders(fk, tmp_path, order):
    t, q, pos, rot = synth(fk)
    quat = rot.as_quat() if order == "xyzw" else rot.as_quat()[:, [3, 0, 1, 2]]
    p = tmp_path / "m.npz"
    np.savez(p, root_pos=pos, root_rot=quat, dof_pos=q, fps=np.array(50.0))
    res = run(fk, p)
    assert res["report"]["quat_order"] == order
    check_roundtrip(res, q, pos, rot)


def test_quat_order_override(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    p = tmp_path / "m.npz"
    np.savez(p, root_pos=pos, root_rot=rot.as_quat(), dof_pos=q, fps=50.0)
    assert run(fk, p, quat_order="xyzw")["report"]["quat_order"] == "xyzw"


def test_quat_detect_near_identity_start():
    # yaw ~0 start: a wxyz misread only flips yaw; whole-clip tilt must still discriminate
    t = np.arange(200) / 50.0
    rot = R.from_euler("ZYX", np.stack([0.5 * t, 0 * t, 0 * t], 1))
    for order, q in (("xyzw", rot.as_quat()), ("wxyz", rot.as_quat()[:, [3, 0, 1, 2]])):
        pick, _, amb = detect_quat_order(q, 50.0)
        assert pick == order and not amb


def test_pkl_toplevel_dict(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    p = tmp_path / "m.pkl"
    pickle.dump({"root_trans_offset": pos, "root_rot": rot.as_quat(), "dof": q, "fps": 50}, open(p, "wb"))
    check_roundtrip(run(fk, p), q, pos, rot)


def test_wrong_fps_resampled_to_50(fk, tmp_path):
    t, q, pos, rot = synth(fk, fps=100.0, T=300)
    p = tmp_path / "f.npz"
    np.savez(p, root_pos=pos, root_rot=rot.as_quat(), dof_pos=q, fps=100.0)
    res = run(fk, p)
    assert len(res["q"]) == pytest.approx(150, abs=1)          # 100 -> 50 Hz
    np.testing.assert_allclose(res["q"][10], q[20], atol=1e-6)  # sample 10 @50Hz == sample 20 @100Hz


def test_fps_override_warns(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    p = tmp_path / "f.npz"; np.savez(p, root_pos=pos, root_rot=rot.as_quat(), dof_pos=q, fps=50.0)
    res = run(fk, p, fps=25)
    assert any("override" in w for w in res["report"]["warnings"]) and len(res["q"]) == pytest.approx(2 * 150, abs=2)


def test_fps_inference_30hz(fk, tmp_path):
    t, q, pos, rot = synth(fk, fps=30.0, T=120, amp=0.5, freq=3.0)  # ~9.4 rad/s at 30 Hz (x2 at 60 Hz > 15 limit)
    p = tmp_path / "i.csv"; csv_save(p, pos, rot.as_quat(), q)
    res = run(fk, p)
    assert res["report"]["fps_in"] == 30 and res["report"]["fps_source"] == "inferred"
    assert any("inferred" in w for w in res["report"]["warnings"])


def test_29dof_projection_by_name(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    q29 = np.full((len(q), 29), 0.123)
    for j, n in enumerate(JOINT_NAMES_23):
        q29[:, JOINT_NAMES_29.index(n)] = q[:, j]
    p = tmp_path / "x.csv"; csv_save(p, pos, rot.as_quat(), q29)
    res = run(fk, p, fps=50)
    assert any("projecting 29->23" in n or "29" in n for n in res["report"]["detected"])
    check_roundtrip(res, q, pos, rot)


def test_wrong_joint_count_fails_loudly(fk, tmp_path):
    p = tmp_path / "bad.csv"; np.savetxt(p, np.random.rand(50, 17), delimiter=",")
    with pytest.raises(ValueError, match="unsupported CSV width"):
        run(fk, p, fps=50)


def test_missing_named_joint_fails(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    cols = ["x", "y", "z", "qx", "qy", "qz", "qw"] + JOINT_NAMES_23[:-1]
    p = tmp_path / "m.csv"; csv_save(p, pos, rot.as_quat(), q[:, :-1], header=",".join(cols))
    with pytest.raises(ValueError, match="missing joints"):
        run(fk, p, fps=50)


def test_clip_to_limits_minus_margin(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    q = q.copy(); q[:, 3] = fk.jnt_range[3, 1] + 0.5      # left knee far above limit
    p = tmp_path / "c.csv"; csv_save(p, pos, rot.as_quat(), q)
    res = run(fk, p, fps=50)
    assert res["q"][:, 3].max() <= fk.jnt_range[3, 1] - 0.02 + 1e-9
    assert res["report"]["clipped_frames_per_joint"]["left_knee_joint"] == len(q)


def test_padding_and_smoothing(fk, tmp_path):
    t, q, pos, rot = synth(fk)
    p = tmp_path / "p.csv"; csv_save(p, pos, rot.as_quat(), q)
    res = process(p, "t", fps=50, cutoff=7.0, pad_start=1.0, pad_end=1.0, fk=fk, log=lambda *a: None)
    assert len(res["q"]) == 150 + 100
    np.testing.assert_allclose(res["q"][0], fk.default_joint_pos, atol=1e-9)       # starts at default stance
    np.testing.assert_allclose(res["q"][-1], res["q"][-50], atol=1e-12)             # end hold
    assert res["quat_xyzw"].shape == (250, 4) and np.allclose(np.linalg.norm(res["quat_xyzw"], axis=1), 1)
    # hemisphere continuity
    assert (np.sum(res["quat_xyzw"][1:] * res["quat_xyzw"][:-1], 1) > 0).all()


def test_joint_names_match_robot_spec(fk):
    import json, pathlib
    spec = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "robot_spec.json"))[0]
    assert [j["name"] for j in spec["joints"]] == JOINT_NAMES_23 == fk.joint_names
