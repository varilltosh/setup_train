import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval")); sys.path.insert(0, str(ROOT / "deploy"))
import committee_sim as cs  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "committee_sim.yaml"))


def _draw(args):
    seed, ep = args
    p = cs.sample_params(CFG, seed, ep, False)
    return {k: np.asarray(v).tolist() for k, v in p.items()}


def test_same_seed_same_params_across_processes():
    here = _draw((7, 3))
    with mp.get_context("spawn").Pool(1) as pool:
        there = pool.apply(_draw, ((7, 3),))
    assert here == there


def test_different_episode_or_seed_differs():
    assert _draw((7, 3)) != _draw((7, 4)) and _draw((7, 3)) != _draw((8, 3))


def test_ranges_respected():
    R = CFG["randomization"]
    for ep in range(200):
        p = cs.sample_params(CFG, 0, ep, False)
        assert R["friction"][0] <= p["friction"] <= R["friction"][1]
        assert R["payload_kg"][0] <= p["payload"] <= R["payload_kg"][1]
        assert R["latency_steps"][0] <= p["latency"] <= R["latency_steps"][1]
        assert (p["kp"] >= R["kp_scale"][0]).all() and (p["kp"] <= R["kp_scale"][1]).all()
        assert R["gravity_tilt_deg"][0] <= p["tilt"] <= R["gravity_tilt_deg"][1]


def test_nominal_is_identity():
    p = cs.sample_params(CFG, 0, 0, True)
    assert p["payload"] == 0 and p["latency"] == 0 and (p["kp"] == 1).all() and p["tilt"] == 0
