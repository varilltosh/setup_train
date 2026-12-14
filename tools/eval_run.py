#!/usr/bin/env python3
"""Export a checkpoint of a run and evaluate it in the committee simulator.
  python tools/eval_run.py RUN_DIR [CHECKPOINT] [--episodes N] [--workers W] [--seed S] [--dt ...] [--mjcf ...]
Writes RUN_DIR/eval/ckpts/<ckpt>/{episodes.csv,summary.json,videos} and RUN_DIR/eval/summary.json (headline, fixed metric names)."""
import argparse, json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.export_policy import export, latest_ckpt  # noqa: E402

HEADLINE_METRICS = ["mpjpe_mm", "global_root_err_m", "joint_err_rad", "anchor_ori_err_deg", "action_rate", "jerk", "torque_rms", "hf_ratio", "foot_slip"]


def headline(summ, ckpt_name, iteration):
    groups = summ["groups"]
    rows = list(groups.items())
    main_mjcf = rows[0][0].split("|")[1]
    sel = {k: g for k, g in groups.items() if k.split("|")[1] == main_mjcf}
    nom = [g for k, g in sel.items() if k.endswith("|nominal")]
    rnd = [g for k, g in sel.items() if k.endswith("|randomized")]
    H = dict(checkpoint=ckpt_name, iteration=iteration, main_mjcf=main_mjcf)
    H["success_nominal"] = min(g["success_rate"] for g in nom) if nom else None
    H["success_randomized"] = min(g["success_rate"] for g in rnd) if rnd else None
    for m in HEADLINE_METRICS:
        if nom: H[f"{m}_nominal"] = float(np.mean([g[m]["mean"] for g in nom]))
        if rnd: H[f"{m}_randomized"] = float(np.mean([g[m]["mean"] for g in rnd])); H[f"{m}_randomized_worst5"] = float(np.max([g[m]["worst5"] for g in rnd]))
    H["completed_frac_randomized_worst5"] = float(np.min([g["completed_frac"]["worst5"] for g in rnd])) if rnd else None
    H["per_group_success"] = {k: g["success_rate"] for k, g in sel.items()}
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--episodes", type=int); ap.add_argument("--workers", type=int); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", nargs="+"); ap.add_argument("--mjcf", nargs="+"); ap.add_argument("--max-seconds", type=float); ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir).resolve()
    ck = Path(a.checkpoint) if a.checkpoint else Path(latest_ckpt(run))
    if not ck.is_absolute() and not (Path.cwd() / ck).exists(): ck = run / ck
    stem = ck.stem
    onnx = export(run, ck, out_name=f"policy_{stem}")
    meta = run / f"policy_{stem}_meta.json"
    motion = next(run.glob("*.npz"))
    out = run / "eval" / "ckpts" / stem; out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "eval" / "committee_sim.py"), "--onnx", str(onnx), "--meta", str(meta), "--motion", str(motion),
           "--seed", str(a.seed), "--also-nominal", "--out", str(out)]
    if a.episodes: cmd += ["--episodes", str(a.episodes)]
    if a.workers: cmd += ["--workers", str(a.workers)]
    if a.dt: cmd += ["--dt", *a.dt]
    if a.mjcf: cmd += ["--mjcf", *a.mjcf]
    if a.max_seconds is not None: cmd += ["--max-seconds", str(a.max_seconds)]
    if a.no_video: cmd += ["--no-video"]
    subprocess.run(cmd, check=True)
    summ = json.load(open(out / "summary.json"))
    H = headline(summ, ck.name, json.load(open(meta))["iteration"])
    full = dict(headline=H, seed=a.seed, groups=summ["groups"])
    (out / "headline.json").write_text(json.dumps(H, indent=1))
    (run / "eval" / "summary.json").write_text(json.dumps(full, indent=1))
    print("\nHEADLINE:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in H.items() if k != "per_group_success"}))


if __name__ == "__main__":
    main()
