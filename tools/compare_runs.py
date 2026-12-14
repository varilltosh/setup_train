#!/usr/bin/env python3
"""Compare run folders (rsync'd from all machines into one place).
  python tools/compare_runs.py FOLDER [--csv out.csv]
Shows only the config keys that differ between runs, training time/iterations, final training stats and committee-sim metrics."""
import argparse, csv, json, sys
from pathlib import Path

import yaml


def flatten(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict): out.update(flatten(v, f"{p}{k}."))
        else: out[f"{p}{k}"] = json.dumps(v) if isinstance(v, list) else v
    return out


def last_row(csv_path):
    if not csv_path.exists(): return {}
    rows = list(csv.DictReader(open(csv_path)))
    if not rows: return {}
    for r in reversed(rows):  # last row with a reward
        if r.get("Train/mean_reward"): return r
    return rows[-1]


def load_run(rd):
    cfg = yaml.safe_load(open(rd / "resolved_config.yaml"))
    info = json.load(open(rd / "train_info.json")) if (rd / "train_info.json").exists() else {}
    mach = json.load(open(rd / "machine.json")) if (rd / "machine.json").exists() else {}
    last = last_row(rd / "training_log.csv")
    ev = {}
    if (rd / "eval" / "summary.json").exists(): ev = json.load(open(rd / "eval" / "summary.json"))["headline"]
    f = lambda v: float(v) if v not in (None, "") else None
    return dict(run=rd.name, host=mach.get("hostname", "?"), gpu=(mach.get("gpu", "?") or "?").split(",")[0], cfg=flatten(cfg),
                train_h=(info.get("wall_time_s") or 0) / 3600, iters=info.get("iterations_saved"), status=info.get("status", "?"),
                env_sps=info.get("env_steps_per_s_est"), reward=f(last.get("Train/mean_reward")), ep_len=f(last.get("Train/mean_episode_length")), ev=ev)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("folder"); ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    dirs = sorted({p.parent for p in Path(a.folder).glob("**/resolved_config.yaml")})
    if not dirs: sys.exit(f"no run dirs (resolved_config.yaml) under {a.folder}")
    runs = [load_run(d) for d in dirs]
    keys = sorted({k for r in runs for k in r["cfg"]})
    ignore = {"name"}
    diff = [k for k in keys if k not in ignore and len({str(r["cfg"].get(k)) for r in runs}) > 1]
    cols = [("run", "run"), ("host", "host"), ("status", "status"), ("iters", "iters"), ("train_h", "hours"), ("env_sps", "env_steps/s"), ("reward", "reward"), ("ep_len", "ep_len")]
    ev_cols = [("success_nominal", "succ_nom"), ("success_randomized", "succ_rand"), ("mpjpe_mm_randomized", "mpjpe_mm"), ("joint_err_rad_randomized", "jerr_rad"),
               ("jerk_randomized", "jerk"), ("action_rate_randomized", "act_rate"), ("mpjpe_mm_randomized_worst5", "mpjpe_p95"), ("completed_frac_randomized_worst5", "compl_p5")]
    table = []
    for r in runs:
        row = {h: r[k] for k, h in cols}
        for k, h in ev_cols: row[h] = r["ev"].get(k)
        for k in diff: row["cfg:" + k] = r["cfg"].get(k)
        table.append(row)
    heads = list(table[0])
    def s(v):
        if v is None: return "-"
        return f"{v:.3f}" if isinstance(v, float) and abs(v) < 1000 else (f"{v:.0f}" if isinstance(v, float) else str(v))
    def pr(part):
        w = {h: max(len(h), *(len(s(r[h])) for r in table)) for h in part}
        print("  ".join(h.ljust(w[h]) for h in part)); print("  ".join("-" * w[h] for h in part))
        for r in table: print("  ".join(s(r[h]).ljust(w[h]) for h in part))
        print()
    print(f"{len(runs)} runs; {len(diff)} differing config keys\n")
    pr(heads[:len(cols)]); pr(heads[len(cols):len(cols) + len(ev_cols)])
    print("CONFIG DIFFERENCES (only keys that differ):")
    kw = max([len(k) for k in diff] + [6])
    print("  " + "key".ljust(kw) + "  " + "  ".join(f"[{i}]".ljust(14) for i in range(len(runs))))
    for k in diff:
        print("  " + k.ljust(kw) + "  " + "  ".join(s(r["cfg"].get(k))[:14].ljust(14) for r in runs))
    print("\n  run index: " + ", ".join(f"[{i}]={r['run']}" for i, r in enumerate(runs)) + "\n")
    out = a.csv or str(Path(a.folder) / "compare.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=heads); wr.writeheader(); wr.writerows(table)
    print("wrote", out)


if __name__ == "__main__":
    main()
