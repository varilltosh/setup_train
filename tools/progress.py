#!/usr/bin/env python3
"""Training progress in the terminal (no browser, works over SSH).

  ./progress.sh                       # newest run in runs/
  ./progress.sh runs/<run folder>     # a specific run
  ./progress.sh --watch 30            # refresh every 30 s (Ctrl-C quits the view only)
  ./progress.sh --png                 # also save <run>/curves.png (download it with scp)
"""
import argparse, glob, json, math, os, sys, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BARS = "▁▂▃▄▅▆▇█"
ROWS = [  # tag, label, better ("up" / "down"), format
    ("Train/mean_reward", "mean reward", "up", "{:.2f}"),
    ("Train/mean_episode_length", "episode length", "up", "{:.0f}"),
    ("Metrics/motion/error_body_pos", "body pos error (m)", "down", "{:.3f}"),
    ("Metrics/motion/error_anchor_rot", "torso rot error (rad)", "down", "{:.3f}"),
    ("Metrics/motion/error_joint_pos", "joint pos error", "down", "{:.3f}"),
    ("Derived/finish_pct", "episodes finished, no fall (%)", "up", "{:.0f}"),
    ("Derived/fall_pct", "episodes ended by a fall (%)", "down", "{:.1f}"),
]
FINISH_TAGS = ("Episode_Termination/time_out", "Episode_Termination/motion_end")   # reaching the time limit / the end of the clip = no fall


_EA = {}   # event file -> accumulator; Reload() then reads only what was appended since the last call


def load(run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    data = {}
    for ev in sorted(glob.glob(str(run / "events.out.tfevents.*"))):
        ea = _EA.get(ev)
        if ea is None:
            ea = _EA[ev] = EventAccumulator(ev, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            for e in ea.Scalars(tag):
                data.setdefault(tag, {})[e.step] = (e.value, e.wall_time)
    out = {t: sorted((s, v, w) for s, (v, w) in d.items()) for t, d in data.items()}
    # derived: of all episodes that ended in an iteration, the share that finished (no fall) vs fell
    term = [t for t in out if t.startswith("Episode_Termination/")]
    if term:
        by = {t: {s: (v, w) for s, v, w in out[t]} for t in term}
        steps = sorted(set().union(*[set(d) for d in by.values()]))
        fin, fall = [], []
        for st in steps:
            tot = sum(by[t].get(st, (0.0, 0))[0] for t in term)
            if tot <= 0:
                continue
            f = sum(by[t].get(st, (0.0, 0))[0] for t in term if t in FINISH_TAGS)
            w = max((by[t][st][1] for t in term if st in by[t]), default=0)
            fin.append((st, 100.0 * f / tot, w)); fall.append((st, 100.0 * (tot - f) / tot, w))
        out["Derived/finish_pct"], out["Derived/fall_pct"] = fin, fall
    return out


def spark(vals, width):
    if not vals:
        return ""
    n = len(vals)
    bins = [vals[int(i * n / width):max(int((i + 1) * n / width), int(i * n / width) + 1)] for i in range(min(width, n))]
    avg = [sum(b) / len(b) for b in bins]
    lo, hi = min(avg), max(avg)
    return "".join(BARS[0 if hi == lo else min(7, int((a - lo) / (hi - lo) * 7.999))] for a in avg)


def trend(vals):
    """last 10% vs the 10% before, relative to the whole range: +1 up, -1 down, 0 flat."""
    n = len(vals)
    if n < 30:
        return None, 0.0
    k = max(3, n // 10)
    a, b = sum(vals[-2 * k:-k]) / k, sum(vals[-k:]) / k
    rng = (max(vals) - min(vals)) or 1e-9
    rel = (b - a) / rng
    return (1 if rel > 0.03 else -1 if rel < -0.03 else 0), rel


def fmt_t(s):
    s = int(max(0, s)); h, m = divmod(s // 60, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s % 60:02d}s"


def report(run, width=48, png=False):
    run = Path(run)
    cfg = yaml.safe_load(open(run / "resolved_config.yaml")) if (run / "resolved_config.yaml").exists() else {}
    tr = cfg.get("training", {}); tm = cfg.get("timing", {})
    info = json.load(open(run / "train_info.json")) if (run / "train_info.json").exists() else None
    data = load(run)
    rew = data.get("Train/mean_reward", [])
    print(f"run    : {run.name}")
    print(f"stage  : {cfg.get('stage', '?')}   motion: {Path((cfg.get('motions') or {}).get('files', ['?'])[0]).stem}   envs: {tr.get('num_envs', '?')}")
    if not rew:
        print("no iterations logged yet (still starting / compiling GPU kernels). Try again in a minute.")
        return
    first, last = rew[0][0], rew[-1][0]
    total = first + int(tr.get("max_iterations", 0))
    done = last - first + 1
    sec_it = (rew[-1][2] - rew[0][2]) / max(1, done - 1)
    age = time.time() - rew[-1][2]
    if info:
        state = f"FINISHED ({info.get('status')})"
    elif age < 180:
        state = "RUNNING"
    else:
        state = f"NOT RUNNING? no new iteration for {fmt_t(age)} (stopped or crashed: check the log)"
    pct = 100 * done / max(1, total - first)
    eta = "" if info or state != "RUNNING" else f"   ETA {fmt_t(sec_it * (total - 1 - last))}"
    print(f"status : {state}")
    print(f"iter   : {last} / {total - 1}  ({pct:.0f}%)   {sec_it:.2f} s/iter   elapsed {fmt_t(rew[-1][2] - rew[0][2])}{eta}")
    ep_max = round(float(tm.get("episode_length_s", 10.0)) / (float(tm.get("physics_dt", 0.005)) * int(tm.get("decimation", 4))))
    print()
    print(f"{'':24}{'now':>9}{'min':>9}{'max':>9}  trend   curve (iteration {first} -> {last})")
    trends = {}
    for tag, label, better, f in ROWS:
        if tag not in data:
            continue
        vals = [v for _, v, _ in data[tag]]
        t, rel = trend(vals)
        trends[tag] = t
        arrow = "  ?  " if t is None else {1: "  ↑  ", -1: "  ↓  ", 0: "  →  "}[t]
        good = t is not None and t != 0 and ((t > 0) == (better == "up"))
        note = "" if t in (None, 0) else (" better" if good else " worse")
        extra = f"/{ep_max}" if tag == "Train/mean_episode_length" else ""
        print(f"{label:24}{f.format(vals[-1]) + extra:>9}{f.format(min(vals)):>9}{f.format(max(vals)):>9}{arrow}{note:7} {spark(vals, width)}")
    # verdict
    ep = [v for _, v, _ in data.get("Train/mean_episode_length", [])]
    print()
    if trends.get("Train/mean_reward") is None:
        verdict = "too early to judge (needs ~30 iterations)."
    elif trends.get("Train/mean_reward") == 1 or trends.get("Train/mean_episode_length") == 1:
        verdict = "STILL IMPROVING: more iterations would help."
    elif ep and ep[-1] >= 0.9 * ep_max:
        verdict = ("FLAT and the robot survives almost full episodes: probably enough.\n"
                   "         Confirm with:  scripts/eval.sh " + str(run.relative_to(ROOT) if run.is_relative_to(ROOT) else run) + " <model_N.pt> --episodes 50")
    else:
        verdict = (f"FLAT but episodes end early ({ep[-1]:.0f}/{ep_max}): the robot keeps falling. More iterations are unlikely to help;\n"
                   "         check the motion report warnings (FLOATING / CoM outside support) or the settings.")
    print("verdict: " + verdict)
    cks = sorted(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if cks:
        print(f"checkpoints: {len(cks)}, newest {cks[-1].name}")
    if png:
        save_png(run, data, ep_max)


def ep_max_of(run):
    cfg = yaml.safe_load(open(run / "resolved_config.yaml")) if (run / "resolved_config.yaml").exists() else {}
    tm = cfg.get("timing", {})
    return round(float(tm.get("episode_length_s", 10.0)) / (float(tm.get("physics_dt", 0.005)) * int(tm.get("decimation", 4))))


def save_png(run, data, ep_max, snapshot=False, quiet=False):
    """<run>/curves.png (latest) and, with snapshot, <run>/graphs/curves_it<NNNNNN>.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tags = [r for r in ROWS if r[0] in data]
    if not tags:
        return None
    last = max(data[tags[0][0]])[0]
    fig, axes = plt.subplots(math.ceil(len(tags) / 2), 2, figsize=(11, 2.6 * math.ceil(len(tags) / 2)), squeeze=False)
    for ax, (tag, label, _, _) in zip(axes.flat, tags):
        s = [x for x, _, _ in data[tag]]; v = [y for _, y, _ in data[tag]]
        ax.plot(s, v, lw=1.2, color="#2358d6"); ax.set_title(label, fontsize=10); ax.grid(alpha=.3)
        if tag == "Train/mean_episode_length":
            ax.axhline(ep_max, color="#999", ls="--", lw=1)
    for ax in list(axes.flat)[len(tags):]:
        ax.axis("off")
    fig.suptitle(f"{run.name}   iteration {last}", fontsize=10); fig.tight_layout()
    out = run / "curves.png"
    tmp = run / ".curves.tmp.png"
    fig.savefig(tmp, dpi=110); plt.close(fig)
    os.replace(tmp, out)                      # never leave a half-written curves.png
    if snapshot:
        (run / "graphs").mkdir(exist_ok=True)
        snap = run / "graphs" / f"curves_it{last:06d}.png"
        import shutil; shutil.copyfile(out, snap)
    if not quiet:
        print(f"[graph] iteration {last}: saved {out}" + (f" (+ graphs/curves_it{last:06d}.png)" if snapshot else ""), flush=True)
    return last


def auto_png(run, every, parent=None, poll=10.0):
    """Runs next to training: saves the graph each time training passes another multiple of `every` iterations."""
    done = -1
    while True:
        finished = (run / "train_info.json").exists()
        if parent and not finished:
            try:
                os.kill(parent, 0)
            except OSError:
                finished = True                    # the training launcher is gone: draw once more and stop
        if list(run.glob("events.out.tfevents.*")):
            try:
                data = load(run)
                rew = data.get("Train/mean_reward", [])
                if rew:
                    last = rew[-1][0]
                    if last // every > done // every or (finished and last != done):
                        save_png(run, data, ep_max_of(run), snapshot=True)
                        done = last
            except Exception as e:                 # a graph must never break training
                print(f"[graph] skipped: {e}", flush=True)
        if finished:
            return
        time.sleep(poll)


def newest_run():
    runs = [p for p in (ROOT / "runs").iterdir() if p.is_dir() and list(p.glob("events.out.tfevents.*"))]
    if not runs:
        sys.exit("no runs with training logs in runs/")
    return max(runs, key=lambda p: max(f.stat().st_mtime for f in p.glob("events.out.tfevents.*")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="run folder (default: the most recently updated run)")
    ap.add_argument("--watch", type=float, metavar="SEC", help="refresh every SEC seconds")
    ap.add_argument("--png", action="store_true", help="also save <run>/curves.png")
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--png-only", action="store_true", help="only save the graph picture(s), print no table")
    ap.add_argument("--snapshot", action="store_true", help="with --png-only: also keep graphs/curves_it<N>.png")
    ap.add_argument("--auto-png", type=int, metavar="N", help="keep running: save the graph every N iterations until training ends")
    ap.add_argument("--parent", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--poll", type=float, default=10.0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    run = Path(a.run) if a.run else newest_run()
    if a.auto_png:
        run.mkdir(parents=True, exist_ok=True)
        try:
            auto_png(run, a.auto_png, a.parent, a.poll)
        except KeyboardInterrupt:
            pass
        return
    if not run.is_dir():
        sys.exit(f"not a run folder: {run}")
    if a.png_only:
        data = load(run)
        if save_png(run, data, ep_max_of(run), snapshot=a.snapshot) is None:
            print("no iterations logged yet")
        return
    if not a.watch:
        report(run, a.width, a.png); return
    try:
        while True:
            os.system("clear")
            report(run, a.width, a.png)
            print(f"\n(refreshing every {a.watch:.0f} s; Ctrl-C closes this view, training keeps going)")
            time.sleep(a.watch)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
