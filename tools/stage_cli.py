#!/usr/bin/env python3
"""Simple front-end for the two training stages (used by ./train_stage1.sh and ./train_stage2.sh).

  ./train_stage1.sh pose:/path/to/motion.csv [--iters:500] [--envs:8192] [--name:myrun] [--any.config.key:value ...]
  ./train_stage2.sh ch:/path/to/run_or_model.pt [--iters:2000] [--any.config.key:value ...]
  ./train_stage2.sh ch:latest ...   (= the checkpoint in runs/LATEST_STAGE1.txt, the last finished stage 1 here)

Argument forms accepted: --key:value  --key=value  key:value   (values are YAML: 500, 1e-4, true, [0.3,1.6])
Shortcuts: iters -> training.max_iterations, envs -> training.num_envs, seed -> training.seed, save -> training.save_interval,
           lr -> training.learning_rate, name -> name, config -> experiment yaml with the defaults ("behind" config)
Motion loader options (stage 1): fps, quat (xyzw|wxyz), cutoff, pad_start, pad_end, ground (percentile|per_frame)
Graphs: plot_every (default 100; 0 = off) -> runs/<run>/curves.png + runs/<run>/graphs/curves_it<N>.png
"""
import json, os, re, signal, socket, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
SHORT = {"iters": "training.max_iterations", "envs": "training.num_envs", "seed": "training.seed", "save": "training.save_interval",
         "lr": "training.learning_rate", "name": "name"}
LOADER = {"fps": "--fps", "quat": "--quat-order", "cutoff": "--cutoff", "pad_start": "--pad-start", "pad_end": "--pad-end", "ground": "--ground"}
DEFAULT_CFG = {"stage1": "configs/experiments/stage1_default.yaml", "stage2": "configs/experiments/stage2_robust.yaml"}


def parse(argv):
    out = {}
    for tok in argv:
        if tok in ("-h", "--help"):
            print(__doc__); sys.exit(0)
        t = tok[2:] if tok.startswith("--") else tok
        m = re.match(r"^([A-Za-z_][\w.]*)\s*[:=](.*)$", t)
        if not m:
            sys.exit(f"cannot parse argument '{tok}'. Use key:value, e.g. pose:/data/m.csv  --iters:500  --rewards.action_rate_l2.weight:-0.2")
        out[m.group(1)] = m.group(2)
    return out


def banner(msg):
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def run(cmd):
    """Run a child; Ctrl-C is forwarded once and we wait for the child to save its logs."""
    print("$ " + " ".join(map(str, cmd)), flush=True)
    # the child must react to SIGINT even if we were started with SIGINT ignored (e.g. `nohup ... &` from a script)
    p = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    while True:
        try:
            return p.wait()
        except KeyboardInterrupt:
            print("\n[ctrl-c] stopping training cleanly (checkpoints/logs are kept)...", flush=True)
            try: p.send_signal(signal.SIGINT)
            except Exception: pass


def start_plotter(run_dir, every):
    """Background helper: saves <run>/curves.png + graphs/curves_it<N>.png every `every` iterations.
    Own session, so Ctrl-C / pkill -INT only reach training; it is stopped by stop_plotter()."""
    if every <= 0:
        return None
    try:
        return subprocess.Popen([PY, str(ROOT / "tools/progress.py"), str(run_dir), "--auto-png", str(every), "--parent", str(os.getpid())],
                                cwd=ROOT, start_new_session=True)
    except Exception as e:
        print(f"[graph] could not start the graph saver: {e}", flush=True)
        return None


def stop_plotter(p, run_dir):
    """Stop the background saver, then draw the final graph once."""
    if p is None:
        return
    try:
        p.terminate(); p.wait(timeout=20)
    except Exception:
        try: p.kill()
        except Exception: pass
    if list(Path(run_dir).glob("events.out.tfevents.*")):
        subprocess.call([PY, str(ROOT / "tools/progress.py"), str(run_dir), "--png-only", "--snapshot"], cwd=ROOT)


def is_processed_npz(path):
    if not str(path).endswith(".npz"): return False
    import numpy as np
    try:
        return "body_pos_w" in np.load(path, allow_pickle=True).files
    except Exception:
        return False


def latest_model(run_dir):
    cks = sorted(Path(run_dir).glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    return cks[-1] if cks else None


def finish(stage, run_dir, rc, t0):
    run_dir = Path(run_dir)
    ck = latest_model(run_dir)
    info = json.load(open(run_dir / "train_info.json")) if (run_dir / "train_info.json").exists() else {}
    pkg = None
    if ck is not None:
        out = ROOT / "submission" / f"{run_dir.name}_{ck.stem}"
        if run([PY, ROOT / "tools/package_policy.py", run_dir, ck, "--out", out]) == 0:
            pkg = out
    (ROOT / "runs" / f"LATEST_{stage.upper()}.txt").write_text(f"{run_dir}\n{ck}\n")
    banner(f"{stage.upper()} RESULT  ({info.get('status', 'unknown')}, exit code {rc}, {(time.time() - t0) / 60:.1f} min)")
    print(f"  run folder      : {run_dir}")
    print(f"  last checkpoint : {ck}")
    print(f"  policy (ONNX)   : {pkg / 'policy.onnx' if pkg else '-'}")
    print(f"  package folder  : {pkg if pkg else '-'}   (give this folder to evaluators)")
    print(f"  training graph  : {run_dir / 'curves.png'}   (history: {run_dir / 'graphs'}/)")
    print(f"  training log    : {run_dir / 'training_log.csv'}")
    if stage == "stage1" and ck is not None:
        print(f"\n  next -> ./train_stage2.sh ch:{ck}")
    if ck is not None:
        print(f"  eval -> scripts/eval.sh {run_dir} {ck.name} --episodes 200")
    return 0 if ck is not None else 1


def resolve_pose(pose):
    """A pose FOLDER (as handed out, e.g. motion_g1_23dof.npz + .csv + metadata) -> the one motion file in it.
    Returns (file, default motion name). The folder name is used as the motion name."""
    if not pose.is_dir():
        return pose, pose.stem
    for ext in (".npz", ".csv", ".pkl"):
        files = sorted(f for f in pose.glob(f"*{ext}") if not f.name.startswith("."))
        if len(files) == 1:
            print(f"  pose folder {pose.name}/ -> using {files[0].name}", flush=True)
            return files[0], pose.name
        if len(files) > 1:
            sys.exit(f"pose folder {pose} has several {ext} files: {[f.name for f in files]}\n"
                     f"  -> give the file, e.g. pose:{files[0]}")
    sys.exit(f"no motion file (.npz / .csv / .pkl) in folder {pose}")


def convert_pose(pose, a):
    """Convert a raw pose file into motions/processed/<name>.npz (+csv, mp4, report). Pops loader keys out of `a`."""
    pose, default_name = resolve_pose(pose)
    loader_args = []
    for k, flag in LOADER.items():
        if k in a: loader_args += [flag, a.pop(k)]
    if is_processed_npz(pose):
        banner(f"motion already processed: {pose}")
        return pose
    stem = re.sub(r"[^\w.-]", "_", a.pop("motion_name", default_name))
    banner(f"converting pose file {pose}")
    if run([PY, ROOT / "tools/load_motion.py", pose, "--name", stem, *loader_args]) != 0:
        sys.exit("motion conversion FAILED (see the error above)")
    motion = ROOT / "motions/processed" / f"{stem}.npz"
    run([PY, ROOT / "tools/replay_kinematic.py", motion.with_suffix(".csv"), "--out", motion.with_suffix(".mp4"), "--max-seconds", "30"])
    print(f"  replay video: {motion.with_suffix('.mp4')}")
    print(f"MOTION_READY: {motion}", flush=True)
    return motion


def main():
    # `pkill -INT -f stage_cli.py` must stop training like Ctrl-C, also when started in the background
    signal.signal(signal.SIGINT, signal.default_int_handler)
    stage = sys.argv[1]
    a = parse(sys.argv[2:])
    t0 = time.time()
    cfg_path = ROOT / a.pop("config", DEFAULT_CFG.get(stage, ""))
    host = socket.gethostname().split(".")[0]
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    sets = []

    if stage == "convert":
        if "pose" not in a: sys.exit("missing pose:<path to motion file>")
        pose = Path(a.pop("pose")).expanduser().resolve()
        if not pose.exists(): sys.exit(f"pose file not found: {pose}")
        if "name" in a: a["motion_name"] = a.pop("name")
        convert_pose(pose, a)
        sys.exit(0)

    if stage == "stage1":
        if "pose" not in a: sys.exit("missing pose:<path to motion file>   e.g. ./train_stage1.sh pose:/data/motion.csv")
        pose = Path(a.pop("pose")).expanduser().resolve()
        if not pose.exists(): sys.exit(f"pose file not found: {pose}")
        motion = convert_pose(pose, a)
        name = a.pop("name", f"s1_{motion.stem}")
    else:
        if "ch" not in a: sys.exit("missing ch:<stage-1 checkpoint .pt or run folder>   e.g. ./train_stage2.sh ch:runs/s1_x/model_699.pt")
        ch_arg = a.pop("ch")
        if ch_arg == "latest":                     # the checkpoint the last stage-1 run on this machine finished with
            lf = ROOT / "runs" / "LATEST_STAGE1.txt"
            lines = lf.read_text().split() if lf.exists() else []
            if len(lines) < 2: sys.exit(f"ch:latest -> no finished stage-1 run recorded in {lf}")
            ch_arg = lines[1]
            print(f"  ch:latest -> {ch_arg}", flush=True)
        ch = Path(ch_arg).expanduser().resolve()
        if ch.is_dir():
            ck = latest_model(ch)
            if ck is None: sys.exit(f"no model_*.pt in {ch}")
            ch = ck
        if not ch.is_file(): sys.exit(f"checkpoint not found: {ch}")
        src_run = ch.parent
        motions = list(src_run.glob("*.npz"))
        if not motions: sys.exit(f"no motion .npz in the checkpoint's run folder {src_run}")
        motion = motions[0]
        banner(f"STAGE 2 | from checkpoint {ch}\n          motion {motion.name} (taken from the stage-1 run folder)")
        sets += ["training.resume_run=null", f"training.init_checkpoint={ch}"]
        base_name = re.sub(r"_[^_]+_\d{8}-\d{6}$", "", src_run.name)   # drop _<machine>_<timestamp>
        name = a.pop("name", f"s2_{base_name.removeprefix('s1_')}")

    plot_every = int(a.pop("plot_every", 100))
    sets += [f"motions.files=[{motion}]", f"name={name}"]
    for k, v in a.items():
        sets.append(f"{SHORT.get(k, k)}={v}")
    run_dir = ROOT / "runs" / f"{name}_{host}_{ts}"

    banner(f"{stage.upper()} | checking config {cfg_path.relative_to(ROOT)} (dry run)")
    if run([PY, ROOT / "scripts/train_exp.py", cfg_path, "--run-dir", str(run_dir) + "_dryrun", "--dry-run", "--set", *sets]) != 0:
        sys.exit("config check FAILED (see error above) - nothing was trained")
    import shutil; shutil.rmtree(str(run_dir) + "_dryrun", ignore_errors=True)

    graph_note = (f"graph every {plot_every} it -> {run_dir}/curves.png (+ graphs/)" if plot_every > 0 else "graphs off (plot_every:0)")
    banner(f"{stage.upper()} | training -> {run_dir}\n  (Ctrl-C stops cleanly; {graph_note})")
    plotter = start_plotter(run_dir, plot_every)
    rc = run([PY, ROOT / "scripts/train_exp.py", cfg_path, "--run-dir", run_dir, "--machine", host, "--set", *sets])
    stop_plotter(plotter, run_dir)
    sys.exit(finish(stage, run_dir, rc, t0))


if __name__ == "__main__":
    main()
