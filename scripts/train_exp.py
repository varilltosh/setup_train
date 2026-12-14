#!/usr/bin/env python3
"""Train one experiment:  python scripts/train_exp.py configs/experiments/X.yaml [--set a.b=v ...]
Creates runs/<name>_<machine>_<timestamp>/ with resolved config, git hash, pip freeze, machine info,
robot spec, joint names, TensorBoard + CSV logs and checkpoints."""
import argparse, importlib.util, json, os, platform, socket, subprocess, sys, time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import expcfg  # noqa: E402


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        d = out
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(v)
    return out


def sh(cmd, cwd=ROOT):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:
        return f"unavailable: {e}"


def machine_info():
    gpu = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return dict(hostname=socket.gethostname(), platform=platform.platform(), python=sys.version.split()[0],
                gpu=gpu, cpu_count=os.cpu_count(), time=datetime.now().isoformat(timespec="seconds"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--set", nargs="*", help="override, e.g. training.num_envs=512")
    ap.add_argument("--run-dir"); ap.add_argument("--machine", default=socket.gethostname())
    ap.add_argument("--dry-run", action="store_true", help="resolve config + create run dir + build env cfg, do not train")
    a = ap.parse_args()

    cfg = expcfg.load_config(a.config, parse_set(a.set))
    if not cfg["motions"]["files"]:
        sys.exit("motions.files is empty: set the processed .npz path in the experiment yaml (or --set motions.files=[path])")
    motion = Path(cfg["motions"]["files"][0]).expanduser()
    motion = motion if motion.is_absolute() else (ROOT / motion)
    if not motion.is_file():
        sys.exit(f"motion file not found: {motion}")
    resume = expcfg.resolve_resume(cfg)
    if resume is not None:
        src_cfg = resume.parent / "resolved_config.yaml"
        if src_cfg.exists():
            src = yaml.safe_load(open(src_cfg))
            must = [("observations", "history_length"), ("observations", "critic_dr_params"), ("observations", "actor_privileged"),
                    ("training", "actor_hidden"), ("training", "critic_hidden"), ("training", "activation"), ("task",)]
            bad = []
            for k in must:
                a_, b_ = src, cfg
                for kk in k: a_, b_ = a_[kk], b_[kk]
                if a_ != b_: bad.append(f"{'.'.join(k)}: checkpoint run={a_} vs this run={b_}")
            if bad:
                sys.exit("cannot start from this checkpoint, network/observation shape differs:\n  " + "\n  ".join(bad)
                         + "\n  -> set these keys to the checkpoint run's values (e.g. --observations.history_length:0)")

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(a.run_dir) if a.run_dir else ROOT / "runs" / f"{cfg['name']}_{a.machine}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "git_hash.txt").write_text(sh(["git", "rev-parse", "HEAD"]) + ("\n(dirty)\n" if sh(["git", "status", "--porcelain"]) else "\n"))
    (run_dir / "pip_freeze.txt").write_text(sh([sys.executable, "-m", "pip", "freeze"]))
    (run_dir / "machine.json").write_text(json.dumps(machine_info(), indent=1))
    spec = ROOT / "robot_spec.json"
    if spec.exists():
        (run_dir / "robot_spec.json").write_text(spec.read_text())
    from tools.robot_fk import JOINT_NAMES_23
    (run_dir / "joint_names.json").write_text(json.dumps(JOINT_NAMES_23, indent=1))
    import shutil; shutil.copy(motion, run_dir / motion.name)
    print(f"[exp] run dir: {run_dir}\n[exp] motion: {motion}\n[exp] resume/init from: {resume}")

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cfg["gpu"]))
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mjlab, mjlab.tasks, src.tasks  # noqa
    spec_ = importlib.util.spec_from_file_location("unitree_train", ROOT / "third_party/unitree_rl_mjlab/scripts/train.py")
    tr = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(tr)

    task = cfg["task"]
    if cfg["observations"]["actor_privileged"]:
        task = task.replace("-No-State-Estimation", "")
    targs = tr.TrainConfig.from_task(task)
    expcfg.apply_to_mjlab(cfg, targs.env, targs.agent)
    targs.env.commands["motion"].motion_file = str(motion)
    targs.agent.experiment_name = cfg["name"]
    import dataclasses
    targs = dataclasses.replace(targs, video=cfg["training"]["video"])
    if a.dry_run:
        print("[exp] dry-run OK (config resolved, mjlab cfg built)"); return

    if resume is not None:   # loading restores common_step_counter; anchor the DR ramp at the start of THIS run
        from mjlab.rl.runner import MjlabOnPolicyRunner
        from tools import exp_mdp
        _orig_load = MjlabOnPolicyRunner.load
        def _load(self, *args, **kw):
            out = _orig_load(self, *args, **kw)
            exp_mdp.RAMP_T0["steps"] = int(self.env.unwrapped.common_step_counter)
            print(f"[exp] loaded {resume.name}; DR ramp anchored at step {exp_mdp.RAMP_T0['steps']}")
            return out
        MjlabOnPolicyRunner.load = _load
    t0 = time.time(); status = "completed"
    try:
        tr.run_train(task, targs, run_dir, resume)
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception:
        status = "failed"; raise
    finally:
        wall = time.time() - t0
        tcfg = cfg["training"]
        last = sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        iters = int(last[-1].stem.split("_")[1]) if last else 0
        start_iter = int(resume.stem.split("_")[1]) if resume is not None and resume.stem.startswith("model_") else 0
        info = dict(status=status, start_iteration=start_iter, wall_time_s=wall, last_checkpoint=last[-1].name if last else None, iterations_saved=iters,
                    num_envs=tcfg["num_envs"], env_steps_per_s_est=((iters - start_iter) * tcfg["num_envs"] * tcfg["num_steps_per_env"] / wall) if wall and iters else None)
        (run_dir / "train_info.json").write_text(json.dumps(info, indent=1))
        from tools.tb_to_csv import convert
        try: convert(run_dir)
        except Exception as e: print("[exp] csv export failed:", e)
        print("[exp] train_info:", info)


if __name__ == "__main__":
    main()
