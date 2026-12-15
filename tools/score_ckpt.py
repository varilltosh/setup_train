#!/usr/bin/env python3
"""Score checkpoints with the ORGANIZERS' evaluator (kit/runner.py, pilot-checker-v8) - no portal attempts used.

  python tools/score_ckpt.py RUN_DIR                 # newest checkpoint not scored yet
  python tools/score_ckpt.py RUN_DIR --all           # every checkpoint not scored yet
  python tools/score_ckpt.py RUN_DIR --ckpt model_500.pt [--ckpt ...]
  python tools/score_ckpt.py RUN_DIR --watch 600     # keep scoring new checkpoints every 600 s

Per checkpoint: RUN_DIR/scores/<ckpt>/{policy.onnx,score.json,evaluator.log,replay.mp4}; one line appended to RUN_DIR/committee_scores.csv.
The portal uses private seeds, so expect the real score to differ a little from this local one."""
import argparse, csv, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "kit"
KPY = KIT / ".venv" / "bin" / "python"


def ckpts(run):
    return sorted(run.glob("model_*.pt"), key=lambda p: int(re.findall(r"model_(\d+)", p.name)[0]))


def score_one(run, ck):
    out = run / "scores" / ck.stem
    out.mkdir(parents=True, exist_ok=True)
    onnx = out / "policy.onnx"
    r = subprocess.run([sys.executable, str(ROOT / "tools/export_policy.py"), str(run), str(ck), "--out-name", "policy"], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        print("export failed:", r.stderr[-800:]); return None
    (run / "policy.onnx").replace(onnx)
    (run / "policy_meta.json").replace(out / "policy_meta.json")
    env = {"PATH": "/usr/bin:/bin"}
    v = subprocess.run([str(KPY), "runner.py", "validate", "--onnx", str(onnx)], cwd=KIT, capture_output=True, text=True, env=env)
    if "validated" not in v.stdout:
        print(f"{ck.name}: REJECTED by validator: {v.stdout.strip() or v.stderr[-400:]}"); return None
    run_out = out / "eval"
    if run_out.exists():
        import shutil; shutil.rmtree(run_out)
    r = subprocess.run(["bash", "test_submission.sh", "--onnx", str(onnx), "--out", str(run_out)], cwd=KIT, capture_output=True, text=True, env=env)
    sj = run_out / "score.json"
    if not sj.exists():
        print(f"{ck.name}: evaluator failed:\n{(r.stdout + r.stderr)[-800:]}"); return None
    d = json.loads(sj.read_text())
    for f in ("score.json", "evaluator.log", "replay.mp4"):
        if (run_out / f).exists(): (run_out / f).replace(out / f)
    shutil_rm = __import__("shutil").rmtree; shutil_rm(run_out, ignore_errors=True)
    envs = {e["environment"]: e for e in d["environments"]}
    row = dict(checkpoint=ck.name, total=round(d["technical"], 2))
    for k in ("Baseline", "Practice A", "Practice B"):
        e = envs.get(k)
        row[k] = round(e["technical"], 2) if e else None
        row[k + "_done"] = f"{sum(s['completed_frames'] for s in e['starts'])}/{sum(s['total_frames'] for s in e['starts'])}" if e else None
    m = {w: round(sum(e["metrics"][w] for e in d["environments"]) / len(d["environments"]), 2) for w in d["weights"]}
    row.update({f"avg_{w}": m[w] for w in m})
    falls = sum(s["stop_reason"] != "clip_complete" for e in d["environments"] for s in e["starts"])
    row["falls_of_12x3"] = f"{falls}/36"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--ckpt", action="append"); ap.add_argument("--all", action="store_true"); ap.add_argument("--watch", type=int, default=0)
    a = ap.parse_args()
    run = Path(a.run).resolve()
    csvp = run / "committee_scores.csv"
    while True:
        done = set()
        if csvp.exists():
            done = {r["checkpoint"] for r in csv.DictReader(open(csvp))}
        todo = [run / c for c in a.ckpt] if a.ckpt else ([c for c in ckpts(run) if c.name not in done] if a.all or a.watch else ckpts(run)[-1:])
        todo = [c for c in todo if c.name not in done or a.ckpt]
        for ck in todo:
            row = score_one(run, ck)
            if row is None: continue
            new = not csvp.exists()
            with open(csvp, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row));
                if new: w.writeheader()
                w.writerow(row)
            print(f"{row['checkpoint']:<14} TOTAL {row['total']:6.2f}   baseline {row['Baseline']}  A {row['Practice A']}  B {row['Practice B']}   "
                  f"joint {row['avg_joint']}/45 cont {row['avg_continuity']}/20 tilt {row['avg_tilt']}/15 contact {row['avg_contact']}/10 slip {row['avg_slip']}/10   falls {row['falls_of_12x3']}", flush=True)
        if not a.watch: break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
