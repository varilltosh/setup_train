#!/usr/bin/env python3
"""Rank checkpoints/runs from their eval headlines.
  python eval/select_best.py runs_folder [--nominal-min 0.99] [--rand-min 0.95]
Gate: success_nominal >= 99% AND success_randomized >= 95%.  Then lowest MPJPE (randomized), then lowest jerk."""
import argparse, json
from pathlib import Path


def collect(root):
    rows = []
    for hp in sorted(Path(root).glob("**/eval/ckpts/*/headline.json")):
        H = json.load(open(hp)); run = hp.parents[3]
        H["run"] = run.name; H["path"] = str(hp.parents[0]); rows.append(H)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--nominal-min", type=float, default=0.99); ap.add_argument("--rand-min", type=float, default=0.95)
    a = ap.parse_args()
    rows = collect(a.root)
    if not rows: raise SystemExit("no eval headlines found (run scripts/eval.sh first)")
    ok = lambda h: (h["success_nominal"] or 0) >= a.nominal_min and (h["success_randomized"] or 0) >= a.rand_min
    key = lambda h: (h.get("mpjpe_mm_randomized", 1e9), h.get("jerk_randomized", 1e9))
    passing = sorted([h for h in rows if ok(h)], key=key)
    failing = sorted([h for h in rows if not ok(h)], key=lambda h: (-(h["success_randomized"] or 0), -(h["success_nominal"] or 0), *key(h)))
    fmt = lambda h: f"{h['run']:<48} {h['checkpoint']:<14} nom={h['success_nominal']:.3f} rnd={h['success_randomized']:.3f} mpjpe={h.get('mpjpe_mm_randomized', float('nan')):7.1f}mm jerk={h.get('jerk_randomized', float('nan')):9.0f}"
    print(f"PASS gate (nominal>={a.nominal_min}, randomized>={a.rand_min}): {len(passing)}")
    for i, h in enumerate(passing): print(f" {i + 1:>2}. {fmt(h)}")
    print(f"FAIL gate: {len(failing)}")
    for h in failing[:15]: print(f"     {fmt(h)}")
    best = passing[0] if passing else (failing[0] if failing else None)
    if best:
        print(("\nBEST: " if passing else "\nNO CHECKPOINT PASSES THE GATE; closest: ") + f"{best['run']} / {best['checkpoint']}")
        print("  onnx:", Path(best["path"]).parents[2] / f"policy_{Path(best['checkpoint']).stem}.onnx")


if __name__ == "__main__":
    main()
