#!/usr/bin/env python3
"""Official-evaluator score curve for a run:  python tools/plot_scores.py RUN_DIR  ->  RUN_DIR/score_curve.png
Reads RUN_DIR/committee_scores.csv (written by tools/score_ckpt.py)."""
import csv, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
rows = list(csv.DictReader(open(run / "committee_scores.csv")))
it = lambda r: int(re.findall(r"\d+", r["checkpoint"])[0])
rows = sorted([r for r in rows if it(r) > 0], key=it)          # drop the untrained model_0
x = [it(r) for r in rows]
f = lambda k: [float(r[k]) for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].plot(x, f("total"), "o-", lw=2, color="#2358d6", label="TOTAL")
ax[0].plot(x, f("Baseline"), "o--", lw=1, color="#2a9d8f", label="Baseline")
ax[0].plot(x, f("Practice A"), "o--", lw=1, color="#e9a23b", label="Practice A")
ax[0].plot(x, f("Practice B"), "o--", lw=1, color="#d1495b", label="Practice B")
for xi, yi in zip(x, f("total")): ax[0].annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
ax[0].set_title("Official evaluator score (out of 100)"); ax[0].set_xlabel("training iteration"); ax[0].set_ylim(0, 100); ax[0].grid(alpha=.3); ax[0].legend(loc="lower right")
parts = [("avg_joint", "Joint angles /45", 45, "#2358d6"), ("avg_continuity", "Continuity /20", 20, "#2a9d8f"), ("avg_tilt", "Tilt /15", 15, "#e9a23b"),
         ("avg_contact", "Contact /10", 10, "#8d6cab"), ("avg_slip", "Slip /10", 10, "#d1495b")]
for k, lab, mx, c in parts:
    ax[1].plot(x, [100 * v / mx for v in f(k)], "o-", color=c, label=lab)
ax[1].set_title("Each criterion, % of its maximum"); ax[1].set_xlabel("training iteration"); ax[1].set_ylim(0, 105); ax[1].grid(alpha=.3); ax[1].legend(loc="lower right", fontsize=8)
fig.suptitle(run.name, fontsize=10); fig.tight_layout()
out = run / "score_curve.png"; fig.savefig(out, dpi=110); print(out)
