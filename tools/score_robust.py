#!/usr/bin/env python3
"""Score checkpoints on a HELD-OUT suite of varied conditions (kit/practice-heldout.json) with the committee's runner.
  python tools/score_robust.py RUN_DIR model_500 model_750 ...      (uses RUN_DIR/scores/<ck>/policy.onnx, exported by score_ckpt.py)
Prints mean, 10th percentile, worst environment, and falls of the 21x4 starts. Pick checkpoints by these, not by the 3 practice scenarios."""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; KIT = ROOT / "kit"
run = Path(sys.argv[1]).resolve(); suite = KIT / os.environ.get("SUITE", "practice-heldout.json")
for ck in sys.argv[2:]:
    onnx = run / "scores" / ck / "policy.onnx"; out = Path(tempfile.mkdtemp(prefix="rob_"))
    r = subprocess.run([str(KIT / ".venv/bin/python"), "runner.py", "run", "--onnx", str(onnx), "--suite", str(suite), "--out", str(out / "o"), "--environment-workers", "3"],
                       cwd=KIT, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin"})
    sj = out / "o" / "score.json"
    if not sj.exists(): print(ck, "failed", (r.stdout + r.stderr)[-300:]); continue
    d = json.loads(sj.read_text()); t = np.array([e["technical"] for e in d["environments"]])
    falls = sum(s["stop_reason"] != "clip_complete" for e in d["environments"] for s in e["starts"]); n = sum(len(e["starts"]) for e in d["environments"])
    worst = min(d["environments"], key=lambda e: e["technical"])
    print(f"{ck:11s} {suite.stem.upper()} mean {t.mean():5.1f}   p10 {np.percentile(t,10):5.1f}   worst {t.min():5.1f} ({worst['environment']})   falls {falls}/{n}   envs>=80: {(t>=80).sum()}/{len(t)}")
