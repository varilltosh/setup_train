#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
# Keep results from different policies in separate directories.
.venv/bin/python - "$@" <<'PY_FRESH'
from pathlib import Path
import argparse, sys
p=argparse.ArgumentParser(allow_abbrev=False)
p.add_argument('--out', default='run_check', type=Path)
args,_=p.parse_known_args()
if any((args.out/n).exists() for n in ('score.json','evaluator.log','replay.mp4','rejected.json','private.json')):
    sys.exit("Existing evaluation files found. Choose a fresh --out directory for each run.")
PY_FRESH
.venv/bin/python check_ground.py
.venv/bin/python runner.py run "$@"
.venv/bin/python - "$@" <<'PY'
import argparse, json, pathlib
p=argparse.ArgumentParser()
p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('run_check'))
args,_=p.parse_known_args()
d=json.loads((args.out/'score.json').read_bytes())
print(f"{d['lineage']['round']}  {d['reference_label']}  {d['technical']:.2f} / 100")
for e in d['environments']:
    print(f"{e['environment']:<12} {e['technical']:6.2f}", '   '.join(f"{a['start_tick']/40:g}s {a['technical']:.2f} {a['stop_reason']}" for a in e['starts']))
print(args.out/'score.json')
PY