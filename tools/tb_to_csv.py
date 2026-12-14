#!/usr/bin/env python3
"""TensorBoard event files in a run dir -> training_log.csv (step, tag columns)."""
import csv, sys
from pathlib import Path


def convert(run_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    run_dir = Path(run_dir)
    evs = sorted(run_dir.glob("events.out.tfevents.*"))
    if not evs:
        return None
    rows, tags = {}, set()
    for ev in evs:
        ea = EventAccumulator(str(ev), size_guidance={"scalars": 0}); ea.Reload()
        for tag in ea.Tags()["scalars"]:
            tags.add(tag)
            for e in ea.Scalars(tag):
                rows.setdefault(e.step, {})[tag] = e.value
    tags = sorted(tags)
    out = run_dir / "training_log.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["iteration"] + tags)
        for step in sorted(rows):
            w.writerow([step] + [rows[step].get(t, "") for t in tags])
    return out


if __name__ == "__main__":
    print(convert(sys.argv[1]))
