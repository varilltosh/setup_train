#!/usr/bin/env python3
"""Generate the config-key reference table from configs/base.yaml (values + inline comments)
and inject it into RUNBOOK.md between <!-- CONFIG_REF_START --> / <!-- CONFIG_REF_END -->."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows():
    stack, out = [], []
    for raw in open(ROOT / "configs" / "base.yaml"):
        line = raw.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"): continue
        ind = len(line) - len(line.lstrip())
        m = re.match(r"\s*([A-Za-z0-9_]+):\s*(.*)$", line)
        if not m: continue
        key, rest = m.group(1), m.group(2)
        while stack and stack[-1][0] >= ind: stack.pop()
        val, _, com = rest.partition("  #") if "  #" in rest else (rest, "", "")
        if "#" in rest and not com: val, _, com = rest.partition("#")
        val, com = val.strip(), com.strip()
        path = ".".join([s[1] for s in stack] + [key])
        if val == "":
            stack.append((ind, key)); continue
        out.append((path, val, com))
        if val.startswith("{") and False: pass
    return out


def table():
    lines = ["| key | default | meaning |", "|---|---|---|"]
    for p, v, c in rows():
        lines.append(f"| `{p}` | `{v}` | {c.replace('|', '/')} |")
    return "\n".join(lines)


if __name__ == "__main__":
    t = table()
    if len(sys.argv) > 1:
        f = Path(sys.argv[1]); s = f.read_text()
        a, b = "<!-- CONFIG_REF_START -->", "<!-- CONFIG_REF_END -->"
        i, j = s.index(a) + len(a), s.index(b)
        f.write_text(s[:i] + "\n" + t + "\n" + s[j:]); print("injected", len(rows()), "keys into", f)
    else:
        print(t)
