#!/usr/bin/env python3
"""Web front-end for the training pipeline. Standard library only (no new packages).

  ./web.sh                      # http://127.0.0.1:8000   (logs also stream in THIS terminal)
  ./web.sh --port 8080 --host 0.0.0.0   # reachable from other machines (no login! trusted network only)

The page never trains by itself: every button runs the same command-line tools you can run by hand
(tools/stage_cli.py -> load_motion.py / train_exp.py / package_policy.py). One job at a time (one GPU).
"""
import argparse, io, json, mimetypes, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import yaml  # noqa: E402

UPLOADS = ROOT / "uploads"
PROCESSED = ROOT / "motions" / "processed"
RUNS = ROOT / "runs"
SUBMISSION = ROOT / "submission"
LOGDIR = ROOT / "logs" / "web"
MAX_UPLOAD = 1 << 30
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
FILE_ROOTS = [PROCESSED, UPLOADS, RUNS, SUBMISSION]
# keys the user cannot edit in the form (handled by dedicated controls or irrelevant)
HIDDEN = {"stage", "motions.files", "training.resume_run", "training.init_checkpoint"}
HIDDEN_PREFIX = ("motions.loader.",)
# keys that must equal the stage-1 run's values or the checkpoint cannot be loaded (see scripts/train_exp.py)
LOCKED_IN_STAGE2 = ["task", "observations.history_length", "observations.critic_dr_params", "observations.actor_privileged",
                    "training.actor_hidden", "training.critic_hidden", "training.activation"]
MAIN_KEYS = ["training.max_iterations", "training.num_envs", "training.seed", "training.save_interval", "training.learning_rate"]
DEFAULT_CFG = {"stage1": "configs/experiments/stage1_default.yaml", "stage2": "configs/experiments/stage2_robust.yaml"}


def log(msg):
    print(f"[web {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ schema
def comment_rows():
    """path -> (default text, comment) from configs/base.yaml inline comments (same parser idea as gen_config_ref)."""
    stack, out = [], {}
    for raw in open(ROOT / "configs" / "base.yaml"):
        line = raw.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        ind = len(line) - len(line.lstrip())
        m = re.match(r"\s*([A-Za-z0-9_]+):\s*(.*)$", line)
        if not m:
            continue
        key, rest = m.group(1), m.group(2)
        while stack and stack[-1][0] >= ind:
            stack.pop()
        val, com = (rest.split("  #", 1) + [""])[:2] if "  #" in rest else (rest, "")
        if not com and "#" in rest:
            val, com = rest.split("#", 1)
        path = ".".join([s[1] for s in stack] + [key])
        out[path] = com.strip()
        if val.strip() == "":
            stack.append((ind, key))
    return out


def flatten(d, prefix=""):
    for k, v in d.items():
        p = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            yield from flatten(v, p + ".")
        else:
            yield p, v


def help_for(path, comments):
    parts = path.split(".")
    while parts:
        c = comments.get(".".join(parts))
        if c:
            return c
        parts.pop()
    return ""


def build_schema(stage):
    import expcfg
    cfg = expcfg.load_config(ROOT / DEFAULT_CFG[stage])
    comments = comment_rows()
    fields = []
    for path, val in flatten(cfg):
        if path in HIDDEN or path == "name" or path.startswith(HIDDEN_PREFIX):
            continue
        h = help_for(path, comments)
        choices = {"training.lr_schedule": ["adaptive", "fixed"]}.get(path)
        m = None if choices else re.match(r"^([\w.\-]+(?:\s*\|\s*[\w.\-]+)+)", h)
        if m:
            choices = [c.strip() for c in m.group(1).split("|")]
        fields.append(dict(path=path, default=val, help=h, choices=choices,
                           group=path.split(".")[0] if "." in path else "general", main=path in MAIN_KEYS))
    fields.sort(key=lambda f: (not f["main"], MAIN_KEYS.index(f["path"]) if f["main"] else 0))
    return dict(stage=stage, fields=fields, locked=LOCKED_IN_STAGE2 if stage == "stage2" else [], default_name=cfg["name"])


# ------------------------------------------------------------------------------------------------ jobs
class Job:
    """One subprocess at a time. Output goes to a log file, to this terminal, and into a parsed progress dict."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.proc = None
        self.info = dict(id=0, kind=None, status="idle", title="", cmd="", started=None, ended=None, phase="", run_dir=None, motion=None,
                         it=None, total=None, start_it=0, reward=None, ep_len=None, eta=None, steps_s=None, result={}, rc=None,
                         log_file=None, series=[])

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, kind, title, cmd, start_it=0):
        with self.lock:
            if self.running():
                raise RuntimeError("a job is already running (one GPU, one job at a time). Stop it first.")
            LOGDIR.mkdir(parents=True, exist_ok=True)
            jid = self.info["id"] + 1
            lf = LOGDIR / f"job_{time.strftime('%Y%m%d-%H%M%S')}_{kind}.log"
            self.reset()
            self.info.update(id=jid, kind=kind, status="running", title=title, cmd=" ".join(map(str, cmd)), started=time.time(),
                             log_file=str(lf), start_it=start_it)
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            self.proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                         bufsize=1, text=True, errors="replace", start_new_session=True,
                                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
            log(f"job {jid} started: {title}\n   $ {self.info['cmd']}")
            threading.Thread(target=self._pump, args=(self.proc, lf), daemon=True).start()
            return jid

    def _pump(self, proc, lf):
        with open(lf, "w") as f:
            for raw in proc.stdout:
                f.write(raw); f.flush()
                sys.stdout.write(raw); sys.stdout.flush()          # keep the terminal as chatty as ./train_stage1.sh
                self._parse(ANSI.sub("", raw).rstrip("\n"))
        rc = proc.wait()
        with self.lock:
            i = self.info
            i["rc"], i["ended"] = rc, time.time()
            i["status"] = "stopped" if i.get("stopping") else ("done" if rc == 0 else "failed")
            if i["kind"] in ("stage1", "stage2") and i["status"] == "done":
                i["phase"] = "finished"
            if i["kind"] == "convert" and i["status"] == "done":
                i["phase"] = "motion ready"
            if rc == 0 and not i.get("stopping") and i["total"]:
                i["it"] = i["total"]
        log(f"job {i['id']} {i['status']} (exit {rc})")

    def _parse(self, line):
        i = self.info
        m = re.search(r"STAGE\d? \| (.*)", line)
        if m and "training ->" not in line:
            i["phase"] = m.group(1)[:80]
        m = re.search(r"STAGE\d? \| training -> (\S+)", line)
        if m:
            i["run_dir"] = m.group(1); i["phase"] = "training"
        m = re.search(r"STAGE\d? \| motion already processed|converting pose file", line)
        if m:
            i["phase"] = "converting motion"
        if "MOTION_READY:" in line:
            i["motion"] = line.split("MOTION_READY:", 1)[1].strip()
        m = re.search(r"Learning iteration (\d+)/(\d+)", line)
        if m:
            i["it"], i["total"] = int(m.group(1)), int(m.group(2)); i["phase"] = "training"
        m = re.search(r"Mean reward:\s*(-?[\d.]+(?:e-?\d+)?)", line)
        if m:
            i["reward"] = float(m.group(1))
        m = re.search(r"Mean episode length:\s*([\d.]+)", line)
        if m:
            i["ep_len"] = float(m.group(1))
            if i["it"] is not None and i["reward"] is not None:
                ser = i["series"]
                ser.append([i["it"], i["reward"], i["ep_len"]])
                if len(ser) > 1500:
                    del ser[::2]
        m = re.search(r"ETA:\s*([\d:]+)", line)
        if m:
            i["eta"] = m.group(1)
        m = re.search(r"Steps per second:\s*(\d+)", line)
        if m:
            i["steps_s"] = int(m.group(1))
        for key, label in (("run folder", "run_dir_final"), ("last checkpoint", "checkpoint"), ("policy (ONNX)", "onnx"),
                           ("package folder", "package"), ("training log", "training_log")):
            m = re.match(rf"\s*{re.escape(key)}\s*:\s*(\S+)", line)
            if m:
                i["result"][label] = m.group(1)
        m = re.match(r"\s*next -> (.*)", line)
        if m:
            i["result"]["next"] = m.group(1)

    def stop(self):
        """Ctrl-C equivalent. stage_cli forwards it to training, which saves logs. Escalates if nothing happens."""
        with self.lock:
            if not self.running():
                return False
            self.info["stopping"] = True
            proc = self.proc
            log(f"job {self.info['id']}: stop requested (SIGINT: checkpoints and logs are kept)")
            proc.send_signal(signal.SIGINT)

        def escalate():
            for wait, sig, name in ((40, signal.SIGTERM, "SIGTERM"), (15, signal.SIGKILL, "SIGKILL")):
                for _ in range(wait * 2):
                    if proc.poll() is not None:
                        return
                    time.sleep(0.5)
                log(f"job did not stop in {wait}s, sending {name} to its process group")
                try:
                    os.killpg(proc.pid, sig)
                except Exception:
                    pass
        threading.Thread(target=escalate, daemon=True).start()
        return True

    def snapshot(self):
        with self.lock:
            i = dict(self.info)
            i["result"] = dict(i["result"])
            i["series"] = list(i["series"][-600:])
        i["elapsed"] = (i["ended"] or time.time()) - i["started"] if i["started"] else 0
        if i["it"] is not None and i["total"]:
            span = max(1, i["total"] - i["start_it"])
            i["pct"] = max(0.0, min(100.0, 100.0 * (i["it"] - i["start_it"]) / span))
        else:
            i["pct"] = 100.0 if i["status"] == "done" else 0.0
        return i


JOB = Job()


# ------------------------------------------------------------------------------------------------ helpers
_gpu_cache = {"t": 0, "v": None}


def gpu_info():
    if time.time() - _gpu_cache["t"] < 2:
        return _gpu_cache["v"]
    v = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout.strip().splitlines()
        v = []
        for line in out:
            n, mu, mt, ut = [x.strip() for x in line.split(",")]
            v.append(dict(name=n, mem_used=int(mu), mem_total=int(mt), util=int(ut)))
    except Exception:
        v = None
    _gpu_cache.update(t=time.time(), v=v)
    return v


def safe_name(n):
    n = re.sub(r"[^\w.\-]", "_", os.path.basename(n))
    return n.lstrip(".") or "upload"


def under(path, roots):
    p = Path(path).resolve()
    return any(p == r.resolve() or r.resolve() in p.parents for r in roots)


def ckpt_num(p):
    m = re.match(r"model_(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def list_motions():
    out = []
    for npz in sorted(PROCESSED.glob("*.npz"), key=lambda p: -p.stat().st_mtime):
        rep = npz.with_suffix(".report.json")
        d = {}
        if rep.exists():
            try:
                r = json.load(open(rep))
                d = dict(frames=r.get("frames_out"), duration_s=r.get("duration_s"), fps_in=r.get("fps_in"), quat_order=r.get("quat_order"))
            except Exception:
                pass
        out.append(dict(name=npz.stem, path=str(npz), mtime=npz.stat().st_mtime, has_video=npz.with_suffix(".mp4").exists(), **d))
    return out


def list_runs():
    out = []
    if not RUNS.exists():
        return out
    cur = JOB.snapshot()
    for d in sorted([p for p in RUNS.iterdir() if p.is_dir()], key=lambda p: -p.stat().st_mtime):
        cks = sorted(d.glob("model_*.pt"), key=ckpt_num)
        if not cks and not (d / "resolved_config.yaml").exists():
            continue
        info = {}
        if (d / "train_info.json").exists():
            try: info = json.load(open(d / "train_info.json"))
            except Exception: pass
        cfg = {}
        if (d / "resolved_config.yaml").exists():
            try: cfg = yaml.safe_load(open(d / "resolved_config.yaml")) or {}
            except Exception: pass
        is_live = cur["status"] == "running" and cur.get("run_dir") and Path(cur["run_dir"]).resolve() == d.resolve()
        last_reward = None
        tl = d / "training_log.csv"
        if tl.exists():
            try:
                import csv
                rows = list(csv.DictReader(open(tl)))
                if rows:
                    v = float(rows[-1].get("Train/mean_reward", "nan"))
                    last_reward = v if v == v and abs(v) != float("inf") else None
            except Exception:
                pass
        ev = None
        if (d / "eval" / "summary.json").exists():
            try:
                s = json.load(open(d / "eval" / "summary.json"))
                ev = s.get("headline", s) if isinstance(s, dict) else None
            except Exception:
                pass
        out.append(dict(name=d.name, path=str(d), mtime=d.stat().st_mtime, stage=cfg.get("stage"), status="running" if is_live else info.get("status", "incomplete"),
                        checkpoints=[c.name for c in cks], last_checkpoint=cks[-1].name if cks else None, num_envs=(cfg.get("training") or {}).get("num_envs"),
                        motion=Path((cfg.get("motions") or {}).get("files", [""])[0] or "").stem, last_reward=last_reward, eval=ev,
                        packages=sorted(p.name for p in SUBMISSION.glob(d.name + "_model_*")) if SUBMISSION.exists() else []))
    return out


def ckpt_info(path):
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        cks = sorted(p.glob("model_*.pt"), key=ckpt_num)
        if not cks:
            raise ValueError(f"no model_*.pt in {p}")
        p = cks[-1]
    if not p.is_file():
        raise ValueError(f"checkpoint not found: {p}")
    run = p.parent
    cfg_path = run / "resolved_config.yaml"
    locked, note = {}, None
    if cfg_path.exists():
        src = yaml.safe_load(open(cfg_path))
        for k in LOCKED_IN_STAGE2:
            v = src
            for kk in k.split("."):
                v = v[kk]
            locked[k] = v
    else:
        note = "no resolved_config.yaml next to this checkpoint: network settings cannot be checked automatically"
    motions = list(run.glob("*.npz"))
    return dict(checkpoint=str(p), run=str(run), iteration=ckpt_num(p), locked=locked, note=note, motion=motions[0].name if motions else None)


def zip_dir(src, arc_root=None):
    tmp = tempfile.NamedTemporaryFile(prefix="dl_", suffix=".zip", delete=False)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path(src).rglob("*")):
            if f.is_file():
                z.write(f, Path(arc_root or Path(src).name) / f.relative_to(src))
    tmp.close()
    return tmp.name


def make_package(run, ckpt):
    out = SUBMISSION / f"{run.name}_{Path(ckpt).stem}"
    if not (out / "policy.onnx").exists():
        r = subprocess.run([sys.executable, str(ROOT / "tools/package_policy.py"), str(run), str(run / ckpt), "--out", str(out)],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("packaging failed:\n" + (r.stdout + r.stderr)[-1500:])
    return out


_defaults = {}


def coerce(kind, params):
    """JSON from the browser has no int/float distinction (1.0 -> 1). Restore the type of the default."""
    if kind not in ("stage1", "stage2"):
        return params
    if kind not in _defaults:
        _defaults[kind] = {f["path"]: f["default"] for f in build_schema(kind)["fields"]}
    out = {}
    for k, v in params.items():
        if k not in _defaults[kind]:
            raise ValueError(f"unknown setting {k!r}")
        d = _defaults[kind][k]
        if isinstance(d, float) and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        elif isinstance(d, list) and isinstance(v, list) and len(d) == len(v):
            v = [float(x) if isinstance(a, float) and isinstance(x, int) and not isinstance(x, bool) else x for a, x in zip(d, v)]
        elif isinstance(d, int) and not isinstance(d, bool) and isinstance(v, float) and v.is_integer():
            v = int(v)
        out[k] = v
    return out


def build_cmd(kind, body):
    """Translate the page's JSON into the same command line a user would type."""
    py = sys.executable
    cli = str(ROOT / "tools/stage_cli.py")
    args = []
    params = coerce(kind, body.get("params") or {})
    for k, v in params.items():
        if not re.match(r"^[A-Za-z_][\w.]*$", k):
            raise ValueError(f"bad key {k!r}")
        args.append(f"--{k}:{json.dumps(v)}")
    if body.get("name"):
        args.append(f"--name:{safe_name(body['name'])}")
    if kind == "convert":
        f = Path(body["file"])
        if not f.is_file():
            raise ValueError(f"pose file not found on this machine: {f}")
        extra = []
        for k in ("fps", "quat", "cutoff", "pad_start", "pad_end", "ground"):
            if body.get(k) not in (None, "", "auto"):
                extra.append(f"--{k}:{body[k]}")
        if body.get("name"):
            return [py, cli, "convert", f"pose:{f}", f"--name:{safe_name(body['name'])}"] + extra, 0
        return [py, cli, "convert", f"pose:{f}"] + extra, 0
    if kind == "stage1":
        m = Path(body["motion"])
        if not m.is_file():
            raise ValueError(f"motion not found: {m}")
        return [py, cli, "stage1", f"pose:{m}"] + args, 0
    if kind == "stage2":
        info = ckpt_info(body["checkpoint"])
        return [py, cli, "stage2", f"ch:{info['checkpoint']}"] + args, max(info["iteration"], 0)
    raise ValueError("unknown job kind")


# ------------------------------------------------------------------------------------------------ http
class Handler(BaseHTTPRequestHandler):
    server_version = "g1web/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):      # keep the terminal for training output
        pass

    # --- plumbing
    def _json(self, obj, code=200):
        data = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _err(self, msg, code=400):
        self._json(dict(error=str(msg)), code)

    def _host_ok(self):
        if self.server.open_host:
            return True
        h = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        return h in ("localhost", "127.0.0.1", "::1")

    def _send_file(self, path, download_name=None, delete_after=False):
        path = Path(path)
        size = path.stat().st_size
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range")
        if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1); code = 206
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk); left -= len(chunk)
        finally:
            if delete_after:
                try: os.unlink(path)
                except OSError: pass

    # --- GET
    def do_GET(self):
        if not self._host_ok():
            return self._err("bad Host header", 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send_file(Path(__file__).parent / "index.html")
            if u.path == "/api/status":
                return self._json(dict(job=JOB.snapshot(), gpu=gpu_info(), host=os.uname().nodename, root=str(ROOT)))
            if u.path == "/api/schema":
                return self._json(build_schema(q.get("stage", "stage1")))
            if u.path == "/api/motions":
                return self._json(list_motions())
            if u.path == "/api/motion":
                npz = PROCESSED / (safe_name(q["name"]) + ".npz")
                rep = json.load(open(npz.with_suffix(".report.json"))) if npz.with_suffix(".report.json").exists() else {}
                return self._json(dict(name=npz.stem, path=str(npz), report=rep, video=f"/files/motions/processed/{npz.stem}.mp4" if npz.with_suffix(".mp4").exists() else None))
            if u.path == "/api/runs":
                return self._json(list_runs())
            if u.path == "/api/ckpt":
                return self._json(ckpt_info(q["path"]))
            if u.path == "/api/log":
                lf = JOB.snapshot().get("log_file")
                if not lf or not Path(lf).exists():
                    return self._json(dict(text="", offset=0))
                off = int(q.get("offset", 0))
                with open(lf, "rb") as f:
                    f.seek(off)
                    data = f.read(512 * 1024)
                return self._json(dict(text=ANSI.sub("", data.decode(errors="replace")), offset=off + len(data), file=lf))
            if u.path.startswith("/files/"):
                p = (ROOT / unquote(u.path[len("/files/"):])).resolve()
                if not (p.is_file() and under(p, FILE_ROOTS)):
                    return self._err("not found", 404)
                return self._send_file(p)
            if u.path == "/api/download":
                what = q.get("what")
                run = RUNS / safe_name(q.get("run", ""))
                if not run.is_dir():
                    return self._err("run not found", 404)
                if what == "package":
                    ck = q.get("ckpt") or (sorted(run.glob("model_*.pt"), key=ckpt_num) or [None])[-1]
                    if ck is None:
                        return self._err("run has no checkpoint", 404)
                    pkg = make_package(run, Path(ck).name)
                    return self._send_file(zip_dir(pkg, pkg.name), f"{pkg.name}.zip", delete_after=True)
                if what == "run":
                    return self._send_file(zip_dir(run, run.name), f"{run.name}.zip", delete_after=True)
                return self._err("what must be package|run")
            self._err("not found", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # report instead of dropping the connection
            log(f"GET {u.path} failed: {e!r}")
            try: self._err(e, 500)
            except Exception: pass

    # --- POST
    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-Requested-With") != "g1web":
            return self._err("forbidden", 403)
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/upload":
                n = int(self.headers.get("Content-Length", 0))
                if n <= 0 or n > MAX_UPLOAD:
                    return self._err("empty or too large upload", 413)
                UPLOADS.mkdir(exist_ok=True)
                dest = UPLOADS / safe_name(q.get("name", "pose"))
                left = n
                with open(dest, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            raise IOError("upload interrupted")
                        f.write(chunk); left -= len(chunk)
                log(f"uploaded {dest.name} ({n / 1e6:.1f} MB)")
                return self._json(dict(path=str(dest), size=n))
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/stop":
                return self._json(dict(stopped=JOB.stop()))
            if u.path in ("/api/convert", "/api/stage1", "/api/stage2"):
                kind = u.path.rsplit("/", 1)[1]
                cmd, start_it = build_cmd(kind, body)
                title = {"convert": f"convert {Path(body.get('file', '')).name}", "stage1": f"Stage 1 on {Path(body.get('motion', '')).stem}",
                         "stage2": f"Stage 2 from {Path(body.get('checkpoint', '')).name}"}[kind]
                jid = JOB.start(kind, title, cmd, start_it)
                return self._json(dict(job=jid, cmd=" ".join(map(str, cmd))))
            self._err("not found", 404)
        except RuntimeError as e:
            self._err(e, 409)
        except Exception as e:
            log(f"POST {u.path} failed: {e!r}")
            self._err(e, 400)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    for d in (UPLOADS, LOGDIR):
        d.mkdir(parents=True, exist_ok=True)
    srv = Server((a.host, a.port), Handler)
    srv.open_host = a.host not in ("127.0.0.1", "localhost", "::1")
    log(f"serving http://{a.host}:{a.port}   (project: {ROOT})")
    if srv.open_host:
        log("WARNING: listening on a non-local address and there is NO login. Use only on a trusted network.")
    else:
        log("local only. From a laptop use an SSH tunnel:  ssh -L %d:localhost:%d <vm>   then open http://localhost:%d" % (a.port, a.port, a.port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
        if JOB.running():
            log("Ctrl-C: stopping the running job cleanly (checkpoints are kept)...")
            JOB.stop()
            for _ in range(180):
                if not JOB.running():
                    break
                time.sleep(0.5)
        log("bye")


if __name__ == "__main__":
    main()
