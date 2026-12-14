"""Environment smoke tests. Exit non-zero on any failure."""
import os, sys, tempfile

ok = True
def check(name, fn):
    global ok
    try:
        print(f"  [PASS] {name}: {fn()}")
    except Exception as e:
        ok = False
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")

def t_torch():
    import torch
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    return f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB"
def t_mj():
    import mujoco; return f"mujoco {mujoco.__version__} @ {mujoco.__file__}"
def t_warp():
    import mujoco_warp, warp
    return f"mujoco_warp {getattr(mujoco_warp,'__version__','?')}, warp {warp.__version__}"
def t_ort():
    import onnxruntime as ort; return f"onnxruntime {ort.__version__} providers={ort.get_available_providers()}"
def t_render():
    import mujoco, numpy as np, imageio
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><light pos='0 0 3'/><geom type='plane' size='2 2 .1'/><body pos='0 0 .5'><freejoint/><geom type='sphere' size='.2' rgba='1 0 0 1'/></body></worldbody></mujoco>")
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 240, 320); r.update_scene(d); img = r.render(); r.close()
    out = os.path.join(tempfile.gettempdir(), "smoke_render.png"); imageio.imwrite(out, img)
    assert img.std() > 1, "blank image"
    return f"MUJOCO_GL={os.environ.get('MUJOCO_GL')} -> {out}"
def t_task():
    import mjlab.tasks, src.tasks  # noqa: registers tasks
    from mjlab.tasks.registry import list_tasks
    tasks = list_tasks()
    want = "Unitree-G1-23DOF-Tracking-No-State-Estimation"
    assert want in tasks, f"{want} not registered; have {[t for t in tasks if 'G1' in t]}"
    return want + " registered"

for n, f in [("torch+cuda", t_torch), ("mujoco", t_mj), ("mujoco_warp/warp", t_warp), ("onnxruntime", t_ort), ("headless render", t_render), ("g1 23dof tracking task", t_task)]:
    check(n, f)
sys.exit(0 if ok else 1)
