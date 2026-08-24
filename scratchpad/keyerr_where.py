"""ГДЕ ИМЕННО ПАДАЕТ КЛЮЧ — после сноса умолчаний. Проба, а не догадка."""
import sys, inspect as _insp, collections
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
hits = collections.Counter()

def tr(frame, event, arg):
    if event == "exception":
        exc, val, _ = arg
        co = frame.f_code
        fn = co.co_filename
        if "Baddle" in fn and ".venv" not in fn and "scripts" not in fn and "scratchpad" not in fn:
            hits[(fn.split("Baddle")[-1], frame.f_lineno, co.co_name,
                  exc.__name__ + ": " + str(val)[:40])] += 1
    return tr

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=2)          # ⊙ ТОТ ЖЕ вход, что у `swallowed_probe`
st = th = 0.0
for i in range(2):
    w.step(0.06, steer=st, throttle=th)
    rt.feed_video_frame(w.render(), semantic=w.semantic, nav=float(w.nav_hint()),
                        depth_law=w.depth_law(), skip_recall=True, dt=0.06, thin=False)
for i in range(4):
    w.step(0.06, steer=st, throttle=th)
    fr, sem, nav, law = w.render(), w.semantic, float(w.nav_hint()), w.depth_law()
    sys.settrace(tr)
    try:
        out = rt.feed_video_frame(fr, semantic=sem, nav=nav, depth_law=law, skip_recall=True,
                                  dt=0.06, thin=(i % 3 != 0),
                                  frame_right=(None if i % 3 else w.render_right()))
    finally:
        sys.settrace(None)
    m = out.get("motor") or {}
    st, th = float(m.get("steer", 0.0)), float(m.get("throttle", 0.0))
for (f, ln, fn, key), n in hits.most_common(40):
    if any(x in f for x in ("process", "api", "adapters", "core")):
        print(f"  x{n:3d}  {f}:{ln}  {fn}()  klyuch {key}")
