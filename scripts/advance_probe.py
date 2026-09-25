"""advance_probe — ③ прибор без бара: где стоит ход тела, прочитанный глазом, против истины позы — вершина оседания
population (`InnerEye._settle`) and the peak of a FINE landscape, per step, by true speed band. Replays the first N frames
of carla_live20 through the tract, wrapping `InnerEye.step` to also score a fine grid of candidates on the field before the
step (the step is one record on the device: the landscape is asked again, `InnerEye._advance_land`)."""
import os, sys, time
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from utils.determinism import pin
pin()
from utils.recording import open_set, POSE_COLS
from api.runtime import Runtime
import adapters.inner_eye as ie
from adapters.eye import _torch

N = int(os.environ.get("N_FRAMES", 700))
rec = open_set()
P = rec.poses; times = rec.t[:rec.n]
ix_x, ix_y = POSE_COLS.index("x"), POSE_COLS.index("y")
rows = []          # (i, v_true, adv_true_bl, vertex_bl, fine_peak_bl, reach_bl)
cur = {"i": 0}

_step = ie.InnerEye.step
def step(self, sight, turn=None, reach=None, dt=0.0, roll=0.0):
    held = None if self.n == 0 else self.V.clone()               # поле до шага — из него ждал ход тела
    got = _step(self, sight, turn, reach, dt, roll)
    out = got["advance"]
    i = cur["i"]
    if held is None or reach is None or not reach > 0.0 or out != out or i == 0:
        return got
    torch, dev = _torch()
    now = self.V.clone()
    self.V.copy_(held)
    z, seen, disp = self._sight_t(sight)
    land, _paired = self._advance_land(z, disp, seen, torch.as_tensor(got["shift"], dtype=torch.float64, device=dev),
                                       float(roll), float(sight.focal_px))
    fine = np.linspace(0.0, float(reach), 81)
    sc = land(torch.as_tensor(fine, device=dev)).cpu().numpy()
    self.V.copy_(now)
    j = int(np.argmax(sc))
    # parabola through the fine peak's neighbours
    peak = float(fine[j])
    if 0 < j < fine.size - 1:
        y0, y1, y2 = sc[j - 1], sc[j], sc[j + 1]; den = y0 - 2 * y1 + y2
        if den < 0: peak += float(np.clip(0.5 * (y0 - y2) / den, -1, 1)) * (fine[1] - fine[0])
    # truth: the pose displacement over this frame, in baselines
    d = float(np.hypot(P[i, ix_x] - P[i - 1, ix_x], P[i, ix_y] - P[i - 1, ix_y]))
    dt_ = float(times[i] - times[i - 1])
    rows.append((i, d / max(dt_, 1e-6), d / 0.12, float(out), peak, float(reach), float(sc[j]), float(sc[0])))
    return got
ie.InnerEye.step = step

rt = Runtime(auto_load=False); rt._parvo_owns_scan = True
t0 = time.time()
for i in range(N):
    cur["i"] = i
    fk = rec.feed_kwargs(i)
    vs = rt._video_stream
    if vs is not None:
        rec.drive(vs.body, i)
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True)
    rt.live(float(times[i] - times[i - 1]) if i else 0.0)
print(f"frames {N} · {time.time()-t0:.0f}s · rows {len(rows)}")
a = np.array(rows)
v, tr, vx, pk, reach = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
print(f"reach per step (bl): median {np.median(reach):.2f} · fine step {np.median(reach)/80:.3f} bl")
for lo, hi in ((0.5, 3), (3, 5), (5, 7), (7, 9), (9, 12)):
    s = (v >= lo) & (v < hi)
    if s.sum() < 15: continue
    print(f"  {lo}…{hi} m/s: n {s.sum():4d} · truth {np.median(tr[s]):.2f} bl · vertex−truth {np.median(vx[s]-tr[s]):+.3f} bl (p10 {np.percentile(vx[s]-tr[s],10):+.2f} p90 {np.percentile(vx[s]-tr[s],90):+.2f}) · fine peak−truth {np.median(pk[s]-tr[s]):+.3f} bl · vertex−fine {np.median(vx[s]-pk[s]):+.3f} bl")
s = v >= 3
print(f"all ≥3 m/s: vertex/truth median {np.median(vx[s]/tr[s]):.3f} · fine/truth {np.median(pk[s]/tr[s]):.3f} · vertex−truth {np.median(vx[s]-tr[s]):+.3f} bl · fine−truth {np.median(pk[s]-tr[s]):+.3f} bl")
np.save(os.path.join(os.environ["TEMP"], "baddle_advance_rows.npy"), a)
