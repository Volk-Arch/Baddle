"""advance_probe — ③ прибор без бара: где стоит ход тела, прочитанный глазом, против истины позы — вершина оседания
population (`settle_vertex`) and the peak of a FINE landscape, per step, by true speed band. Replays the first N frames
of carla_live20 through the tract, wrapping `InnerEye.advance` to also score a fine grid of candidates."""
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
from core.primitives import settle_vertex

N = int(os.environ.get("N_FRAMES", 700))
rec = open_set()
P = rec.poses; times = rec.t[:rec.n]
ix_x, ix_y = POSE_COLS.index("x"), POSE_COLS.index("y")
rows = []          # (i, v_true, adv_true_bl, vertex_bl, fine_peak_bl, reach_bl)
cur = {"i": 0}

_adv = ie.InnerEye.advance
def advance(self, sight, rot, reach=None):
    out = _adv(self, sight, rot, reach)
    i = cur["i"]
    pr = self._pair(sight)
    if pr is None or self._sig is None or reach is None or not reach > 0.0 or out != out or i == 0:
        return out
    ok, R, th, al = pr
    if ok.sum() < self.V.shape[1]:
        return out
    zc = np.asarray(sight.z, dtype=np.complex64)[ok]
    wd = np.broadcast_to(self._width[:, None], ok.shape)[ok]
    ys, xs = R * np.sin(th), R * np.cos(th)
    def land(a):
        src = np.arctan2(ys[None, :], xs[None, :] + a[:, None])
        ring, spoke, rw = self._gather_at(src * np.cos(al) - float(rot[0]), src * np.sin(al) - float(rot[1]), wd)
        Pp = (self.V[ring, spoke] * rw).sum(axis=-2)
        agree = np.real((zc[None] * np.conj(Pp)).sum(axis=2))
        return (agree / np.maximum(np.sqrt((np.abs(Pp) ** 2).sum(axis=2)), 1e-12)).sum(axis=1)
    fine = np.linspace(0.0, float(reach), 81)
    sc = land(fine)
    j = int(np.argmax(sc))
    # parabola through the fine peak's neighbours
    peak = float(fine[j])
    if 0 < j < fine.size - 1:
        y0, y1, y2 = sc[j - 1], sc[j], sc[j + 1]; den = y0 - 2 * y1 + y2
        if den < 0: peak += float(np.clip(0.5 * (y0 - y2) / den, -1, 1)) * (fine[1] - fine[0])
    # truth: the pose displacement over this frame, in baselines
    d = float(np.hypot(P[i, ix_x] - P[i - 1, ix_x], P[i, ix_y] - P[i - 1, ix_y]))
    dt = float(times[i] - times[i - 1])
    rows.append((i, d / max(dt, 1e-6), d / 0.12, float(out), peak, float(reach), float(sc[j]), float(sc[0])))
    return out
ie.InnerEye.advance = advance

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
