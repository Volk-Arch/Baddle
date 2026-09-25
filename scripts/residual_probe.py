"""residual_probe — ④ прибор без бара: из чего состоит необъяснённый остаток на ходу — амплитуда · фаза · ориентации.
carla_live20, per cell: the raw residual μ = |z − P|/|z| (as the organ counts it), the AMPLITUDE residual
||z| − |P||/|z| (contrast / content, phase ignored), the PHASE residual |z|·|e^{iφz} − e^{iφP}|/|z| (transport's phase
prediction, amplitudes equalised) and the ORIENTATION-profile residual (structure change, ‖p_z − p_P‖ of the
normalised energy profiles over orientations). Weighted by the cell's solid angle, by ring band and speed band."""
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
from adapters.eye import _BAND_EDGES as BE

N = int(os.environ.get("N_FRAMES", 900))
rec = open_set(); P = rec.poses; times = rec.t[:rec.n]
ix_x, ix_y = POSE_COLS.index("x"), POSE_COLS.index("y")
cur = {"i": 0}
rows = []      # (i, v_true, band, mu_raw, mu_amp, mu_phase, mu_orient)
_step = ie.InnerEye.step
def step(self, sight, *a, **k):
    n0 = self.n
    r = _step(self, sight, *a, **k)
    i = cur["i"]
    if i > 0 and n0 > 0:
        Pp = self._P0.cpu().numpy()                     # что поле ждало на этом шаге — шаг идёт одной записью на устройстве
        z = np.asarray(sight.z, dtype=np.complex64); seen = np.asarray(sight.seen, dtype=bool)
        az, ap = np.abs(z), np.abs(Pp)
        zz = az.sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_raw = np.clip(np.abs(z - Pp).sum(axis=2) / np.maximum(zz, 1e-12), 0, 1)
            mu_amp = np.clip(np.abs(az - ap).sum(axis=2) / np.maximum(zz, 1e-12), 0, 1)
            uz = z / np.maximum(az, 1e-12); up = Pp / np.maximum(ap, 1e-12)
            mu_phase = np.clip((az * np.abs(uz - up)).sum(axis=2) / np.maximum(zz, 1e-12), 0, 1)
            pz = az / np.maximum(zz[..., None], 1e-12); pp = ap / np.maximum(ap.sum(axis=2, keepdims=True), 1e-12)
            mu_orient = np.clip(np.abs(pz - pp).sum(axis=2) * 0.5, 0, 1)
        live = seen & (zz > 1e-9) & (ap.sum(axis=2) > 1e-9)
        a = self._area[:, None] * live
        d = float(np.hypot(P[i, ix_x] - P[i - 1, ix_x], P[i, ix_y] - P[i - 1, ix_y])); dt = float(times[i] - times[i - 1])
        v = d / max(dt, 1e-6)
        for b, (lo, hi) in enumerate(((BE[0], BE[1]), (BE[1], BE[2]), (BE[2], BE[3]))):
            w = a[lo:hi]; tot = float(w.sum())
            if tot <= 0: continue
            rows.append((i, v, b, *(float((m[lo:hi] * w).sum() / tot) for m in (mu_raw, mu_amp, mu_phase, mu_orient))))
    return r
ie.InnerEye.step = step

rt = Runtime(auto_load=False); rt._parvo_owns_scan = True
t0 = time.time()
for i in range(N):
    cur["i"] = i
    fk = rec.feed_kwargs(i); vs = rt._video_stream
    if vs is not None: rec.drive(vs.body, i)
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True)
    rt.live(float(times[i] - times[i - 1]) if i else 0.0)
print(f"frames {N} · {time.time()-t0:.0f}s · rows {len(rows)}")
a = np.array(rows); v, band = a[:, 1], a[:, 2].astype(int)
names = ("фовея", "окрестность", "периферия")
print("остаток на клетку (доля |z|), медиана по шагам · raw = как считает орган · amp = только амплитуды · phase = только фазы · orient = профиль ориентаций")
for lo, hi in ((1, 3), (3, 6), (6, 9)):
    for b in range(3):
        s = (v >= lo) & (v < hi) & (band == b)
        if s.sum() < 10: continue
        m = np.median(a[s, 3:], axis=0)
        print(f"  {lo}…{hi} м/с · {names[b]:12s} n {s.sum():4d} · raw {m[0]:.3f} · amp {m[1]:.3f} · phase {m[2]:.3f} · orient {m[3]:.3f}")
s = (v >= 6) & (v < 9)
m = np.median(a[s, 3:], axis=0)
print(f"6…9 м/с, все полосы: raw {m[0]:.3f} · amp {m[1]:.3f} · phase {m[2]:.3f} · orient {m[3]:.3f}")
