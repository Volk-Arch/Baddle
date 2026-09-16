"""blindspot_probe — достройка несуществующего (прибор без бара): слепое пятно в сетчатке тракта, истина — глаз без пятна.
On `carla_full` (sharp 90° pair ⊕ wide 150° periphery) the tract is fed WITHOUT the wide frame — the outer cells are a
blind region (`seen=False`), yet the field carries content there: its transported prediction. The truth is the wide
camera's own modes of those cells (read by the same eye, never shown to the tract). Reported: the phase-and-amplitude
agreement between the field and the truth on the blind cells, against the agreement on the seen cells and against a
control (the same blind cells paired with a wrong frame)."""
import os, sys, time
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from utils.determinism import pin
pin()
from utils.recording import Recording
from api.runtime import Runtime
from adapters.eye import Eye, WIDE_CAM
import adapters.eye as _eye
HOLE = (slice(8, 14), slice(3, 7))          # rings 8…13 × spokes 3…6 — a blind patch of 24 cells left of the fovea
_g0 = _eye.Eye._gather
def _gather_hole(self, octs, cx, cy, sigma, oct_i, base=0):
    z, inside = _g0(self, octs, cx, cy, sigma, oct_i, base)
    z = z.copy(); inside = inside.copy()
    z[HOLE] = 0.0; inside[HOLE] = False          # the tract's retina has a hole; the truth eye below is the pristine class
    return z, inside
class TractEye(_eye.Eye):
    _gather = _gather_hole
_eye._DEFAULT = TractEye()                       # the tract's default eye has the hole; `Eye()` below has not

N0, N = int(os.environ.get("START", 300)), int(os.environ.get("N_FRAMES", 300))
rec = Recording("carla_full")
rt = Runtime(auto_load=False); rt._parvo_owns_scan = True
eye_truth = Eye()
rows = []      # (i, agree_blind, agree_seen, agree_ctrl, n_blind)
prev_truth = None
t0 = time.time()
for i in range(N0, N0 + N):
    fk = rec.feed_kwargs(i)
    law = dict(fk["law"]); law.pop("wide_fov", None)
    vs = rt._video_stream
    if vs is not None:
        rec.drive(vs.body, i)
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=law, dt=rec.dt, parvo=True)
    fld = rt.vision.field()
    if fld.n < 5:
        continue
    # the field is in the head frame at the direct gaze; the truth: the wide camera read at the direct gaze
    fr = eye_truth.frames(rec.frame(i), None)
    truth = eye_truth.look(fr)                                       # sharp ⊕ wide, gaze straight
    pre = rt.vision._memo[4]                                         # what the tract's eye saw (sharp only)
    blind = np.zeros_like(np.asarray(truth.seen, dtype=bool)); blind[HOLE] = True
    blind &= np.asarray(truth.seen, dtype=bool)
    seen = np.asarray(pre.seen, dtype=bool)
    if blind.sum() < 10:
        continue
    V = np.asarray(fld.V); Z = np.asarray(truth.z)
    def agree(mask, A, B):
        a, b = A[mask], B[mask]
        num = abs(complex((a * np.conj(b)).sum())); den = float(np.sqrt((np.abs(a) ** 2).sum() * (np.abs(b) ** 2).sum()))
        return num / den if den > 1e-12 else float("nan")
    ctrl = agree(blind, V, prev_truth) if prev_truth is not None else float("nan")   # blind cells against the wrong frame
    rows.append((i, agree(blind, V, Z), agree(seen, V, Z), ctrl, int(blind.sum())))
    prev_truth = Z if i % 7 else prev_truth                          # a frame a while back as the control's «wrong frame»
    if prev_truth is None:
        prev_truth = Z
r = np.array(rows)
print(f"frames {N} from {N0} · {time.time()-t0:.0f}s · rows {len(r)} · blind cells per frame median {np.median(r[:,4]):.0f}")
print(f"agreement field↔truth (complex correlation of modes): BLIND cells {np.nanmedian(r[:,1]):.3f} · SEEN cells {np.nanmedian(r[:,2]):.3f} · blind vs a WRONG frame {np.nanmedian(r[:,3]):.3f}")
q = np.nanpercentile(r[:, 1], [10, 50, 90]); print(f"blind: p10 {q[0]:.3f} · p50 {q[1]:.3f} · p90 {q[2]:.3f}")
