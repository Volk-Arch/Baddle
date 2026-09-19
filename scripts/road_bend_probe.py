"""road_bend_probe — ИЗГИБ ДОРОГИ БЕЗ ВЫБОРА (роадмап 54 · 5): читает ли тело поворот, которого просит вид, там, где
его не возили, — живым трактом, без памяти места.

Изгиб не вычисляется, а проживается: мозжечок дельта-правилом живёт связь того, что две руки чувствуют порознь
(`InnerEye.apart` — зеркально-нечётная часть стоячей раскладки поверхностей в единицах своего прожитого разброса), с
поворотом, который тело при этом чувствует каналами на метр пути (`Cerebellum.feel_bend`); руки исполняют поворот,
который вид предсказывает (`bend_for` → `Vision.world["bend"]` → `Wheel._road`). Проба везёт холодное тело записью
второго маршрута — кольцо Town10, изгибы вне перекрёстков (`carla_ring_0919`: живая цепочка `CL_SPAWN=82
CL_ROUTE=Straight CL_DUMP=carla_ring_0919`, учитель — автопилот) — и судит чтение ПРЕКВЕНЦИАЛЬНО: на каждом кадре оно
снято до того, как кадр вошёл в прожитое, то есть всякий судимый кадр телом ещё не прожит.
БАР (пре-регистрация роадмапа 54, уточнён до прогона): после первой минуты жизни — r ≥ 0.5 против кривизны учителя
(поза мира, ±0.5 с) · знак ≥ 80% в изгибах (|κ| > 0.01 1/м) · на прямой (|κ| < 0.002) молчит: девятый дециль |чтения| не
выше половины медианной кривизны изгибов. Рядом, без бара: крен (`lean`) против той же кривизны — он читает ошибку
курса, изгиба не несёт (мерено 09-19: r +0.12…+0.18).
Потолок меряла линейка (гребневый читатель, в субстрат не входит): по участкам кольца, которых ей не показывали, r +0.93
· знак 100% · на прямой p90 0.005 1/м; то же дельта-правило на снятых раскладках: r +0.79…+0.83 · знак 97…99%.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/road_bend_probe.py   [RT_SET=carla_ring_0919 · N_FRAMES]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from api.runtime import Runtime  # noqa: E402
from utils import recording as R  # noqa: E402
from utils.recording import Recording  # noqa: E402

SET = os.environ.get("RT_SET", "carla_ring_0919")
BEND, STRAIGHT, GROWN_S = 0.01, 0.002, 60.0                  # 1/м: «изгиб» · «прямая»; с какой секунды жизни судится


def main() -> int:
    rec = Recording(SET)
    n = min(rec.n, int(os.environ.get("N_FRAMES", rec.n)))
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    rt._stream()                                             # тело и его мозжечок рождаются до первого кадра
    read = np.full((n, 2), np.nan)                           # поворот, которого просит вид · крен
    for i in range(n):
        fk = rec.feed_kwargs(i)
        vs = rt._video_stream
        if vs is not None:
            rec.drive(vs.body, i)
        # тело проживает кадр так же, как живьём на тонком тике (нагрузка, набегание, свой ход — пределы мозжечка);
        #   каналы телу уже дала запись (`Recording.drive`), поэтому зовётся сам орган, а не тонкий путь потока
        rt.wheel.live_frame(False, 0.0, fk.get("law"), rec.dt, parvo=False)
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"), depth_law=fk.get("law"), dt=rec.dt,
                            parvo=True, frame_wide=fk.get("frame_wide"))
        w = rt.vision.world
        if w is not None:
            read[i] = (np.nan if w["bend"] is None else w["bend"], np.nan if w["lean"] is None else -w["lean"])
    P = rec.poses[:n]
    x, y, v = P[:, 0], P[:, 1], P[:, R._POSE_SPEED]
    yaw = np.unwrap(np.radians(P[:, R._POSE_YAW]))
    path = np.cumsum(np.hypot(np.gradient(x), np.gradient(y)))
    h = max(1, int(round(0.5 / rec.dt)))
    kt = np.full(n, np.nan)                                  # кривизна учителя по позе мира, ±0.5 с
    for i in range(h, n - h):
        d = path[i + h] - path[i - h]
        if d > 1.0:
            kt[i] = (yaw[i + h] - yaw[i - h]) / d
    t = np.arange(n) * rec.dt
    grown = (t >= GROWN_S) & np.isfinite(kt) & (v > 3.0)
    bends = grown & (np.abs(kt) > BEND)
    if int(bends.sum()) < 50:
        print(f"{SET}: изгибов после {GROWN_S:.0f}-й секунды {int(bends.sum())} кадров — судить нечего")
        return 1
    k_bend = float(np.median(np.abs(kt[bends])))
    print(f"{SET}: {n} кадров · путь {path[-1]:.0f} м · судится с {GROWN_S:.0f}-й секунды: {int(grown.sum())} кадров на ходу, в изгибах "
          f"{int(bends.sum())} (медиана |κ| учителя {k_bend:.4f} 1/м)")
    ok = True
    for j, (label, judged) in enumerate((("ИЗГИБ — поворот, которого просит вид, 1/м", True), ("крен (−δ, рад) — без бара", False))):
        a = read[:, j]
        say = grown & np.isfinite(a)
        if int(say.sum()) < 50:
            print(f"   {label}: молчит")
            ok = ok and not judged
            continue
        b, s = say & (np.abs(kt) > BEND), say & (np.abs(kt) < STRAIGHT)
        r = float(np.corrcoef(a[say], kt[say])[0, 1])
        sign = float((np.sign(a[b]) == np.sign(kt[b])).mean())
        slope = float(np.polyfit(kt[say], a[say], 1)[0])
        p90 = float(np.percentile(np.abs(a[s]), 90)) if s.any() else float("nan")
        line = (f"   {label}: говорит в {say.sum() / max(int(grown.sum()), 1):.0%} кадров · r {r:+.2f} · наклон {slope:+.2f} · знак в изгибах "
                f"{sign:.0%} · на прямой |чтение| медиана {float(np.median(np.abs(a[s]))):.4f} · p90 {p90:.4f}")
        if judged:
            g = r >= 0.5 and sign >= 0.8 and p90 <= 0.5 * k_bend
            ok = ok and g
            line += f" — {'PASS' if g else 'FAIL'} (r ≥ 0.5 · знак ≥ 80% · p90 на прямой ≤ {0.5 * k_bend:.4f})"
        print(line)
    cb = rt._cerebellum
    print(f"   мозжечок: обычный предсказанный поворот {cb.bend_usual()} 1/м · обычный крен {cb.lean_usual()} рад · "
          f"предел набегания {cb.loom_limit()} 1/с · свой ход {cb.pace_typical()} м/с")
    out = os.path.join(_ROOT, "media", "road_view")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, f"bend_{SET}.npy"), np.column_stack([t, read, kt, v]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
