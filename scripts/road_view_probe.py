"""road_view_probe — ДОРОГА КАК ВИД (роадмап 54): читает ли орган `process.road_view.RoadView` курс улицы там, где тело
не возили, — без учителя, без памяти места и без выученных весов.

Закон органа: дорога — то, по чему я проехал без боли. Прожитое — раскладка поверхностей по клеткам (яркость ⊕ цвет,
`Sight.surface`): среднее вида ⊕ разброс его зеркально-нечётной части. Чувство курса — поворот головы, при котором
нечётная часть нынешнего вида совпадает с нечётной частью прожитого среднего, повёрнутого на тот же угол сбором самого
поля; клетка голосует точностью `1/σ²`. Проба кормит орган раскладками записи (весом пройденного пути, временем мира)
и судит его только по местам, которых он не прожил:
  ⓐ ОШИБКА КУРСА — глаз повёрнут на известный δ ≤ 10° там, где учитель едет прямо (взгляд с `gaze = (δ, 0)` и есть
     поворот головы; клетка, чей след вылез за кадр, не читана): прожиты три улицы квартала — судится четвёртая;
     ⊕ чужой маршрут: прожита `carla_full` → судится `carla_live20`, и обратно.
     БАР (пре-регистрация роадмапа): наклон δ̂ против δ в 0.5…1.5 · знак ≥ 90% при |δ| ≥ 3°.
  ⓑ ПОВОРОТЫ `carla_full` — печатается без вердикта чувству: почти все они — развилки и площади (план, видом не
     читается), чистого изгиба дороги в записях нет; бар изгиба ждёт второго маршрута (роадмап 5).
Мерено 09-19: три улицы → четвёртая наклон +1.12 · знак 90% · r +0.61; `carla_full` → `carla_live20` +1.17 · 84% ·
+0.57; обратно +0.67 · 88% · +0.69 — у потолка линейки для трёх прожитых улиц (знак 85%, `planning/roadmap.md`).
Что пробовано и снято замером той же пробой: вид против прожитого среднего без зеркала (знак 66%, r +0.23: симметричная
непохожесть улицы на среднюю глушит курс) · линейная проекция на чувствительность от переноса среднего (49%) · та же от
своих каналов (r −0.53: тело доворачивает только на перекрёстках, а там сцена — не улица) · поворот, делающий сам вид
зеркальным, без прожитого (73%) · азимут дорогоподобной земли по прожитому виду земли у переда (63…96%: тени).
Сырьё — `media/road_view/<set>.npz` (раскладки прямого и повёрнутого взгляда; media вне git).

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/road_view_probe.py   [RV_FRESH=1 — снять сырьё заново]
"""
import os
import sys
import time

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
from adapters.eye import Eye  # noqa: E402
from adapters.inner_eye import InnerEye  # noqa: E402
from process.road_view import RoadView  # noqa: E402
from utils.recording import Recording  # noqa: E402

SETS = (("carla_live20", 2), ("carla_full", 1))              # (запись, каждый n-й кадр)
DMAX = np.radians(10.0)
TURN, STRAIGHT = 0.02, 0.002                                  # 1/м: «поворачивает» · «едет прямо»
REACH = np.radians(14.0)                                      # охват кандидатов поворота — шире судимых δ


# ── сырьё: раскладки поверхностей прямого и повёрнутого взгляда ──────────────────────────────────────────────────────
def _inside(eye, shape, fov, gaze) -> np.ndarray:
    """Клетки, чей след (центр ± 2.5σ) целиком в кадре: край кадра продолжен последним отсчётом, и клетка, вылезшая за
    него, читала бы не мир."""
    cx, cy, sigma, *_ = eye._grid(shape, fov, gaze)
    m = 2.5 * np.asarray(sigma)[:, None]
    return (cx - m >= 0) & (cx + m <= shape[1] - 1) & (cy - m >= 0) & (cy + m <= shape[0] - 1)


def _layout(eye, frame, fov, gaze) -> np.ndarray:
    s = eye.look(eye.frames(frame, None, fov_deg=fov), gaze=gaze).surface
    s[~_inside(eye, frame.shape[:2], fov, gaze)] = np.nan
    return s


def raw(name: str, every: int) -> dict:
    path = os.path.join(_ROOT, "media", "road_view", name + ".npz")
    if os.path.exists(path) and not os.environ.get("RV_FRESH"):
        return dict(np.load(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rec, eye = Recording(name), Eye()
    fov = float(rec.law["fov_deg"])
    p, dt = rec.poses, rec.dt
    x, y, yaw, v = p[:, 0], p[:, 1], np.unwrap(np.radians(p[:, 2])), p[:, 4]
    path_s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])

    def kappa(lead_s: float, half_s: float) -> np.ndarray:
        h, lead, n = max(1, int(round(half_s / dt))), int(round(lead_s / dt)), len(p)
        i0, i1 = np.clip(np.arange(n) + lead - h, 0, n - 1), np.clip(np.arange(n) + lead + h, 0, n - 1)
        ds = path_s[i1] - path_s[i0]
        return np.where(ds > 0.5, (yaw[i1] - yaw[i0]) / np.maximum(ds, 1e-6), 0.0)

    idx = np.arange(0, rec.n, every)
    k_wide = kappa(0.0, 1.0)
    rng = np.random.default_rng(7)
    delta = rng.uniform(-DMAX, DMAX, size=len(idx))
    straight = (np.abs(k_wide[idx]) < 0.003) & (v[idx] > 2.0)       # учитель едет прямо и выровнен — δ и есть ошибка курса
    s0 = np.zeros((len(idx), eye.rings, eye.spokes, 3), np.float16)
    sd = np.full((len(idx), eye.rings, eye.spokes, 3), np.nan, np.float16)
    t0 = time.time()
    for j, i in enumerate(idx):
        frame = np.asarray(rec.frame(int(i)))
        s0[j] = _layout(eye, frame, fov, (0.0, 0.0))
        if straight[j]:
            sd[j] = _layout(eye, frame, fov, (float(delta[j]), 0.0))
        if j % 400 == 0:
            print(f"  {name}: {j}/{len(idx)} · {time.time() - t0:.0f} s", flush=True)
    out = {"idx": idx, "s0": s0, "sd": sd, "delta": delta, "straight": straight, "v": v[idx], "x": x[idx], "y": y[idx],
           "yaw": yaw[idx], "path": path_s[idx], "k0": kappa(0.0, 0.5)[idx], "k1": kappa(1.0, 0.5)[idx],
           "t": (rec.t[idx] if rec.t is not None else idx * dt)}
    np.savez(path, **out)
    return out


# ── прожитое и чувство — сам орган (`process.road_view.RoadView`), полю здесь нужна только геометрия ────────────────────
def field_of(eye) -> InnerEye:
    fld = InnerEye(eye)
    fld._take_sig(eye.look(np.zeros((576, 1024, 3), np.uint8), None, fov_deg=90.0, colour=False))
    return fld


def lived(fld, D, keep) -> RoadView:
    """Орган, проживший кадры `keep` записи `D` — весом пройденного пути, временем мира записи."""
    road = RoadView()
    dt = float(np.median(np.diff(D["t"])))
    for j in np.flatnonzero(keep):
        road.live(fld, D["s0"][j].astype(np.float64), float(D["v"][j]) * dt, float(D["t"][j]), False)
    return road


# ── судьи ────────────────────────────────────────────────────────────────────────────────────────────────────────────
def bar_heading(pred, d) -> tuple:
    big = np.abs(d) >= np.radians(3.0)
    slope = float((pred * d).sum() / max(float((d * d).sum()), 1e-12))
    sign = float((np.sign(pred[big]) == np.sign(d[big])).mean())
    r = float(np.corrcoef(pred, d)[0, 1]) if np.std(pred) > 0 else 0.0
    ok = 0.5 <= slope <= 1.5 and sign >= 0.9
    return ok, (f"наклон {slope:+.2f} · знак {sign * 100:4.1f}% · r {r:+.2f} · медиана |ошибки| "
                f"{np.degrees(np.median(np.abs(pred - d))):.1f}° · {'PASS' if ok else 'FAIL'}")


def bar_bend(pred, k) -> tuple:
    turn, straight = np.abs(k) >= TURN, np.abs(k) < STRAIGHT
    r = float(np.corrcoef(pred, k)[0, 1]) if np.std(pred) > 0 else 0.0
    sign = float((np.sign(pred[turn]) == np.sign(k[turn])).mean()) if turn.any() else float("nan")
    quiet = float(np.percentile(np.abs(pred[straight]), 90)) / max(float(np.median(np.abs(pred[turn]))), 1e-12)
    ok = r >= 0.5 and sign >= 0.8 and quiet < 1.0
    return ok, f"r {r:+.2f} · знак {sign * 100:3.0f}% · прямая/поворот {quiet:.2f}"


def _said(d) -> float:
    """Чувство промолчало (у ландшафта нет горба) — судье это ноль: знак не угадан."""
    return 0.0 if d is None else float(d)


def streets(yaw) -> np.ndarray:
    return np.round(np.degrees(yaw) / 90.0).astype(int) % 4


def main() -> int:
    D = {name: raw(name, every) for name, every in SETS}
    fld = field_of(Eye())
    verdicts = []

    def judge(tag, road, b, js):
        pred = np.array([_said(road.heading(fld, b["sd"][j].astype(np.float64))) for j in js])
        ok, txt = bar_heading(pred, b["delta"][js])
        verdicts.append((tag, ok))
        print(f"  {tag:50s} {txt}")

    print("ⓐ ОШИБКА КУРСА — бар: наклон 0.5…1.5 · знак ≥ 90% при |δ| ≥ 3°")
    a = D["carla_live20"]
    st = streets(a["yaw"])
    pred, d = [], []
    for g in np.unique(st):
        road = lived(fld, a, st != g)
        for j in np.flatnonzero((st == g) & a["straight"]):
            pred.append(_said(road.heading(fld, a["sd"][j].astype(np.float64))))
            d.append(a["delta"][j])
    ok, txt = bar_heading(np.array(pred), np.array(d))
    verdicts.append(("ⓐ прожиты три улицы квартала → четвёртая", ok))
    print(f"  {'прожиты три улицы квартала → четвёртая':50s} {txt}")
    for src, dst in (("carla_full", "carla_live20"), ("carla_live20", "carla_full")):
        judge(f"ⓐ прожита {src} → {dst}", lived(fld, D[src], np.ones(len(D[src]["v"]), bool)), D[dst],
              np.flatnonzero(D[dst]["straight"]))

    print("ⓑ ПОВОРОТЫ carla_full (развилки и площади — без вердикта чувству: бар изгиба ждёт второго маршрута)")
    b = D["carla_full"]
    mov = np.flatnonzero(b["v"] > 1.0)
    road = lived(fld, a, np.ones(len(a["v"]), bool))
    pred = np.array([_said(road.heading(fld, b["s0"][j].astype(np.float64))) for j in mov])
    for tag, k in (("сейчас", b["k0"]), ("через 1 с", b["k1"])):
        print(f"  {'прожита carla_live20 → carla_full · κ учителя ' + tag:50s} {bar_bend(-pred, k[mov])[1]}")
    print("=" * 110)
    for name, ok in verdicts:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok in verdicts) else 1


def _lap_length(b) -> float:
    x, y, s = b["x"], b["y"], b["path"]
    far = np.flatnonzero(s > 200.0)
    d0 = np.hypot(x - x[0], y - y[0])
    return float(s[far[np.argmin(d0[far][: max(1, len(far) // 2)])]]) if len(far) else float(s[-1])


if __name__ == "__main__":
    sys.exit(main())
