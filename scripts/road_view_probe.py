"""road_view_probe — ДОРОГА КАК ВИД (роадмап 54): читает ли стоячее поле крен головы от оси улицы (`InnerEye.lean`)
там, где тело не возили, — без учителя, без памяти места и без выученных весов.

У поля два масштаба времени: быстрое предсказание и медленный приор — прожитый вид езды без боли (раскладка поверхностей
по клеткам: среднее ⊕ разброс зеркально-нечётной части). Крен — поворот головы, при котором нечётная часть нынешнего вида
совпадает с нечётной частью прожитого вида, повёрнутого на тот же угол сбором самого поля; клетка голосует точностью
прожитого разброса. Проба даёт полю прожить раскладки записи (весом пройденного пути, временем мира) и судит чтение
только по местам, которых поле не прожило:
  ⓐ ОШИБКА КУРСА — глаз повёрнут на известный δ ≤ 10° там, где учитель едет прямо (взгляд с `gaze = (δ, 0)` и есть
     поворот головы; клетка, чей след вылез за кадр, не читана): прожиты три улицы квартала — судится четвёртая;
     ⊕ чужой маршрут: прожита `carla_full` → судится `carla_live20`, и обратно.
     БАР (пре-регистрация роадмапа): наклон δ̂ против δ в 0.5…1.5 · знак ≥ 90% при |δ| ≥ 3°; молчание чувства (у
     ландшафта нет горба) судье — промах, а рядом печатается, как часто оно говорит и каков знак сказанного.
  ⓑ ПОВОРОТЫ `carla_full` — печатается без вердикта: почти все они — развилки и площади (план, видом не читается),
     чистого изгиба дороги в записях нет; бар изгиба ждёт второго маршрута (роадмап 5).
Мерено 09-19, три улицы → четвёртая: говорит в 60% кадров, и тогда знак 98.6% · наклон +0.98 · r +0.84 · медиана ошибки
2.4°; со счётом молчания за промах — 65.8%.
Что пробовано и снято замером той же пробой (`planning/rejected.md`): вид против прожитого среднего без зеркала ·
чувствительность от своих каналов · поворот, делающий зеркальным сам вид · азимут дорогоподобной земли · точность
ландшафта как «молчи на перекрёстке» · отдельный орган рядом с полем.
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


# ── прожитое и чтение — само поле (`InnerEye.live` · `InnerEye.lean`); пробе от него нужна только геометрия ───────────
def lived(eye, D, keep) -> InnerEye:
    """Поле, прожившее кадры `keep` записи `D` — весом пройденного пути, временем мира записи."""
    fld = InnerEye(eye)
    fld._take_sig(eye.look(np.zeros((576, 1024, 3), np.uint8), None, fov_deg=90.0, colour=False))
    step = float(np.median(np.diff(D["t"])))
    last = None
    for j in np.flatnonzero(keep):
        fld.live(D["s0"][j].astype(np.float64), float(D["v"][j]) * step, 0.0 if last is None else float(D["t"][j] - last))
        last = float(D["t"][j])
    return fld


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


def _spoken(said, d) -> None:
    """Как часто чувство говорит и каков знак и наклон сказанного — рядом с баром, без вердикта."""
    p = np.array([np.nan if x is None else float(x) for x in said])
    ok = np.isfinite(p)
    big = ok & (np.abs(d) >= np.radians(3.0))
    if big.any():
        print(f"  {'':50s} говорит в {ok.mean() * 100:.0f}% кадров; сказанное: знак "
              f"{(np.sign(p[big]) == np.sign(d[big])).mean() * 100:.1f}% · наклон {(p[ok] * d[ok]).sum() / (d[ok] ** 2).sum():+.2f}"
              f" · медиана |ошибки| {np.degrees(np.median(np.abs(p[ok] - d[ok]))):.1f}°")


def streets(yaw) -> np.ndarray:
    return np.round(np.degrees(yaw) / 90.0).astype(int) % 4


def main() -> int:
    D = {name: raw(name, every) for name, every in SETS}
    eye = Eye()
    verdicts = []

    def judge(tag, fld, b, js):
        said = [fld.lean(b["sd"][j].astype(np.float64)) for j in js]
        ok, txt = bar_heading(np.array([_said(d) for d in said]), b["delta"][js])
        verdicts.append((tag, ok))
        print(f"  {tag:50s} {txt}")
        _spoken(said, b["delta"][js])

    print("ⓐ ОШИБКА КУРСА — бар: наклон 0.5…1.5 · знак ≥ 90% при |δ| ≥ 3°")
    a = D["carla_live20"]
    st = streets(a["yaw"])
    said, d = [], []
    for g in np.unique(st):
        fld = lived(eye, a, st != g)
        for j in np.flatnonzero((st == g) & a["straight"]):
            said.append(fld.lean(a["sd"][j].astype(np.float64)))
            d.append(a["delta"][j])
    ok, txt = bar_heading(np.array([_said(x) for x in said]), np.array(d))
    verdicts.append(("ⓐ прожиты три улицы квартала → четвёртая", ok))
    print(f"  {'прожиты три улицы квартала → четвёртая':50s} {txt}")
    _spoken(said, np.array(d))
    for src, dst in (("carla_full", "carla_live20"), ("carla_live20", "carla_full")):
        judge(f"ⓐ прожита {src} → {dst}", lived(eye, D[src], np.ones(len(D[src]["v"]), bool)), D[dst],
              np.flatnonzero(D[dst]["straight"]))

    print("ⓑ ПОВОРОТЫ carla_full (развилки и площади — без вердикта чувству: бар изгиба ждёт второго маршрута)")
    b = D["carla_full"]
    mov = np.flatnonzero(b["v"] > 1.0)
    fld = lived(eye, a, np.ones(len(a["v"]), bool))
    pred = np.array([_said(fld.lean(b["s0"][j].astype(np.float64))) for j in mov])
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
