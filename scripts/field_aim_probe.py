"""ВЕДЁТ ЛИ ПОЛЕ, НАКОРМЛЕННОЕ ГЛАЗОМ, ТУДА ЖЕ, КУДА ВЕДЁТ ДОРОГА — гейт до руля.

Поле проходимости получило вход (`affordance_field.cost_from_sight`): каждая клетка сетчатки кладёт
СВОЮ цену туда, куда сама смотрит. Прежде чем вешать на него руль, спрашивается то, чем руль живёт:
**куда показывает фронт у бампера**, и совпадает ли это с тем, где лежит дорога.

    ПРИЦЕЛ ПОЛЯ   азимут наибольшей амплитуды |ψ| на строке впереди бампера
    ИСТИНА        азимут центра дорожных пикселей нижней трети кадра (семантика мира, ТОЛЬКО судит)

⊗⊗ ПЕРВАЯ РЕДАКЦИЯ СУДИЛА МЕДИАНОЙ ОШИБКИ И ПОСТАВИЛА СОПЕРНИКА, КОТОРЫЙ НЕ МОГ ПРОИГРАТЬ: машина
ехала ПРЯМО по ПРЯМОЙ, и «прямо» ошибалось на 0.47° — то есть гейт предъявил мир, в котором ответ
тривиален. Судить надо тем, чем живёт руль: **СВЯЗЬЮ прицела с направлением дороги.** У постоянного
«прямо» корреляция ноль ПО ПОСТРОЕНИЮ — и это честно: постоянное направления не несёт.
⊕ И руль подкручивается, чтобы дорога уходила вбок: на прямой вопрос не задан.

⚠ ТРИ ФОРМЫ ПОГЛОЩЕНИЯ СУДЯТСЯ РАЗОМ, потому что я не знаю, что значит «дальше своего пола» —
яма или небо, — и гадать нельзя:
    clip(цена, 0)   только стоящее дороже пола · «среда пассивна, усиления не бывает»
    |цена|          отклонение от пола В ЛЮБУЮ сторону есть опасность
    цена − min      сдвиг: сохраняет порядок целиком, ничего не выбрасывает

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_aim_probe.py [кадров]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                       # noqa: E402
from utils.determinism import pin                                        # noqa: E402
pin()
from adapters.eye import Eye, focal_px                                   # noqa: E402
import process.affordance_field as AF                                    # noqa: E402
from process.metadrive_world import MetaDriveWorld                       # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
FORMS = {"clip(цена, 0)": lambda c: np.clip(c, 0.0, None),
         "|цена|": np.abs,
         "цена − min": lambda c: c - c.min()}
ROW = 6            # строка впереди бампера, на которой читается прицел (≈ 7 высот глаза)


def road_azimuth(w, law, f, hw):
    """Куда ведёт дорога — центр её пикселей в нижней трети кадра, в радианах от курса."""
    sem = np.asarray(w.semantic)
    h, wd = hw
    band = sem[int(h * 0.66):, :]
    m = np.isin(band, (1, 2))
    if not m.any():
        return None
    cx = float(np.argwhere(m)[:, 1].mean())
    return float(np.arctan((cx - wd * float(law["heading_frac"])) / max(f, 1e-9)))


def main():
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    eye = Eye()
    err = {k: [] for k in FORMS}
    aim = {k: [] for k in FORMS}
    err["соперник: ПРЯМО"] = []
    tru = []
    rng = np.random.default_rng(5)
    st = 0.0
    for i in range(N):
        st = float(np.clip(0.8 * st + rng.normal(0.0, 0.25), -0.5, 0.5))   # ⊙ чтобы дорога УХОДИЛА
        w.step(0.06, steer=st, throttle=0.35)
        L, R = w.render(), w.render_right()
        law = w.depth_law()
        fov = float(law["fov_deg"])
        f = focal_px(fov, L.shape[1])
        truth = road_azimuth(w, law, f, L.shape[:2])
        if truth is None:
            continue
        s = eye.look(eye.frames(L, R, fov_deg=fov), fov_deg=fov)
        x, z, cost = AF.cost_from_sight(s, law, L.shape[:2])
        src = np.zeros(cost.shape, bool)
        src[0, :] = True
        for k, fn in FORMS.items():
            psi = AF.wave_field(x, z, fn(cost), src, k=1.0)
            a = np.abs(psi[AF.NB + ROW, :])
            if not np.isfinite(a).any() or a.max() <= 0:
                continue
            xw = x[AF.NB + ROW, int(np.argmax(a))]          # ГДЕ фронт дошёл сильнее всего
            g = float(np.arctan(xw / max(z[AF.NB + ROW], 1e-6)))
            aim[k].append(g)
            err[k].append(abs(g - truth))
        err["соперник: ПРЯМО"].append(abs(truth))
        tru.append(truth)
    print("=" * 78)
    print(f"ПРИЦЕЛ ПОЛЯ ПРОТИВ ДОРОГИ — {N} ездовых кадров, строка {ROW} впереди бампера")
    t = np.asarray(tru, float)
    big = np.abs(t) > np.median(np.abs(t))          # кадры, где дорога РЕАЛЬНО уходит вбок
    print(f"  разброс направления дороги: медиана |азимут| {np.degrees(np.median(np.abs(t))):.2f}°"
          f"  размах {np.degrees(t.min()):+.1f}…{np.degrees(t.max()):+.1f}°")
    print(f"  {'форма поглощения':<20}{'corr с дорогой':>16}{'|ош| где УХОДИТ':>18}")
    for k in list(FORMS):
        v, g = np.asarray(err[k], float), np.asarray(aim[k], float)
        if len(g) != len(t) or not g.size or np.std(g) < 1e-12:
            print(f"  {k:<20}{'—':>16}{'—':>18}")
            continue
        c = float(np.corrcoef(g, t)[0, 1])
        print(f"  {k:<20}{c:>16.3f}{np.degrees(np.median(v[big])):>15.2f}°")
    print(f"  {'соперник: ПРЯМО':<20}{0.0:>16.3f}"
          f"{np.degrees(np.median(np.asarray(err['соперник: ПРЯМО'])[big])):>15.2f}°")
    print("-" * 78)
    cs = {k: (float(np.corrcoef(np.asarray(aim[k]), t)[0, 1])
              if len(aim[k]) == len(t) and np.std(aim[k]) > 1e-12 else float("nan"))
          for k in FORMS}
    best = max(cs, key=lambda k: (cs[k] if cs[k] == cs[k] else -9))
    c = cs[best]
    print(f"  ВЕРДИКТ: лучшая форма «{best}», corr {c:+.3f} ⇒ "
          + ("ПОЛЕ ВЕДЁТ — прицел следует за дорогой" if c > 0.3 else
             "НЕ ВЕДЁТ — прицел с дорогой не связан"))
    print("=" * 78)


if __name__ == "__main__":
    main()
