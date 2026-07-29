"""field_portrait_probe — различает ли МЕСТО портрет занятости поля, и лучше ли он картинки.

Рамка Игоря 07-29: «средний слой — это что-то типа сложения грубого и точного в единый портрет; на
аффордансе неплохо видны объекты в целом». Проверено по коду: поле и правда держит связный портрет
всего проезжего мира, и — что важнее — оно ловит ВЕРТИКАЛЬНЫЕ ПОВЕРХНОСТИ признаком, которого нет у
сегментатора карты: стена во всю ширину владеет медианой своих строк, значит по «торчит над полом»
невидима, но у земли перестаёт расти z между строками. Фасад для поля существует, для `_depth_segments`
— нет, хотя оба растут из одного `ground_domain`.

Здесь НЕ строится орган. Здесь один вопрос: **несёт ли портрет поля место?** Если да — у среднего слоя
есть готовый носитель, и это вычитание (два потребителя одного портрета: руль спрашивает «где проехать»,
карта — «что здесь стоит»), а не новый сегментатор.

Мерка и контроль:
  · ТО ЖЕ место = кадры РАЗНЫХ кругов, чьи позы ближе 3 м (эталон судит ЗАПИСЬ, не узнавание —
    ровно как проверка «повторяется ли путь физически»);
  · РАЗНЫЕ места = кадры, чьи позы дальше 40 м;
  · сравниваются ДВА представления на одних и тех же парах: портрет поля против сырой картинки кадра.
⚠ Картинка здесь не «наивный бейзлайн для битья»: `see_place` кодирует именно её, и она несёт перегоны
с гейтом 100%. Если поле не обгонит её, носитель не найден, и это честный отрицательный ответ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_portrait_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from utils.determinism import pin  # noqa: E402

pin()


def _cos(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if a.size != b.size or na < 1e-9 or nb < 1e-9:
        return None
    return float(a @ b / (na * nb))


def main():
    from process.affordance_field import AffordanceField

    fp = os.path.join(DATA, "frames.npy")
    dpath = os.path.join(DATA, "depths.npy")
    pp = os.path.join(DATA, "poses.npy")
    if not all(os.path.exists(p) for p in (fp, dpath, pp)):
        print(f"  [SKIP] нужны frames/depths/poses в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dpath, mmap_mode="r")
    poses = np.load(pp)
    n = min(int(os.environ.get("N_FRAMES", len(frames))), len(frames), len(poses))
    lap = poses[:n, 3].astype(int)
    xy = poses[:n, :2]
    print(f"кадров {n} · кругов {len(set(lap.tolist()))}\n")

    # ⚠⚠ НАСТОЯЩИЙ СОПЕРНИК — НЕ КАРТИНКА. `see_place` кодирует `_scene_layout` («место есть его
    # геометрия») и там же вычитает привычное окружение; в его докстринге записано, что узнавание
    # локализует машину с медианой 1.2 м против случайного 69.7 м. Сравнивать поле с серой прореженной
    # картинкой значит выставить себе слабака. Картинка ОСТАВЛЕНА третьей строкой — как мера того,
    # насколько по внешности город вообще неразличим.
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    fld = AffordanceField()
    port, pic, lay, lay_r = [], [], [], []
    _lay_w = [None]                      # то же бегущее среднее, что держит `see_place`
    for i in range(n):
        dp = np.asarray(depths[i], dtype=float)
        v = None
        try:
            fld.build(dp)
            ph = fld.phi_image() if hasattr(fld, "phi_image") else None
            if ph is not None:
                v = np.asarray(ph, dtype=float).ravel()
        except Exception:
            v = None
        port.append(v)
        fr = np.asarray(frames[i], dtype=float)
        g = fr.mean(axis=2)
        pic.append(g[::4, ::4].ravel())          # та же грубость, что у гиста — картинка без деталей
        # ⚠⚠ И ЧЕСТНО — С ПОДАВЛЕНИЕМ ОКРУЖЕНИЯ. `see_place` сравнивает НЕ сырой layout, а остаток
        # против бегущего среднего (`f − _scene_weather`, 0.98/0.02) — ровно тот приём, который у
        # предметов поднял различимость с 0.277 до 1.022. Сравнивать сырую геометрию с обработанным
        # портретом значит вторично выставить себе слабака; та же ошибка, только в свою пользу.
        try:
            f = rt._scene_layout(fr)
            f = np.asarray(f, dtype=float).ravel() if f is not None and np.size(f) else None
        except Exception:
            f = None
        lay.append(f)
        if f is not None:
            w = _lay_w[0]
            _lay_w[0] = f.copy() if w is None else 0.98 * w + 0.02 * f
            lay_r.append(f - _lay_w[0])
        else:
            lay_r.append(None)
    ok = sum(1 for v in port if v is not None)
    print(f"портрет поля построен на {ok} кадрах из {n} ({ok / max(1, n):.0%})")
    if ok < 50:
        print("  [SKIP] поле почти не строится на этой записи")
        return 1

    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    same_p, diff_p = [], []
    rng = np.random.default_rng(0)
    for _ in range(20000):
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if port[i] is None or port[j] is None or lap[i] == lap[j]:
            continue
        d = float(np.sqrt(d2[i, j]))
        if d < 3.0:
            same_p.append((i, j))
        elif d > 40.0:
            diff_p.append((i, j))
    print(f"пар: то же место {len(same_p)} · разные места {len(diff_p)}\n")
    if len(same_p) < 20 or len(diff_p) < 20:
        print("  [SKIP] мало пар для суждения")
        return 1

    print(f"{'представление':<22}{'то же место':>13}{'разные':>10}{'РАЗЛИЧАЕТ':>12}")
    out = {}
    for nm, src in (("портрет поля", port),
                    ("layout − окружение ⭐", lay_r),
                    ("layout сырой", lay),
                    ("картинка кадра", pic)):
        s = [c for i, j in same_p if (c := _cos(src[i], src[j])) is not None]
        d = [c for i, j in diff_p[:len(same_p) * 4] if (c := _cos(src[i], src[j])) is not None]
        if not s or not d:
            continue
        ms, md = float(np.median(s)), float(np.median(d))
        out[nm] = ms - md
        print(f"{nm:<22}{ms:>13.3f}{md:>10.3f}{ms - md:>12.3f}")
    a = out.get("портрет поля")
    b = out.get("layout − окружение ⭐")
    if a is not None and b is not None:
        print(f"\n→ {'ПОРТРЕТ ПОЛЯ ОБГОНЯЕТ РАБОТАЮЩИЙ ГЕОМЕТРИЧЕСКИЙ КОДЕР' if a > 1.2 * b else 'портрет поля НЕ обгоняет `_scene_layout` — отдельного носителя тут нет, средний слой надо искать не здесь'}"
              f"  ({a:.3f} против {b:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
