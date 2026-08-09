"""ground_range_probe — ДАЛЬНОСТЬ ИЗ ПЛОСКОСТИ ПОЛА: сколько метров говорит НОМЕР СТРОКИ.

За пределом стерео (`f·b`: 15 м при 256, 61 м при 1024) глубины у субстрата нет ВОВСЕ, а у человека
она остаётся — из перспективы, перекрытия, знакомого размера. Рамка Игоря 07-30: «почему у нас
ограничение 60? у человека такого нет». Ингредиент при этом уже стоит: если пиксель лежит НА ПОЛУ, а
глаз поднят на `h`, то его дальность даётся геометрией без всякого сенсора:

    Z = h·f / (y − y₀),   f = W/(2·tan(FOV/2)),   y₀ — строка горизонта

⇒ строить надо не сенсор, а СЪЁМ. Эта проба решает, стоит ли он того, ДО того как что-то строится.

⚠⚠ ПРЕ-РЕГИСТРАЦИЯ ИЗ МЕХАНИЗМА, до прогона — иначе любой исход объяснится задним числом:
  ① НА ПОЛУ метод обязан быть точным, а ошибка — расти как `Z²`: `dZ/dy = −Z²/(h·f)`, то есть цена
     одной строки при h=1.5, f=128 равна 0.5 м на 10 м и 8.3 м на 40 м. Значит относительная ошибка
     держится примерно ПОСТОЯННОЙ, а абсолютная разлетается — и судить надо ОТНОСИТЕЛЬНОЙ (абсолютный
     бар не может провалиться там, где сигнал мал: на этом проект уже горел на стерео).
  ② НА ВЕЩАХ ВЫШЕ ПОЛА метод обязан ВРАТЬ, и врать В ОДНУ СТОРОНУ: он отвечает дальностью точки
     КАСАНИЯ пола, а видимые пиксели вещи лежат ВЫШЕ неё ⇒ `y` меньше ⇒ `Z` больше. Значит на не-полу
     ждём СИСТЕМАТИЧЕСКУЮ ПЕРЕОЦЕНКУ. **Если врёт не туда — модель не та, и остальное читать нельзя.**
     ⊙ Это не дефект, а подпись: тот же перебор говорит, ГДЕ вещь стоит на земле.

⚠⚠ НЕЦИРКУЛЯРНОСТЬ. `y₀` берётся ГЕОМЕТРИЧЕСКИ — центр кадра, потому что камера захвата смотрит
горизонтально (`Rotation(pitch=0)`, крепление Rigid). Глубины в оценке НЕТ ВООБЩЕ, поэтому согласие с
эталоном информативно. ⊘ Брать `y₀` у `ground_domain` было бы циркулярно: он выводит горизонт ИЗ той
же глубины, которой мы судим. Вторым плечом он всё же печатается — но как ОТДЕЛЬНЫЙ вопрос «сможет ли
орган дать горизонт сам, когда даровой глубины не станет», а не как часть оценки.
⚠ Разделение «пол / не пол» глубину использует, и иначе его не сделать. Она делит ВЫБОРКУ, а не даёт
ответ; оценка от неё не зависит ни в одном пикселе.

⊙ Стык, который меряется ПЕРВЫМ (⓪): планарная ли эталонная глубина или радиальная. Формула даёт
планарную; если эталон радиальный, ошибка поедет к краям кадра как `√(1+((x−cx)/f)²)` (+28% на 0.4
ширины при 90°), и это прочиталось бы как «метод врёт» там, где врёт сверка.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/ground_range_probe.py
     N_FRAMES=200 · BADDLE_RETINA_W=... (закрепить масштаб для A/B)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))
SKY_M = 200.0                      # дальше этого в CARLA только небо (оно лежит на 1000)

from utils.determinism import pin  # noqa: E402

pin()

BANDS = [(2, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, SKY_M)]


def _band_rows(vals, band_of, key):
    """Свести список (корзина, величина) в медиану по корзинам."""
    out = {}
    for b, v in zip(band_of, key):
        out.setdefault(b, []).append(v)
    return out


def main():
    from process.affordance_field import ground_domain
    from process.carla_host import nearness
    from adapters.phase_visual import set_retina, set_optics, focal_px, fov_deg, eye_h

    fd = os.path.join(DATA, "depths.npy")
    ff = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fd) or not os.path.exists(ff):
        print(f"  [SKIP] нужны frames/depths в {DATA}")
        return 1
    D = np.load(fd, mmap_mode="r")
    F = np.load(ff, mmap_mode="r")
    n = min(int(os.environ.get("N_FRAMES", 200)), len(D), len(F))
    H, W = D.shape[1], D.shape[2]
    # ⚠ ОБЪЯВИТЬ ИСТОЧНИК: ширину — из кадра, угол и высоту глаза — те, которыми снята media/
    # (`carla_drive_route_capture`: fov 90, Location(x=1.4, z=1.5)). Не литералы здесь, а объявление,
    # потому что ровно эти две величины входят в формулу и ровно они раньше разъезжались по копиям.
    set_retina(W)
    set_optics(fov_deg=90.0, eye_h=1.5)
    f_px, h_m = focal_px(), eye_h()
    y0_geom = 0.5 * H
    print(f"кадров {n} · {W}×{H} · поле {fov_deg():.0f}° · f {f_px:.0f} px · глаз {h_m:.2f} м")
    print(f"⇒ горизонт геометрически на строке {y0_geom:.0f}; строка под ним стоит "
          f"{h_m * f_px / 1.0:.1f} м … {h_m * f_px / (H - y0_geom):.2f} м у бампера")
    print(f"⊙ цена ОДНОЙ строки = Z²/(h·f): {10 ** 2 / (h_m * f_px):.2f} м на 10 м · "
          f"{40 ** 2 / (h_m * f_px):.1f} м на 40 м — предсказано ДО прогона\n")

    yy = np.arange(H, dtype=float)[:, None]
    dy = yy - y0_geom
    with np.errstate(divide="ignore", invalid="ignore"):
        z_row = np.where(dy > 0.5, h_m * f_px / np.maximum(dy, 1e-9), np.nan)   # [H,1] метры

    # ── ⓪ СТЫК: планарный эталон или радиальный ────────────────────────────────────────────────
    xx = np.arange(W, dtype=float)[None, :]
    off = np.abs(xx - 0.5 * W) / f_px
    radial_gain = np.sqrt(1.0 + off ** 2)          # во столько радиальная больше планарной
    cen, edg = [], []
    for i in range(0, n, max(1, n // 40)):
        z = np.asarray(D[i], dtype=float)
        near = nearness(z)
        y0_gd, lower, excess, gate, _ = ground_domain(near)
        fl = excess <= gate
        zl = z[y0_gd:, :]
        c = (np.abs(xx - 0.5 * W) < 0.06 * W) & fl & (zl > 2) & (zl < SKY_M)
        e = (np.abs(xx - 0.5 * W) > 0.35 * W) & fl & (zl > 2) & (zl < SKY_M)
        for r in range(zl.shape[0]):
            if c[r].sum() >= 4 and e[r].sum() >= 4:
                cen.append(float(np.median(zl[r][c[r]])))
                edg.append(float(np.median(zl[r][e[r]])))
    print("⓪ СТЫК — планарная эталонная глубина или радиальная")
    if len(cen) >= 20:
        ratio = float(np.median(np.asarray(edg) / np.maximum(np.asarray(cen), 1e-9)))
        exp_r = float(np.median(radial_gain[0][np.abs(xx[0] - 0.5 * W) > 0.35 * W]))
        kind = "РАДИАЛЬНАЯ" if ratio > 1.0 + 0.5 * (exp_r - 1.0) else "ПЛАНАРНАЯ"
        print(f"   край/центр одной строки пола: {ratio:.3f} · радиальная дала бы {exp_r:.3f}"
              f" · планарная 1.000  ⇒ эталон {kind}")
        if kind == "РАДИАЛЬНАЯ":
            print("   ⚠ сверка идёт с поправкой: Z_план = Z_радиальная / √(1+((x−cx)/f)²+((y−cy)/f)²)")
    else:
        print("   [мало строк пола для стыка]")
        ratio = 1.0
    planar = not (len(cen) >= 20 and ratio > 1.05)

    # ── ① на ПОЛУ ⊕ ② на ВЕЩАХ ──────────────────────────────────────────────────────────────────
    yy_full = np.arange(H, dtype=float)[:, None]
    off_y = (yy_full - 0.5 * H) / f_px
    to_planar = 1.0 / np.sqrt(1.0 + off ** 2 + off_y ** 2)      # радиальная → планарная
    acc = {"пол": {b: [] for b in BANDS}, "вещи": {b: [] for b in BANDS}}
    step = max(1, n // 120)
    for i in range(0, n, step):
        z = np.asarray(D[i], dtype=float)
        zt = z * to_planar if not planar else z                  # эталон в ПЛАНАРНЫХ метрах
        near = nearness(z)
        y0_gd, lower, excess, gate, _ = ground_domain(near)
        fl = excess <= gate
        zt_l = zt[y0_gd:, :]
        zr_l = np.repeat(z_row[y0_gd:, :], W, axis=1)
        ok = np.isfinite(zr_l) & (zt_l > 1.0) & (zt_l < SKY_M)
        for tag, sel in (("пол", fl & ok), ("вещи", (~fl) & ok)):
            if sel.sum() < 30:
                continue
            for lo, hi in BANDS:
                m = sel & (zt_l >= lo) & (zt_l < hi)
                if m.sum() >= 30:
                    t, p = zt_l[m], zr_l[m]
                    acc[tag][(lo, hi)].append((float(np.median(t)), float(np.median(p)),
                                               float(np.median(np.abs(p - t) / t)),
                                               float(np.median((p - t) / t))))

    for tag, title, pred in (
            ("пол", "① НА ПОЛУ — там, где модель обязана быть ВЕРНА",
             "относительная ошибка держится примерно постоянной, абсолютная растёт как Z²"),
            ("вещи", "② НА ВЕЩАХ ВЫШЕ ПОЛА — там, где модель обязана ВРАТЬ, и вверх",
             "смещение ПОЛОЖИТЕЛЬНО во всех корзинах (дальность точки КАСАНИЯ, не вещи)")):
        print(f"\n{title}")
        print(f"   предсказано до прогона: {pred}")
        print(f"{'дальность, м':<14}{'истинная':>10}{'из строки':>11}{'|ошибка|':>10}"
              f"{'смещение':>11}{'кадров':>8}")
        rows = []
        for lo, hi in BANDS:
            v = acc[tag][(lo, hi)]
            if len(v) < 5:
                continue
            a = np.asarray(v, dtype=float)
            nm = f"{lo:g}–{hi:g}"
            rows.append((nm, float(np.median(a[:, 0])), float(np.median(a[:, 1])),
                         float(np.median(a[:, 2])), float(np.median(a[:, 3])), len(v)))
            print(f"{nm:<14}{rows[-1][1]:>10.1f}{rows[-1][2]:>11.1f}{rows[-1][3]:>9.0%}"
                  f"{rows[-1][4]:>+11.0%}{len(v):>8}")
        if not rows:
            print("   [нет корзины с достаточной выборкой]")
            continue
        if tag == "пол":
            good = [r[0] for r in rows if r[3] < 0.20]
            print(f"   → {'ГОДНО на ' + ', '.join(good) + ' м' if good else 'ГОДНОЙ КОРЗИНЫ НЕТ'}"
                  f"  (бар — ошибка < 20% ОТ САМОЙ ДАЛЬНОСТИ, не в метрах)")
        else:
            pos = sum(1 for r in rows if r[4] > 0.05)
            print(f"   → предсказание {'СБЫЛОСЬ' if pos >= max(2, len(rows) - 1) else 'ПРОВАЛИЛОСЬ'}:"
                  f" смещение вверх в {pos} корзинах из {len(rows)}")
            if pos < max(2, len(rows) - 1):
                print("   ⚠⚠ ВРЁТ НЕ ТУДА ⇒ МОДЕЛЬ НЕ ТА. Числа выше читать нельзя, пока это не понято.")

    # ── ②bis ЧТО СТАВИТ ПОТОЛОК: наклон или неровность пола ────────────────────────────────────
    # Ошибка вышла ИНВАРИАНТНОЙ К РАЗРЕШЕНИЮ (256 и 1024 дают 4-5% и 11-13% в тех же корзинах) ⇒
    # квантование строки ни при чём, и «плотнее источник» этому каналу не платит. Инвариантна к
    # пикселям ровно УГЛОВАЯ ошибка: наклон `θ` двигает горизонт на `θ·f` строк, а относительная
    # ошибка выходит `θ·Z/h` — линейна по дальности и от разрешения не зависит.
    # ⇒ Вопрос, который здесь решается: если горизонт подогнать ПОКАДРОВО по самим пикселям пола,
    # падает ли ошибка? Падает ⇒ дело в НАКЛОНЕ (подвеска, уклон), и горизонт надо ОЦЕНИВАТЬ —
    # это отдельный орган, и он окупается. Не падает ⇒ дело в неровности пола, и потолок физический.
    # ⚠ Подгонка ЧЕСТНА только как ВЕРХНЯЯ ГРАНИЦА: она подсматривает в эталон и говорит «сколько
    # можно было бы выиграть», а не «сколько выиграем». Строить на ней нельзя, решать — можно.
    print("\n②bis ПОТОЛОК — наклон или неровность? (горизонт подогнан ПОКАДРОВО по эталону)")
    fitted, base, thetas = [], [], []
    for i in range(0, n, step):
        z = np.asarray(D[i], dtype=float)
        near = nearness(z)
        y0_gd, lower, excess, gate, _ = ground_domain(near)
        fl = excess <= gate
        zt_l = z[y0_gd:, :]
        rows = np.arange(y0_gd, H, dtype=float)[:, None] + 0.0 * zt_l
        # ⚠⚠ ТОЛЬКО СТРОКИ НИЖЕ ГОРИЗОНТА. `ground_domain` возвращает y0=8 — верх ПРОЕЗЖЕЙ области,
        # а не горизонт (см. ③), поэтому его «пол» покрывает и то, что выше горизонта, где модель
        # `y = y₀ + h·f/Z` не действует ВООБЩЕ. Первая версия подгонки этого не отсекала, и мусор
        # утянул прямую: наклон −13.7°, ошибка 3% → 64%. Подгонка, ухудшающая ответ в двадцать раз,
        # это баг пробы, а не свойство мира — ровно то, что в чек-листе записано про свою пробу.
        m = fl & (zt_l > 5) & (zt_l < 60) & (rows > y0_geom + 2)
        if m.sum() < 200:
            continue
        # y = y₀ + h·f/Z — прямая в координатах (1/Z, y); её свободный член И ЕСТЬ горизонт
        inv = 1.0 / zt_l[m]
        yv = rows[m]
        A = np.vstack([inv, np.ones_like(inv)]).T
        sol, *_ = np.linalg.lstsq(A, yv, rcond=None)
        y0_fit = float(sol[1])
        thetas.append(np.degrees(np.arctan((y0_fit - y0_geom) / f_px)))
        # ⚠⚠ СУДИТЬ ПО ДАЛЬНЕЙ КОРЗИНЕ, а не по всему 5–60. Пикселей пола подавляюще больше ВБЛИЗИ,
        # где ошибка и так 1-2%, и они топят весь эффект: первая версия печатала «3% → 3%» и
        # объявляла наклон невиновным, хотя дальний хвост — единственное место, где вопрос живёт.
        far = m & (zt_l >= 20)
        for y0_use, sink in ((y0_geom, base), (y0_fit, fitted)):
            zr = np.where(rows - y0_use > 0.5, h_m * f_px / np.maximum(rows - y0_use, 1e-9), np.nan)
            ok = far & np.isfinite(zr)
            if ok.sum() >= 50:
                sink.append(float(np.median(np.abs(zr[ok] - zt_l[ok]) / zt_l[ok])))
    if len(fitted) >= 10:
        b, fi = float(np.median(base)), float(np.median(fitted))
        th = np.asarray(thetas)
        print(f"   ошибка 20–60 м: горизонт геометрический {b:.0%} → подогнанный {fi:.0%}"
              f"  ({'НАКЛОН — горизонт стоит оценивать' if fi < 0.6 * b else 'НЕ наклон — потолок физический'})")
        print(f"   найденный наклон: медиана {np.median(th):+.2f}° · разброс "
              f"{np.percentile(th, 10):+.2f}…{np.percentile(th, 90):+.2f}° · σ {np.std(th):.2f}°")
        print(f"   ⊙ σ наклона {np.std(th):.2f}° ⇒ неустранимая относительная ошибка"
              f" ~{np.radians(np.std(th)) * 40 / h_m:.0%} на 40 м даже при идеальной СРЕДНЕЙ калибровке")
    else:
        print("   [мало кадров с пригодным полом]")

    # ── ③ сможет ли орган дать горизонт САМ ────────────────────────────────────────────────────
    gd, geo = [], y0_geom
    for i in range(0, n, step):
        near = nearness(np.asarray(D[i], dtype=float))
        gd.append(float(ground_domain(near)[0]))
    g = np.asarray(gd)
    print(f"\n③ ГОРИЗОНТ — геометрический {geo:.0f} против того, что находит `ground_domain`")
    print(f"   ground_domain: медиана {np.median(g):.0f} · квартили {np.percentile(g, 25):.0f}"
          f"/{np.percentile(g, 75):.0f} · расхождение с геометрией {np.median(np.abs(g - geo)):.0f} строк")
    err_m = [abs(h_m * f_px / max(abs(v - geo), 1e-9)) for v in g if abs(v - geo) > 0.5]
    print(f"   ⊙ Смысл расхождения: строка горизонта ошибается ⇒ вся шкала едет. Одна строка стоит"
          f" {10 ** 2 / (h_m * f_px):.2f} м на 10 м и {40 ** 2 / (h_m * f_px):.1f} м на 40 м,"
          f" значит {np.median(np.abs(g - geo)):.0f} строк — это уже не поправка, а другой ответ.")
    print("   ⊘ Для оценки выше НЕ использован: горизонт из глубины сделал бы согласие циркулярным.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
