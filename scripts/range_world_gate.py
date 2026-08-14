"""range_world_gate — ПЯТОЕ СЕМЕЙСТВО ПРОТИВ ИСТИНЫ МИРА, и рядом тот канал, что стои́т.

⊙ Гейт на подключение (`vision-primitive.ru.md` §7): считывание обязано воспроизвести число СВОЕГО
органа на РЕАЛЬНОМ входе. Органа для дальности-из-движения нет вовсе, поэтому судьёй берётся
ИСТИНА МИРА — ровно как это было сделано для надвигания 08-08, — а соперником то, на что поле
опирается СЕЙЧАС.

⚠⚠ СОПЕРНИК НАЗВАН И ПЕЧАТАЕТСЯ В ТОЙ ЖЕ ТАБЛИЦЕ (правило: соперника новому носителю не выбирать
себе по вкусу). Это **ПЛОСКОСТЬ ПОЛА** `z = f/dy` — дальность, которую поле получает по СТРОКЕ.
Она не соломенное чучело: `vision-channel.md` §III мерит её лучшей из двух на дороге под колёсами
(ошибка 0.19 px против 1.21 у фазы), и именно она держит дальность за пределом стереопары.
⊙ Её и надо обыграть ТАМ, ГДЕ ОНА ЛОЖНА ПО ПОСТРОЕНИЮ — на всём, что торчит из пола.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА ПРИБОРА. Печатается ПРОЕЗД между парой кадров и доля кадров, где он набрался.
    Проезд нулевой ⇒ семейство вырождено в тождество, и всё ниже читать нельзя.
  ① СОГЛАСИЕ С ИСТИНОЙ — ранговое (Спирмен), на клетках С ПРИТЯЗАНИЕМ. Ранговое, потому что
    вопрос «правильно ли упорядочено по дальности», а не «сошлось ли в единицах».
  ② ГДЕ КАЖДЫЙ ПРАВ — разбивка по ВЫСОТЕ НАД ДОРОГОЙ истины, а не по дальности:
    · **на полу** (h ≈ 0) плоскость обязана ВЫИГРАТЬ: там её модель точна по построению;
    · **на торчащем** (h > 0) плоскость обязана ПРОИГРАТЬ: она ставит вещь туда, где под ней
      лежал бы асфальт. Это и есть тот дефект, из-за которого машина на 30 м попадала на 60.
    Не разойдутся ⇒ считывание не покупает того, ради чего строилось.
  ③ ПОКРЫТИЕ. Доля кадра, получившая притязание. Мало ⇒ форма верна, а канал молчит.
  ④ ЧУЖОЕ ДВИЖЕНИЕ. Доля клеток без объяснения НИ ОДНОЙ дальностью — на пустой дороге она есть
    ЛОЖНАЯ ТРЕВОГА целиком (мир статичен кроме меня), с трафиком к ней добавляется сигнал.
  ⑦ ГДЕ В ПОЛЕ ОНО РАБОТАЕТ — разбивка по ЭКСЦЕНТРИСИТЕТУ (угол от фокуса расширения), добавлено
    08-15. ⊙⊙⊙⊙ Это не ещё один срез, а вопрос к САМОМУ ОСНОВАНИЮ прежнего вердикта: при
    поступательном движении смещение точки в кадре растёт с расстоянием от фокуса расширения, а В
    САМОМ ФОКУСЕ оно РОВНО НОЛЬ. Значит дальность-из-движения вырождена в центре ПО ПОСТРОЕНИЮ, и
    «проигрывает плоскости ВЕЗДЕ» (W1bis) снято на кадре 90°, где почти вся площадь — малые углы.
    · ошибка из движения ПАДАЕТ к краю, а плоскость к нему безразлична ⇒ закон есть, и он говорит,
      что расширение поля даёт органу ту область, где он силён (проверять потом ПОВЕДЕНИЕМ);
    · не падает ⇒ дело не в эксцентриситете, и широкое поле параллаксу ничего не покупает.
    ⚠ Судья тот же и ЗДЕСЬ ЖЕ, на узком поле: заводить широкому полю свою истину значило бы вернуть
    в дерево камеру глубины, которую четыре сессии выпалывали.

⚠ ЧЕСТНАЯ ГРАНИЦА, названная заранее: фокус расширения берётся ГЕОМЕТРИЧЕСКИ (горизонт ⊕ центр),
то есть предполагается прямолинейный ход. На повороте он уезжает, и там считывание обязано портиться
— это НЕ лечится здесь и подлежит отдельному замеру (свой курс субстрат читает считыванием ②).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/range_world_gate.py
     RW_FRAMES (300) · RW_SEED (0) · RW_TRAFFIC (0.0) · RW_TRAVEL — проезд пары, высоты глаза (2.0)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("RW_FRAMES", 300))
SEED = int(os.environ.get("RW_SEED", 0))
TRAFFIC = float(os.environ.get("RW_TRAFFIC", 0.0))
TRAVEL = float(os.environ.get("RW_TRAVEL", 2.0))
GH, GW = 144, 256                      # тот же кадр, которым живёт поле
from process.affordance_field import Z_MAX as Z_MAX_H  # noqa: E402
from process.carla_host import _DEPTH_SCALE as SC  # noqa: E402
Z_MIN, Z_MAX, NCAND, WIN = 2.5, 60.0, 24, 9

from utils.determinism import pin  # noqa: E402

pin()


def _small(a, shape):
    from scipy.ndimage import zoom as _z
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    return _z(a, (shape[0] / a.shape[0], shape[1] / a.shape[1]), order=1).astype(np.float32)


def spearman(x, y):
    if x.size < 20:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean(); ry -= ry.mean()
    d = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / d) if d > 1e-9 else float("nan")


def main():
    from process.delay_compare import best_fit, range_from_motion, shift_x
    from process.metadrive_world import MetaDriveWorld

    world = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=TRAFFIC)
    law = dict(zip(("fov_deg", "v_design", "eye_h", "horizon_frac"), (None,) * 4))
    lw = world.depth_law()
    law = lw if isinstance(lw, dict) else {"fov_deg": 90.0, "horizon_frac": 0.5, "eye_h": 1.5}
    eye_h = float(law.get("eye_h", 1.5)) or 1.5
    hf = float(law.get("horizon_frac", 0.5))
    fov = float(law.get("fov_deg", 90.0))
    f_px = 0.5 * GW / np.tan(np.radians(fov) * 0.5)
    foe = (hf * GH, GW * 0.5)
    dy = (np.arange(GH, dtype=np.float32) - hf * GH)[:, None]
    z_plane = np.where(dy > 1e-6, f_px / np.maximum(dy, 1e-6), np.inf).astype(np.float32)
    z_plane = np.repeat(z_plane, GW, axis=1)

    ring, pairs = [], 0
    acc = {k: [] for k in ("sp_m", "sp_p", "cov", "unex", "trav", "yaw")}
    lay = {k: {"m": [], "p": [], "n": 0} for k in ("пол", "торчит")}
    # ⑦ УГОЛ ОТ ФОКУСА РАСШИРЕНИЯ — величина, в которой живёт смещение: `Δ ∝ tan(e)`, в самом
    # фокусе ноль. Считается один раз: сетка кадра не меняется.
    _rr, _cc = np.mgrid[0:GH, 0:GW].astype(np.float32)
    ECC = np.degrees(np.arctan(np.hypot(_rr - foe[0], _cc - foe[1]) / f_px))
    ECC_EDGES = (0.0, 10.0, 20.0, 30.0, 90.0)
    ecc = [{"m": [], "p": [], "n": 0} for _ in range(len(ECC_EDGES) - 1)]
    hon = {b: [] for b in range(4)}
    hp = {b: [] for b in range(4)}
    clip_lo, clip_hi = [], []
    try:
        for i in range(FRAMES):
            world.step(0.06, steer=0.0, throttle=0.35)
            frame = world.render()
            if world.depth is None:
                continue
            g = _small(frame, (GH, GW))
            s_now = float(world.s) / eye_h                      # путь в ВЫСОТАХ ГЛАЗА
            # ⊗⊗⊗⊗ `world.depth` — БЛИЗОСТЬ, А НЕ МЕТРЫ. Первая редакция делила её на высоту
            # глаза и звала дальностью: ранг с плоскостью вышел −0.999 (идеальная
            # АНТИкорреляция — близость растёт вниз, дальность падает), а «ошибка 0.23 на
            # полу» была отбором клеток, где два РАЗНЫХ числа случайно совпали. Это тот самый
            # стык, что не меняет СЧЁТ и меняет СОДЕРЖИМОЕ. Перевод — тот же, что у продакшена.
            _n = np.clip(_small(world.depth, (GH, GW)), 0.0, SC)
            ring.append((s_now, g, (Z_MAX_H * (1.0 - _n / SC)).astype(np.float32)))
            ring[:] = [r for r in ring if s_now - r[0] <= 4.0 * TRAVEL]
            older = [r for r in ring if s_now - r[0] >= TRAVEL]
            if not older:
                continue
            s_old, g_old, _ = older[-1]
            t = s_now - s_old
            z_truth = ring[-1][2]
            # ⊗⊗⊗⊗ СНАЧАЛА СНЯТЬ СВОЙ ПОВОРОТ, ПОТОМ СПРАШИВАТЬ ДАЛЬНОСТЬ. Газ без руля в городе
            # не есть прямолинейный ход: дорога изгибается, машина рыскает, и за 3 м проезда кадр
            # уезжает вбок на десятки пикселей. Зум вокруг фокуса такого не описывает НИ ОДНИМ
            # кандидатом ⇒ первая редакция мерила рыскание и читала его как «дальности нет».
            # ⊙ Это не костыль прибора, а порядок, записанный у надвигания: «`prev` обязан быть
            # УЖЕ СНЕСЁН моим движением». Своё вращение — считывание ②, то же ядро, семейство сдвиг.
            _sh, _ag, _ = best_fit(g, g_old, shift_x, range(-40, 41, 2), identity=0)
            g_old = np.roll(g_old, int(_sh or 0), axis=1)
            acc["yaw"].append(abs(float(_sh or 0)))
            z, a, _m, pk = range_from_motion(g, g_old, t, foe, Z_MIN, Z_MAX,
                                             n=NCAND, win=WIN)
            pairs += 1
            acc["trav"].append(t)
            # ⊙ ПРИТЯЗАНИЕ — СУБСТРАТ-ОТНОСИТЕЛЬНОЕ: верхняя половина СВОИХ же согласий этого кадра.
            # Абсолютный бар был бы магической константой, а шкала `agree` у каждой сцены своя.
            fin = (np.isfinite(a) & np.isfinite(z) & np.isfinite(z_plane)
                   & (z_truth > Z_MIN) & (z_truth < Z_MAX))
            if fin.sum() < 200:
                continue
            claim = fin & (a >= np.nanmedian(a[fin]))
            acc["cov"].append(float(claim.mean()))
            acc["unex"].append(float((fin & (a < 0.3)).mean()))
            # ⑤ ЧЕСТНО ЛИ ПРИТЯЗАНИЕ — единственный вопрос, решающий, можно ли это подключать
            # вообще. Если ошибка НЕ падает с согласием, то `agree` не уверенность, а украшение,
            # и тогда считывание вредно даже там, где случайно право.
            qs = np.nanquantile(a[fin], [0.0, 0.5, 0.8, 0.95, 1.0])
            for _b in range(4):
                _s = fin & (a >= qs[_b]) & (a <= qs[_b + 1])
                if _s.sum() > 100:
                    hon[_b].append(float(np.median(np.abs(z[_s] - z_truth[_s]))))
            # то же по ОДИНОЧЕСТВУ пика — соперник согласия за право быть притязанием
            qp = np.nanquantile(pk[fin], [0.0, 0.5, 0.8, 0.95, 1.0])
            for _b in range(4):
                _s = fin & (pk >= qp[_b]) & (pk <= qp[_b + 1])
                if _s.sum() > 100:
                    hp[_b].append(float(np.median(np.abs(z[_s] - z_truth[_s]))))
            _top = fin & (a >= np.nanquantile(a[fin], 0.95))
            if _top.sum() > 100:
                clip_lo.append(float(np.mean(z[_top] <= Z_MIN * 1.02)))
                clip_hi.append(float(np.mean(z[_top] >= Z_MAX * 0.98)))
            acc["sp_m"].append(spearman(z[claim], z_truth[claim]))
            acc["sp_p"].append(spearman(z_plane[claim], z_truth[claim]))
            # ② ВЫСОТА НАД ДОРОГОЙ У ИСТИНЫ — то, чем плоскость ложна по построению
            h_true = 1.0 - z_truth / np.maximum(z_plane, 1e-6)
            for nm, sel in (("пол", claim & (np.abs(h_true) < 0.05)),
                            ("торчит", claim & (h_true > 0.25))):
                if sel.sum() < 100:
                    continue
                lay[nm]["m"].append(float(np.median(np.abs(z[sel] - z_truth[sel]))))
                lay[nm]["p"].append(float(np.median(np.abs(z_plane[sel] - z_truth[sel]))))
                lay[nm]["n"] += int(sel.sum())
            # ⑦ то же самое, но по УГЛУ ОТ ФОКУСА — там живёт само смещение
            for _b in range(len(ECC_EDGES) - 1):
                _s = claim & (ECC >= ECC_EDGES[_b]) & (ECC < ECC_EDGES[_b + 1])
                if _s.sum() < 100:
                    continue
                ecc[_b]["m"].append(float(np.median(np.abs(z[_s] - z_truth[_s]))))
                ecc[_b]["p"].append(float(np.median(np.abs(z_plane[_s] - z_truth[_s]))))
                ecc[_b]["n"] += int(_s.sum())
    finally:
        world.close()

    mn = lambda v: float(np.nanmean(v)) if v else float("nan")   # noqa: E731
    print("=" * 92)
    print("⑤ ДАЛЬНОСТЬ ИЗ ДВИЖЕНИЯ ПРОТИВ ИСТИНЫ МИРА — и рядом ПЛОСКОСТЬ ПОЛА, на которую поле опирается")
    print(f"кадров {FRAMES} · сид {SEED} · трафик {TRAFFIC} · пар {pairs} · "
          f"проезд пары {mn(acc['trav']):.2f} высот ({mn(acc['trav']) * eye_h:.2f} м)")
    ok0 = mn(acc["trav"]) > 0.5 * TRAVEL and pairs > 20
    print(f"  ⓪ {'ПРОЕЗД ЕСТЬ' if ok0 else '⚠⚠ ПРОЕЗДА НЕТ — семейство вырождено, ниже не читать'}")
    if not ok0:
        return 1
    print(f"\n① СОГЛАСИЕ С ИСТИНОЙ (ранговое, на клетках с притязанием)")
    print(f"   ИЗ ДВИЖЕНИЯ {mn(acc['sp_m']):+.3f}      ПЛОСКОСТЬ ПОЛА {mn(acc['sp_p']):+.3f}")
    print(f"\n② ГДЕ КАЖДЫЙ ПРАВ — ошибка в высотах глаза, разбивка по ВЫСОТЕ НАД ДОРОГОЙ у истины\n")
    print(f"{'слой':>10}{'из движения':>15}{'плоскость':>13}{'клеток':>10}")
    for nm in ("пол", "торчит"):
        d = lay[nm]
        if not d["m"]:
            print(f"{nm:>10}{'— не набралось':>15}")
            continue
        print(f"{nm:>10}{mn(d['m']):>15.2f}{mn(d['p']):>13.2f}{d['n']:>10}")
    print("  ⇒ пре-регистрация: на ПОЛУ плоскость обязана выиграть (её модель там точна),")
    print("    на ТОРЧАЩЕМ — проиграть (она ставит вещь туда, где под ней лежал бы асфальт).")
    # ⑤ ЕДИНСТВЕННЫЙ ВОПРОС, РЕШАЮЩИЙ, МОЖНО ЛИ ЭТО ПОДКЛЮЧАТЬ ВООБЩЕ. Ошибка обязана ПАДАТЬ с
    # согласием: иначе `agree` не уверенность, а украшение, и считывание вредно даже там, где
    # случайно право — ровно та болезнь, что уже названа у канала («уверенность не знает, что он ослеп»).
    print("\n⑤ ЧЕСТНО ЛИ ПРИТЯЗАНИЕ — ошибка по децилям СОБСТВЕННОГО согласия\n")
    print(f"{'дециль':>22}{'по СОГЛАСИЮ':>15}{'по ОДИНОЧЕСТВУ пика':>22}")
    _nm = ("нижняя половина", "50-80%", "80-95%", "верхние 5%")
    for _b in range(4):
        if hon[_b]:
            print(f"{_nm[_b]:>22}{mn(hon[_b]):>15.2f}"
                  f"{(mn(hp[_b]) if hp[_b] else float('nan')):>22.2f}")
    _ok5 = bool(hon[0]) and bool(hon[3]) and mn(hon[3]) < 0.5 * mn(hon[0])
    print(f"  ⇒ {'ПРИТЯЗАНИЕ ЧЕСТНО' if _ok5 else '⚠⚠ СОГЛАСИЕ НЕ ЕСТЬ УВЕРЕННОСТЬ'}: "
          "ошибка обязана ПАДАТЬ с согласием")
    # ⊙ ОШИБКА ≈ РАЗМАХУ ШКАЛЫ — подозрение на ЗАЖИМ, а не на промах. Печатается, куда сел ответ:
    # доля клеток на нижнем и верхнем упоре у самых уверенных. Упор ⇒ семейство вырождено (все
    # кандидаты одинаково хороши), и аргмакс берёт край, оставаясь «уверенным».
    print(f"\n⑥ КУДА СЕЛ ОТВЕТ у верхних 5% согласия: на упоре Z_MIN {100 * mn(clip_lo):.1f}% · "
          f"на упоре Z_MAX {100 * mn(clip_hi):.1f}%")
    # ⑦ ГДЕ В ПОЛЕ ОНО РАБОТАЕТ. Смещение при проезде растёт как `tan(угол от фокуса)` и в самом
    # фокусе равно нулю ⇒ орган вырожден в центре ПО ПОСТРОЕНИЮ, и усреднение по кадру (где почти
    # вся площадь — малые углы) отвечает не на тот вопрос, что «где он силён».
    print("\n⑦ ГДЕ В ПОЛЕ ОНО РАБОТАЕТ — ошибка по УГЛУ ОТ ФОКУСА РАСШИРЕНИЯ\n")
    print(f"{'пояс':>12}{'из движения':>15}{'плоскость':>13}{'клеток':>10}")
    for _b in range(len(ECC_EDGES) - 1):
        d = ecc[_b]
        _lbl = f"{ECC_EDGES[_b]:.0f}-{min(ECC_EDGES[_b + 1], 45.0):.0f}°"
        if not d["m"]:
            print(f"{_lbl:>12}{'— не набралось':>15}")
            continue
        print(f"{_lbl:>12}{mn(d['m']):>15.2f}{mn(d['p']):>13.2f}{d['n']:>10}")
    _in, _out = ecc[0], ecc[-1]
    _falls = bool(_in["m"]) and bool(_out["m"]) and mn(_out["m"]) < mn(_in["m"])
    print(f"  ⇒ {'ОШИБКА ПАДАЕТ К КРАЮ — закон есть, и он предсказывает выигрыш от ШИРОКОГО поля' if _falls else 'к краю НЕ падает ⇒ дело не в эксцентриситете, широкое поле параллаксу не покупает'}")
    print("    ⚠ это предсказание, а не результат: расширение судится ПОВЕДЕНИЕМ, не этой таблицей")
    print(f"\n③ ПОКРЫТИЕ: притязание у {100 * mn(acc['cov']):.1f}% кадра")
    print(f"④ БЕЗ ОБЪЯСНЕНИЯ НИ ОДНОЙ ДАЛЬНОСТЬЮ: {100 * mn(acc['unex']):.2f}% кадра"
          + (" — при traffic=0 это ЛОЖНАЯ ТРЕВОГА целиком" if TRAFFIC == 0.0 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
