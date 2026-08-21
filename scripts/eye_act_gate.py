"""eye_act_gate — ГЛАЗ ПОВЕРНУЛСЯ, А ДАЛЬНОСТИ НЕ ПОЕХАЛИ. Гейт провода ДО всякого потребителя.

⊙⊙⊙⊙ ПОВОД (E1 роадмапа). `world.look()` построен 08-14 и НЕ ЗОВЁТ НИКТО: `heading_frac` в дереве
тождественно 0.5, а значит половина `eye_pose` НИ РАЗУ не исполнялась. Прежде чем заводить ей
потребителя, надо знать, что провод «поворот → закон → геометрия поля» вообще несёт величину: иначе
акт глаза окажется правкой, судимой эталоном, чей размах больше её эффекта.

## ЧТО СУДИТСЯ

Поворот глаза — АКТ, и потому он известен ЗАРАНЕЕ (эфферентная копия). Мир от него не меняется ⇒
дальность и боковое смещение КАЖДОЙ мировой точки обязаны остаться прежними. Это алгебраический
инвариант, а не сводка: его нарушение считается заранее и печатается рядом с наблюдённым.

  A · ПОСАДКА          — глаз прямо, закон посадочный
  B · ПОВОРОТ ⊕ ЗАКОН  — глаз повёрнут, закон пересчитан (`eye_pose`)          ← подсудимый
  C · ПОВОРОТ БЕЗ ЗАКОНА — тот же повёрнутый кадр, прочитанный СТАРЫМ законом  ← КАНАРЕЙКА

⊙⊙ C — не украшение, а право гейта быть зелёным: без неё «B ≈ A» читается как здоровье и при
мёртвом проводе (поворот, который ничего не сдвинул, даёт тот же ноль). Прибор без канарейки есть
мнение — правило дома, купленное 08-11 ценой 84% ложных.

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА. `look(0, 0)` обязан вернуть закон и обе карты БИТ В БИТ посадочными. Не сошлось ⇒
    читать ниже нельзя: прибор мерит не то, чем живёт орган.
    ⊕ Печатается САМ сдвиг закона (hf · xf) — нулевой сдвиг при ненулевом повороте означает, что
    подсудимого нет, и все три ветви обязаны совпасть по построению.
  ⓪bis ОТЛИЧАЕТСЯ ЛИ КАРТИНКА — и это НЕ формальность, а третий случай одного класса в этом файле
    (`render`: «`perceive` принимает `hpr` и игнорирует его без `new_parent_node`» · `_depth_m`:
    «взгляд назад давал кадр БАЙТ В БАЙТ передний»). Первая редакция гейта его не спросила и
    получила ветвь C, совпавшую с A БИТ В БИТ при заведомо разном законе. Мерится не «зовётся ли»,
    а средняя |Δ| яркости ⊕ ИЗМЕРЕННЫЙ горизонтальный сдвиг против предсказанного `f·tan(курс)`.
    ⊙⊙⊙⊙ И ОНА ЖЕ НАЗВАЛА ЦЕНУ АКТА, КОТОРУЮ ПОТРЕБИТЕЛЬ ОБЯЗАН ЗНАТЬ: `perceive` БЕЗ
    `new_parent_node` не шагает движок, а ЧИТАЕТ БУФЕР. Поза применяется `track` немедленно, а
    картинка приходит со СЛЕДУЮЩИМ шагом ⇒ поворот вступает в силу через кадр, и закон обязан
    сниматься ПОСЛЕ рендера, а не сразу за `look`. Иначе геометрия уедет вперёд своей картинки —
    ровно тот рассинхрон, ради поимки которого гейт и писался.
  ① ДАЛЬНОСТЬ ПОЛА ПРОТИВ ИСТИНЫ МИРА — медиана |Z − Z_ист|/Z_ист на клетках ДОРОГИ (метка мира,
    независимая от нашей геометрии), Z_ист ∈ [3, 30] высот глаза. Собственная шкала прибора —
    разброс этой же величины между соседними кадрами ветви A.
    · B ≈ A и C ХУЖЕ ⇒ горизонт доезжает и работает;
    · B ≈ C ⇒ провод ИНЕРТЕН (закон не участвует в геометрии) — потребителя заводить нечему;
    · B ХУЖЕ A ⇒ `eye_pose` врёт формой, и правку надо искать в ней, а не у потребителя.
  ② КУРС — КАРТИНКА ПРОТИВ ЗАКОНА, в одних единицах (пиксели сетки). Точка схода уезжает при
    повороте на `f·tan(dh)`, и это ровно то, что объявляет `heading_frac`. Меряется сдвиг ПОЛОСЫ
    ВОКРУГ ГОРИЗОНТА (далёкое содержимое ⇒ чистая трансляция, без tan-растяжки краёв) и ставится
    рядом со сдвигом, который объявил закон. Совпали по знаку и величине ⇒ провод курса верен;
    ПРОТИВОПОЛОЖНЫ по знаку ⇒ у `eye_pose` перевёрнут знак, и это не ловится чтением кода, потому
    что при неподвижной посадке величина тождественно 0.5 и молчит.
    ⊗ ЗДЕСЬ СТОЯЛО ПОЛОТНО В МИРЕ (центр ⊕ ширина дороги) — снято как НЕ СУДЬЯ: поворот срезает
    край кадра, полоса дальности захватывает другой кусок дороги, и ширина «полотна» гуляла
    10.6 → 8.3 между ветвями, читающими ОДНУ картинку. Прибор мерил свою выборку, а не курс.

⚠ ЧЕСТНАЯ ГРАНИЦА, названная заранее: поворот СРЕЗАЕТ край кадра, и выборка клеток у ветвей разная.
Поэтому судятся величины, устойчивые к обрезке (медиана относительной ошибки в фиксированном
диапазоне дальности · сдвиг узкой полосы), а не покрытие и не среднее по кадру.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/eye_act_gate.py
     EA_FRAMES (40) · EA_SEED (0) · EA_YAW (6.0) · EA_PITCH (3.0) — градусы поворота глаза
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import math  # noqa: E402

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("EA_FRAMES", 40))
SEED = int(os.environ.get("EA_SEED", 0))
YAW = float(os.environ.get("EA_YAW", 6.0))
PITCH = float(os.environ.get("EA_PITCH", 3.0))
GH, GW = 144, 256                      # тот же кадр, которым живёт поле
Z_LO, Z_HI = 3.0, 30.0                 # полоса дальности для ①, в высотах глаза

from process.affordance_field import Z_MAX as Z_MAX_H  # noqa: E402
from process.carla_host import _DEPTH_SCALE as SC  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()


def _small(a, shape, nearest=False):
    from scipy.ndimage import zoom as _z
    a = np.asarray(a)
    if a.ndim == 3:
        a = a.mean(-1)
    return _z(a.astype(np.float32), (shape[0] / a.shape[0], shape[1] / a.shape[1]),
              order=0 if nearest else 1).astype(np.float32)


def _settle(world):
    """Дать движку перерисовать буфер под новой позой — тем же способом, каким это делает сам
    `perceive`, когда ему меняют позу (`taskMgr.step()` дважды). Физику это не двигает: газ не
    подан, и путь тела печатается прибором отдельно."""
    for _ in range(2):
        world.env.engine.taskMgr.step()


def _read(world, law):
    """Геометрия поля на ЭТОМ кадре и ЭТОМ законе — продакшен-путём, без зеркал формул.

    ⊙ Величины берутся у самого поля (`world_zx`), а не пересчитываются здесь: зеркало однажды
    разошлось бы с оригиналом, и гейт судил бы себя."""
    from process.eye_field import EyeField
    from process.video import _floor_q_rows as _floor_nearness

    dep = _small(world.depth, (GH, GW))
    img = _small(world.frame_hi, (GH, GW))
    f = EyeField()
    f.build(np.asarray(dep, dtype=float), image=np.repeat(img[..., None], 3, axis=2),
            speed_frac=0.5, law=law, floor=_floor_nearness(GH, GW, law), dt_s=0.18)
    if getattr(f, "state", None) is None:
        return None
    Z, X = f.world_zx()
    r0 = f.y0
    # истина мира и метка дороги — в той же сетке, срезанные тем же горизонтом
    z_true = (Z_MAX_H * (1.0 - np.clip(_small(world.depth, (GH, GW)), 0.0, SC) / SC))[r0:r0 + Z.shape[0]]
    road = (_small(world.semantic, (GH, GW), nearest=True) >= 0.5)[r0:r0 + Z.shape[0]]
    return {"Z": np.asarray(Z, dtype=float), "X": np.asarray(X, dtype=float),
            "zt": np.asarray(z_true, dtype=float), "road": road}


def _lane_under(r):
    """③ КРАЯ ПОЛОТНА В МИРЕ (X, высоты глаза) — величина, которой живёт РУЛЬ.

    ⊗⊗ ДВЕ РЕДАКЦИИ ДО ЭТОЙ МЕРИЛИ СВОЮ ВЫБОРКУ, А НЕ МИР, и обе выглядели правдоподобно:
    · МЕДИАНА по клеткам дороги ПОД БАМПЕРОМ — там полотно ШИРЕ КАДРА, множество его столбцов
      есть весь кадр, и медиана даёт середину КАДРА. Ветвь с повёрнутой картинкой и старым
      законом выходила равной посадочной (Δ −0.002) при заведомо уехавшей дороге;
    · та же медиана на Z ∈ [4, 8] — край уже срезается поворотом, и «ширина полотна» гуляла
      10.6 → 8.3 между ветвями, читающими ОДНУ картинку.
    ⇒ Берутся КРАЯ (перцентили 5/95) на Z ∈ [8, 15]: там оба края лежат в кадре с запасом,
    больши́м, чем сдвиг обзора от поворота, и это НАСТОЯЩИЕ мировые линии, а не обрез кадра."""
    if r is None:
        return (float("nan"),) * 2
    sel = r["road"] & np.isfinite(r["X"]) & (r["zt"] > 8.0) & (r["zt"] < 15.0)
    if sel.sum() < 100:
        return (float("nan"),) * 2
    x = r["X"][sel]
    return float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))


def _err_floor(r):
    """① относительная ошибка дальности на ДОРОГЕ — то, чем живёт поле, а не доля кадра."""
    if r is None:
        return float("nan"), 0
    sel = r["road"] & np.isfinite(r["Z"]) & (r["zt"] > Z_LO) & (r["zt"] < Z_HI)
    if sel.sum() < 200:
        return float("nan"), int(sel.sum())
    return float(np.median(np.abs(r["Z"][sel] - r["zt"][sel]) / r["zt"][sel])), int(sel.sum())


def main():
    from process.metadrive_world import MetaDriveWorld

    from measure_ops import best_fit, shift_x

    world = MetaDriveWorld(lights=[], city=True, seed=SEED, traffic=0.0)
    acc = {k: {"err": [], "n": [], "xl": [], "xr": []} for k in "ABC"}
    zero_ok, law_seen, pairs = [], [], 0
    pic = {"d": [], "sh": [], "d0": [], "ds": [], "shb": [], "law_px": []}
    law0 = None
    try:
        for i in range(FRAMES + 6):
            world.step(0.06, steer=0.0, throttle=0.35)
            world.render()
            if world.depth is None or world.semantic is None:
                continue
            law0 = dict(world.depth_law())
            if i < 6:                      # прогрев: горизонт посадки мерится по прямому взгляду
                continue
            A = _read(world, law0)
            img0 = _small(world.frame_hi, (GH, GW))

            # ⓪ САМОПРОВЕРКА — нулевой поворот обязан быть тождеством, и закону, и картам.
            # ⊙ Через ТУ ЖЕ перерисовку, что и поворот: иначе шкала |Δ| считалась бы по одному
            # буферу и объявила бы нулём то, что на деле есть ход мира за два шага движка.
            s_a = float(world.s)
            world.look(0.0, 0.0)
            _settle(world)
            world.render()
            pic["d0"].append(float(np.mean(np.abs(_small(world.frame_hi, (GH, GW)) - img0))))
            law_z = dict(world.depth_law())
            Zc = _read(world, law_z)
            zero_ok.append(bool(law_z == law0 and Zc is not None and A is not None
                                and np.array_equal(np.nan_to_num(Zc["Z"], nan=-1.0),
                                                   np.nan_to_num(A["Z"], nan=-1.0))
                                and np.array_equal(np.nan_to_num(Zc["X"], nan=-1.0),
                                                   np.nan_to_num(A["X"], nan=-1.0))))

            # B/C — ОДИН И ТОТ ЖЕ повёрнутый кадр, прочитанный ДВУМЯ законами
            world.look(YAW, PITCH)
            _settle(world)
            world.render()
            pic["ds"].append(abs(float(world.s) - s_a))
            law1 = dict(world.depth_law())
            law_seen.append((float(law1.get("horizon_frac", 0.5)) - float(law0.get("horizon_frac", 0.5)),
                             float(law1.get("heading_frac", 0.5)) - float(law0.get("heading_frac", 0.5))))
            # ⓪bis КАРТИНКА — «отличается ли», а не «зовётся ли»
            img1 = _small(world.frame_hi, (GH, GW))
            pic["d"].append(float(np.mean(np.abs(img1 - img0))))
            _sh, _, _ = best_fit(img1, img0, shift_x, range(-60, 61, 1), identity=0)
            pic["sh"].append(float(_sh or 0.0))
            # ② ЦЕНТР кадра: малые углы ⇒ сдвиг есть чистое `f·tan(dh)` без tan-растяжки краёв.
            # ⊗ Полоса вокруг горизонта пробована и снята: там НЕБО, опоры нет, и перебор уходил
            # в границу диапазона (ровно +60.0 px при пределе 60) — прибор печатал свой упор.
            _y = int(round(float(law0.get("horizon_frac", 0.5)) * GH))
            _ctr = (slice(_y + 4, GH), slice(GW // 2 - GW // 5, GW // 2 + GW // 5))
            _shb, _, _ = best_fit(img1[_ctr], img0[_ctr], shift_x, range(-40, 41, 1), identity=0)
            pic["shb"].append(float(_shb or 0.0))
            pic["law_px"].append((float(law1.get("heading_frac", 0.5)) - 0.5) * GW)
            B, C = _read(world, law1), _read(world, law0)
            world.look(0.0, 0.0)           # глаз возвращается — езда идёт в посадочной позе
            _settle(world)

            pairs += 1
            for k, r in (("A", A), ("B", B), ("C", C)):
                e, n = _err_floor(r)
                acc[k]["err"].append(e)
                acc[k]["n"].append(n)
                _xl, _xr = _lane_under(r)
                acc[k]["xl"].append(_xl)
                acc[k]["xr"].append(_xr)
    finally:
        world.close()

    mn = lambda v: float(np.nanmean(v)) if len(v) else float("nan")   # noqa: E731
    print("=" * 92)
    print("ГЛАЗ ПОВЕРНУЛСЯ — ПОЕХАЛИ ЛИ ДАЛЬНОСТИ. Гейт провода `look → eye_pose → law → поле`")
    print(f"    сид {SEED} · пар {pairs} · поворот: курс {YAW:+.1f}° · тангаж {PITCH:+.1f}°")
    print("=" * 92)

    ok0 = bool(zero_ok) and all(zero_ok)
    dhf = mn([a for a, _ in law_seen]) if law_seen else float("nan")
    dxf = mn([b for _, b in law_seen]) if law_seen else float("nan")
    print(f"⓪ САМОПРОВЕРКА · нулевой поворот тождествен: "
          f"{'ДА' if ok0 else '⚠⚠ НЕТ — ЧИТАТЬ НИЖЕ НЕЛЬЗЯ'} ({sum(zero_ok)}/{len(zero_ok)})")
    print(f"   сдвиг закона от поворота: горизонт {dhf:+.4f} доли · курс {dxf:+.4f} доли"
          f"{'   ⚠⚠ ПОДСУДИМОГО НЕТ' if abs(dhf) < 1e-9 and abs(dxf) < 1e-9 else ''}")

    f_px = 0.5 * GW / max(math.tan(math.radians(90.0) * 0.5), 1e-9)   # 90° — fov песочницы
    sh_pred = f_px * math.tan(math.radians(YAW))
    print(f"⓪bis КАРТИНКА · |Δ| яркости от поворота {mn(pic['d']):.4f} "
          f"(при НУЛЕВОМ повороте {mn(pic['d0']):.4f})")
    print(f"   сдвиг кадра: измерен {mn(pic['sh']):+.1f} px против предсказанного ±{sh_pred:.1f} px"
          f"{'   ⚠⚠ КАДР НЕ ПОВЕРНУЛСЯ — ВЕТВИ B/C СУДЯТ ОДНУ КАРТИНКУ' if abs(mn(pic['sh'])) < 0.25 * sh_pred else ''}")
    print(f"   путь тела между ветвями {mn(pic['ds']):.4f} м — цена перерисовки, не поворот")

    a_e, b_e, c_e = (np.array(acc[k]["err"], dtype=float) for k in "ABC")
    jitter = float(np.nanstd(a_e))
    print()
    print("① ДАЛЬНОСТЬ ПОЛА ПРОТИВ ИСТИНЫ (медиана относительной ошибки на ДОРОГЕ)")
    print(f"   A посадка              {mn(a_e):.4f}   клеток {mn(acc['A']['n']):.0f}")
    print(f"   B поворот ⊕ закон      {mn(b_e):.4f}   клеток {mn(acc['B']['n']):.0f}"
          f"   Δ к A {mn(b_e) - mn(a_e):+.4f}")
    print(f"   C поворот БЕЗ закона   {mn(c_e):.4f}   клеток {mn(acc['C']['n']):.0f}"
          f"   Δ к A {mn(c_e) - mn(a_e):+.4f}   ← канарейка")
    print(f"   собственная шкала (разброс A по кадрам) ±{jitter:.4f}")
    _held = abs(mn(b_e) - mn(a_e)) <= 2.0 * jitter
    _fell = (mn(c_e) - mn(a_e)) > 2.0 * jitter
    # ⊙ ① судит ТАНГАЖ: дальность строки от курса не зависит вовсе. При нулевом тангаже у неё нет
    # подсудимого, и «инертен» означало бы поклёп на исправный провод.
    print("   ⇒ " + ("⊘ тангаж не задан — ① без подсудимого, судить курс по ②③" if abs(PITCH) < 1e-9
                     else ("ГОРИЗОНТ ДОЕЗЖАЕТ" if _held and _fell else
                           ("ПРОВОД ИНЕРТЕН" if _held else
                            "⚠ B УЕХАЛ ОТ A — формула eye_pose под вопросом"))))

    print()
    print("② КУРС — КАРТИНКА ПРОТИВ ЗАКОНА (пиксели сетки, полоса вокруг горизонта)")
    _pic_px, _law_px = mn(pic["shb"]), mn(pic["law_px"])
    print(f"   точка схода по КАРТИНКЕ {_pic_px:+.1f} px   (предсказание геометрии {sh_pred:+.1f})")
    print(f"   её же объявил ЗАКОН     {_law_px:+.1f} px   (`heading_frac` − 0.5)")
    _same = (_pic_px * _law_px) > 0
    _pin = abs(_pic_px) >= 39.5      # упор в границу перебора — читать величину нельзя
    print(f"   ⇒ {'ЗНАК СОВПАЛ' if _same else '⚠⚠ ЗНАКИ ПРОТИВОПОЛОЖНЫ — У КУРСА ПЕРЕВЁРНУТ ЗНАК'}"
          f"   отношение {abs(_law_px) / max(abs(_pic_px), 1e-6):.2f}"
          f"{'   ⚠⚠ КАРТИНКА НА УПОРЕ ПЕРЕБОРА — ВЕЛИЧИНУ НЕ ЧИТАТЬ' if _pin else ''}")

    print()
    print("③ КРАЯ ПОЛОТНА В МИРЕ, Z ∈ [8, 15] (высоты глаза; тело между ветвями НЕ двигалось)")
    _ja = float(np.nanstd(np.array(acc["A"]["xl"], dtype=float)))
    for k, nm in (("A", "посадка           "), ("B", "поворот ⊕ закон   "), ("C", "поворот БЕЗ закона")):
        _d = mn(acc[k]["xl"]) - mn(acc["A"]["xl"])
        print(f"   {k} {nm}  левый {mn(acc[k]['xl']):+.3f}   правый {mn(acc[k]['xr']):+.3f}"
              f"   ширина {mn(acc[k]['xr']) - mn(acc[k]['xl']):.3f}"
              + ("" if k == "A" else f"   Δ левого {_d:+.3f}"))
    print(f"   собственная шкала (разброс A по кадрам) ±{_ja:.3f}")
    _bd_ok = abs(mn(acc["B"]["xl"]) - mn(acc["A"]["xl"])) <= 2.0 * _ja
    _cd_bad = abs(mn(acc["C"]["xl"]) - mn(acc["A"]["xl"])) > 2.0 * _ja
    print(f"   ⇒ {'КУРС ДОЕЗЖАЕТ' if _bd_ok and _cd_bad else ('ПРОВОД КУРСА ИНЕРТЕН' if _bd_ok else '⚠⚠ B УЕХАЛ ОТ A — курс уводит руль, а не держит его')}")

    # ⊙ ПРОГЛОЧЕННОЕ ЗА ПРОГОН — `look` садит камеры под `except: swallowed()`, и молчаливый
    # отказ посадки выглядел бы отсюда точно так же, как исправная работа.
    from utils.swallow import _SEEN
    print()
    if _SEEN:
        print("⚠ ПРОГЛОЧЕНО ЗА ПРОГОН:")
        for (fn, ln, tp), k in sorted(_SEEN.items(), key=lambda kv: -kv[1]):
            print(f"   {k:5d} × {tp} — {os.path.basename(fn)}:{ln}")
    else:
        print("⊙ проглоченного за прогон нет")
    print("=" * 92)


if __name__ == "__main__":
    main()
