"""vision_scaling — ПОЧЕМУ вчетверо больше пикселей стоит вчетверо дороже, когда не должно ВОВСЕ.

⊙⊙⊙⊙ РАМКА (Игорь 08-01). Не искать выигрыш в 50 мс. Спросить, почему при росте стороны вчетверо
(пикселей в 16 раз) время растёт всюду — и в тонком тике, и в ТОЛСТОМ, который про узнавание и
который вообще не должен был заметить смены источника.

**По объявленному устройству глаза стоимость субстрата обязана быть ПОЧТИ ИНВАРИАНТНОЙ.** Это не
пожелание, это то, что уже записано в коде и в `docs/vision-channel.md`:
  · фовея объявлена в ПИКСЕЛЯХ (`saccade.FOVEA_PX`) — через банк всегда идут одни и те же ~8 тыс.
    отсчётов, поэтому цена УЗНАВАНИЯ постоянна по построению;
  · банк Gabor считается на ОПОРНОМ шаге (`RETINA_REF_W = 256`), а не на плотности источника;
  · карта внимания получила тот же закон 07-31 (57.5 → 2.5 мс).
⇒ Расти обязана РОВНО одна вещь: сама выборка кадра в опорную сетку — один дешёвый проход.
Всё остальное, что растёт, растёт ПОТОМУ ЧТО ЧИТАЕТ ПЛОТНОСТЬ ИСТОЧНИКА ВМЕСТО СВОЕЙ. Показатель
степени и есть диагноз: место с ×16 читает пиксели, место с ×1 живёт в своей величине.

## ПРЕ-РЕГИСТРАЦИЯ (до чисел)

Гоняются ДВА мира — 256×144 и 1024×576 — одним кодом, одним сидом, порознь тонкий и толстый тик.
Время относится ВВЕРХ до субстратного места (профиль называет функцию, и за день это соврало
трижды). Печатается пара «256 · 1024» и отношение.

  · **Место здорово**, если отношение ≤ ~2 при 16-кратном росте пикселей: оно живёт в своей
    величине (угол, фовея, число объектов), и плотность источника до него не доходит.
  · **Место больно**, если отношение ≥ ~8: оно считает НА ИСТОЧНИКЕ. Диагноз именной, а не общий —
    у каждого такого места надо назвать величину, которой живёт его потребитель.
  · **Ожидание для ТОЛСТОГО тика — отношение ~1.** Он делает узнавание на фовеальном кропе
    постоянного размера. Если он растёт — значит на пути к фовее стоит полнокадровая работа,
    и это ошибка ТОГО ЖЕ рода, но дороже: 160 → 753 мс против 6 → 79.

⚠ Тик шумит ~3%, поэтому судится не он, а ОТНОШЕНИЕ, где сигнал в разы.
⚠ Профиль искажает Python-кадры сильнее C-кадров; отношение от этого страдает мало (искажение
одинаково в обоих прогонах), но абсолютные мс тут читать не надо — для них есть чистый замер выше.

## ⊙⊙⊙⊙ И ЭТО НЕ ОТЧЁТ, А ГЕЙТ — потому что иначе оптимизация идёт ПО КУСОЧКАМ (Игорь 08-01:
## «как бы сделать так, чтобы из одного места поднималось разрешение»). Причина кусочков одна:
## каждый орган сам ходит за сырым кадром, и потому каждый приходится переводить руками, сессия
## за сессией. Дисциплиной это не лечится — лечится тем, что нарушение ПАДАЕТ.
## Здесь объявлен короткий список тех, кто имеет право читать плотность источника
## (`FULL_DENSITY_BY_DESIGN`), и всё, что выросло вне его, — ошибка, а не «пока не дошли руки».
## ⇒ После зелёного гейта поднять разрешение можно ОДНИМ объявлением: читать источник больше некому.
## ⚠ Гейт не заменяет второго слоя — чтобы орган ФИЗИЧЕСКИ не мог дотянуться до сырого кадра
## (держатель вместо массива). Гейт ловит нарушение; держатель делает его невозможным.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vision_scaling_probe.py
     VS_TICKS — тиков в замере (умолчание 6) · VS_WARM — прогрев (умолчание 8)
     Код возврата 1, если кто-то вне списка вырос ≥8× — гейтить перед пушем.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cProfile  # noqa: E402
import pstats  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

TICKS = int(os.environ.get("VS_TICKS", 6))
WARM = int(os.environ.get("VS_WARM", 8))
#: ПАРА, которую сравниваем. ⊙ Задаётся средой, потому что стресс — это та же проверка на ДРУГОЙ
#: паре: `VS_LO=1024x576 VS_HI=2048x1152` спрашивает, не вылезает ли нарушитель, которого при
#: 256→1024 не было видно. Инвариант не про конкретные числа, а про то, что отношение не растёт.
def _wh(env: str, dflt: str) -> tuple:
    a, b = os.environ.get(env, dflt).lower().split("x")
    return int(a), int(b)


SIZES = [_wh("VS_LO", "256x144"), _wh("VS_HI", "1024x576")]

#: ⊙⊙⊙⊙ КТО ИМЕЕТ ПРАВО ЧИТАТЬ ПЛОТНОСТЬ ИСТОЧНИКА — ЯВНЫЙ И КОРОТКИЙ СПИСОК.
#: Всё остальное, что растёт с пикселями, есть ОШИБКА, а не «пока не оптимизировано». Список не
#: сочинён здесь: он и есть каскад, объявленный в шапке `adapters/phase_visual.py` и в
#: `carla_host._to_retina` — глубина и её сегментация полные (разрешение покупает границы и
#: ДИАПАЗОН стерео), грани предмета полные (больше отсчётов на предмет = ортогональность чужого),
#: фовея полная по определению. Поле, статистики глубины, внимание, взгляд — нет.
#: ⚠ Добавление строки сюда — это ОБЪЯВЛЕНИЕ, что орган живёт в пикселях источника, и оно требует
#: причины в том же каскаде. Молча дописать сюда имя = отменить инвариант, ради которого гейт есть.
FULL_DENSITY_BY_DESIGN = {
    "adapters/phase_visual.py:_sample_field",  # САМА ВЫБОРКА — то единственное, чему пре-регистрация
    "adapters/phase_visual.py:field",        # (прежнее имя того же; `field` теперь обёртка над `look`)
    #                                          расти РАЗРЕШАЕТ: один проход по всем пикселям
    #                                          источника, чтобы больше никому туда не ходить
    "process/video.py:_depth_segments",      # границы глубины + диапазон стерео
    # ГРАНИ ПРЕДМЕТА — каскад называет их поимённо: «ГРАНИ предмета (силуэт·цвет·структура·фактура)
    # — ПОЛНОЕ (больше отсчётов на предмет = ортогональность чужого)». Это цитата, а не удобство:
    # каждая строка ниже соответствует слову из неё, и добавить сюда что-то ещё можно, только
    # предъявив такую же.
    "process/video.py:_mask_components",     # маски предметов
    "process/video.py:_shape_signature",     # СИЛУЭТ
    "process/video.py:_mask_chroma",         # ЦВЕТ (с его собственных пикселей)
    "process/video.py:_object_parts",        # части — и он уже ×1.5, то есть контроль, не нарушитель
    "process/video.py:_part_roles",          # роли тех же частей
    # ВХОД этого пути. Своё время здесь — ровно две вещи, и обе служат объявленно-полным:
    # подготовка кадра, который грани потребляют, и пересечение маска∩фовея на ПОЛНОРАЗМЕРНЫХ
    # масках. ⊘ УСЛОВИЕ ВЫХОДА ОТСЮДА названо, чтобы строка не стала индульгенцией: снимется,
    # когда грани начнут брать свой кроп сами (как уже делает `_mask_chroma`) и держимый кадр
    # перестанет быть отдельной копией. Тогда эту строку надо УДАЛИТЬ, а не оставить «на всякий».
    "process/video.py:_track_object",
}
#: ⊙⊙ БАР ВЫВОДИТСЯ ИЗ ПАРЫ, А НЕ СТОИТ ЧИСЛОМ. Место, читающее источник, растёт КАК ПИКСЕЛИ,
#: поэтому «половина пиксельного роста» и есть честная граница — при 16× это 8, при 4× это 2.
#: ⚠ Фиксированные 8 на паре 1024→2048 означали бы «расти вдвое быстрее пикселей», то есть гейт
#: молчал бы про сверхлинейное. Ровно та ошибка, от которой лечит «назови величину»: бар — не
#: константа, а доля роста ВХОДА.
_PX_RATIO = (SIZES[1][0] * SIZES[1][1]) / max(1, SIZES[0][0] * SIZES[0][1])
BAR = max(2.0, 0.5 * _PX_RATIO)

from utils.determinism import pin  # noqa: E402

pin()


def _is_ours(fn) -> bool:
    return (isinstance(fn[0], str) and fn[0].startswith(_ROOT)
            and ".venv" not in fn[0] and "scripts" not in fn[0])


def _place(fn) -> str:
    if not isinstance(fn[0], str):
        return str(fn)
    if _is_ours(fn):
        return f"{os.path.relpath(fn[0], _ROOT).replace(chr(92), '/')}:{fn[2]}"
    return f"«{os.path.basename(fn[0])}:{fn[2]}»"


def blame(st, fn, amount: float, seen=()) -> dict:
    """Своё время библиотечной строки — вверх по вызывающим до СУБСТРАТНОГО места."""
    if _is_ours(fn) or fn in seen:
        return {fn: amount}
    callers = st.stats.get(fn, (0, 0, 0, 0, {}))[4]
    tot = sum(r[3] for r in callers.values())
    if not callers or tot <= 0 or len(seen) > 16:
        return {fn: amount}
    out: dict = defaultdict(float)
    for cfn, rec in callers.items():
        for k, v in blame(st, cfn, amount * rec[3] / tot, seen + (fn,)).items():
            out[k] += v
    return out


def charge(prof, n: int) -> dict:
    st = pstats.Stats(prof)
    out: dict = defaultdict(float)
    for fn, rec in st.stats.items():
        tt = rec[2] / n
        if _is_ours(fn):
            out[fn] += tt
        else:
            for k, v in blame(st, fn, tt).items():
                out[k] += v
    return out


def run_size(W: int, H: int) -> dict:
    """Один мир, один Runtime, порознь тонкий и толстый тик. Возвращает {'thin':…, 'thick':…}."""
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(w=W, h=H, lights=[], city=True, seed=2)   # ⚠ ЭТА проба сравнивает
    #   ДВЕ плотности, поэтому называет их сама — общее объявление отняло бы у неё предмет
    steer = throttle = 0.0
    prof = {"thin": cProfile.Profile(), "thick": cProfile.Profile()}
    wall = {"thin": [], "thick": []}

    def one(thin: bool, profiled: bool) -> None:
        nonlocal steer, throttle
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        key = "thin" if thin else "thick"
        t0 = time.perf_counter()
        if profiled:
            prof[key].enable()
        tr = rt.feed_video_frame(
            frame, depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
            depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed, crash_kinds=kinds,
            skip_recall=True, dt=0.06, thin=thin,
            frame_right=(None if thin else world.render_right()))
        if profiled:
            prof[key].disable()
        else:
            wall[key].append(time.perf_counter() - t0)
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    for i in range(WARM):
        one(i % 3 != 0, False)
    for _ in range(TICKS):                       # чистое время — БЕЗ профилировщика
        one(True, False); one(False, False)
    for _ in range(TICKS):                       # атрибуция — отдельным прогоном
        one(True, True); one(False, True)

    return {"thin": charge(prof["thin"], TICKS), "thick": charge(prof["thick"], TICKS),
            "wall_thin": float(np.median(wall["thin"])), "wall_thick": float(np.median(wall["thick"]))}


def report(kind: str, a: dict, b: dict, wa: float, wb: float) -> list:
    px = (SIZES[1][0] * SIZES[1][1]) / (SIZES[0][0] * SIZES[0][1])
    print(f"\n{'=' * 92}\n{kind.upper()} ТИК — тик целиком {wa * 1e3:.0f} → {wb * 1e3:.0f} мс "
          f"(×{wb / max(wa, 1e-9):.1f}) при росте пикселей ×{px:.0f}\n")
    keys = set(a) | set(b)
    rows = sorted(((b.get(k, 0.0) - a.get(k, 0.0), k) for k in keys), reverse=True)
    print(f"   {'256×144':>9}{'1024×576':>11}{'×':>7}{'  Δмс':>8}   место")
    for d, k in rows[:14]:
        va, vb = a.get(k, 0.0), b.get(k, 0.0)
        if vb * 1e3 < 0.8 and va * 1e3 < 0.8:
            continue
        r = vb / va if va > 1e-9 else float("inf")
        flag = "  ⚠ ЧИТАЕТ ИСТОЧНИК" if r >= 8 else ("" if r <= 2.5 else "  ·")
        print(f"   {va * 1e3:>8.1f}{vb * 1e3:>10.1f}{r:>7.1f}{d * 1e3:>8.1f}   {_place(k)}{flag}")
    hurt = sum(max(0.0, b.get(k, 0.0) - a.get(k, 0.0)) for k in keys
               if a.get(k, 0.0) > 1e-9 and b.get(k, 0.0) / a[k] >= BAR)
    tot_d = sum(b.values()) - sum(a.values())
    print(f"\n   из прироста {tot_d * 1e3:.0f} мс на местах с отношением ≥{BAR:.0f} стоит "
          f"{hurt * 1e3:.0f} мс ({hurt / max(tot_d, 1e-9):.0%})")
    # НАРУШИТЕЛИ — те, кто вырос, не имея на то объявленного права. Только заметные (≥3 мс):
    # ниже этого отношение шумит, и гейт стал бы капризным вместо строгого.
    out = []
    for k in keys:
        va, vb = a.get(k, 0.0), b.get(k, 0.0)
        if va > 1e-9 and vb / va >= BAR and vb * 1e3 >= 3.0 and _place(k) not in FULL_DENSITY_BY_DESIGN:
            out.append((vb - va, vb / va, _place(k), kind))
    return sorted(out, reverse=True)


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    res = {}
    for W, H in SIZES:
        print(f"\n… гоню {W}×{H}", flush=True)
        res[(W, H)] = run_size(W, H)
    a, b = res[SIZES[0]], res[SIZES[1]]
    bad = report("тонкий", a["thin"], b["thin"], a["wall_thin"], b["wall_thin"])
    bad += report("толстый", a["thick"], b["thick"], a["wall_thick"], b["wall_thick"])

    print(f"\n{'=' * 92}\nИНВАРИАНТ: цена субстрата не растёт с плотностью источника — "
          f"кроме объявленных {len(FULL_DENSITY_BY_DESIGN)} мест\n")
    if not bad:
        print("  [PASS] ни одно место вне списка не выросло ≥"
              f"{BAR:.0f}× при 16× пикселей.")
        print("  ⇒ разрешение можно поднимать ОДНИМ объявлением: некому больше читать источник.")
        return 0
    print(f"  [**FAIL**] мест вне списка, выросших ≥{BAR:.0f}×: {len(bad)}\n")
    for d, r, place, kind in bad:
        print(f"      ×{r:5.1f}  +{d * 1e3:6.1f} мс  {kind:>7}  {place}")
    print("\n  ⇒ У каждого назвать ВЕЛИЧИНУ ЕГО ПОТРЕБИТЕЛЯ. Угловая, счётная, сеточная — читает")
    print("    ПОЛЕ (`phase_visual.field`). Живёт в пикселях источника — строка в")
    print("    FULL_DENSITY_BY_DESIGN и причина в каскаде, а не молча.")
    return 1


if __name__ == "__main__":
    _code = main()
    # ⚠ Разборка MetaDrive/panda3d роняет процесс сегфолтом ПОСЛЕ печати приговора, и код возврата
    # становится 139 — непригоден как сигнал гейта. Выходим мимо неё: считать больше нечего.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_code)
