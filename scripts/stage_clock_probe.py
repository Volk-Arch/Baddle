"""stage_clock — ЦЕНА ПО СТУПЕНЯМ ТОЛСТОГО ТИКА И МЕСТО, ГДЕ ОБСЛУЖИВАЕТСЯ РУЛЬ.

⊘ ПОВОД. Конвейер («когда 1 посчиталось и передалось 2, то 1 начинает считать новый кадр» — Игорь)
заработан замером: 08-26 расписание `thin = (i % 3 != 0)` снято, и тик, спрошенный о достаточности
честно, выбрал 86 толстых из 90. Тонкий тик был не ритмом организма, а БЮДЖЕТОМ. Заплатить за
честность может только конвейер — ступень, которая ОТСТАЁТ, не есть ступень, которую пропустили.
⊗ Но у пункта не было прибора. `object_vitals` · `object_truth` · `field_truth` отвечают «стало ли
лучше»; ни один не отвечает «ЕСТЬ ЛИ ЧЕМУ ОБГОНЯТЬ». Строить конвейер, не спросив этого, значит
строить по вкусу.

⭐ ПРЕ-РЕГИСТРАЦИЯ, БАРОМ ЗАДОМ НАПЕРЁД. Конвейер сто́ит строить, если верны ОБА:
  ① ЦЕНА ПЕРЕКОШЕНА — одна ступень держит ≥ 35% толстого тика (ровную цену нечем обгонять);
  ② РУЛЬ ОБСЛУЖИВАЕТСЯ ПОЗДНО — до `_select_gaze` проходит ≥ 50% тика.
Если цена ровная либо взгляд выбирается рано — обгонять нечего, и это надо сказать вслух.
⊙ Второе не гадание: на ТОНКОМ ходу взгляд выбирается сразу после надвигания, а на ТОЛСТОМ он
живёт внутри `_track_object`, то есть после канала, своего движения и всего поля.

⚠ САМОПРОВЕРКА ВСТРОЕНА. Печатается доля тика, НЕ ПОКРЫТАЯ ступенями. Прибор, видящий половину
тика, не имеет права называть перекос — тот может лежать ровно в невидимой половине.
⚠ CUDA АСИНХРОННА. Без синхронизации на границе ступени её время уезжает к следующей, и лестница
врёт молча. Синхронизация включена — и она же удлиняет тик, поэтому числа читаются ДОЛЯМИ, а
абсолютные мс — только между собой и на одном железе.
⚠ ВРЕМЯ НЕ ВОСПРОИЗВОДИМО БИТ В БИТ. Разброс мерится: гонять дважды, читать доли, а не третий знак.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/stage_clock_probe.py
     SC_N=… кадров (умолчание 60) · RT_SET=… запись
"""
import inspect
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402
from utils.recording import open_set  # noqa: E402

pin()

try:
    import torch
    _CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch, _CUDA = None, False

N = int(os.environ.get("SC_N", 60))

#: ЛЕСТНИЦА ТРАКТА — в порядке исполнения. Имя ⊕ чем ступень занята.
#: ⚠ ИМЕНА СПРАШИВАЮТСЯ У ТИКА, А НЕ ПОМНЯТСЯ. Тик собран в один файл (`process/stream`), и прежний
#: список звал семь ступеней прошлой редакции — `_intake_frame_step` · `_motion_field_step` ·
#: `_perceive_step` (Ψ) · `_own_motion_step` · `_push_frame` · `_track_object` · `_recognise_step`, —
#: которых в дереве нет НИ ОДНОЙ. Прибор оборачивал их и падал на первой. Отсюда правило: ступень,
#: названная по памяти, устаревает молча, поэтому список ниже сверяется с `Stream` при запуске.
STAGES = [
    ("_intake",             "① вход: кадр ⊕ закон источника ⊕ тело"),
    ("_select_gaze",        "② ВЗГЛЯД ← ЭТО ЧИТАЕТ РУЛЬ"),
    ("_gaze_frac",          "③ доля кадра под взглядом"),
    ("feed_frame",          "весь толстый тик целиком"),
]
#: ⊙ ПЕРЕКОС СЧИТАЕТСЯ ПО СВОЕМУ ВРЕМЕНИ ВСЕХ СТУПЕНЕЙ, а не среди «верхних». Ступень, у которой
#: время уже вычтено от детей, ЕСТЬ лист; делить их на два сорта незачем.



_stack: list = []
_cur: dict = {}
_thick: dict = {}
_thin: dict = {}
_tick_thick: list = []
_tick_thin: list = []
_t0 = [0.0]
_gaze_at: list = [None]
_to_gaze: list = []


def _sync():
    if _CUDA:
        torch.cuda.synchronize()


def _wrap(cls, name):
    """Ступень мерит СВОЁ время: из своего интервала вычитается время вложенных."""
    fn = getattr(cls, name)

    def inner(self, *a, **k):
        if name == "_select_gaze" and _gaze_at[0] is None:
            _gaze_at[0] = (time.perf_counter() - _t0[0]) * 1e3
        _sync()
        t = time.perf_counter()
        _stack.append(0.0)
        try:
            return fn(self, *a, **k)
        finally:
            _sync()
            el = time.perf_counter() - t
            kids = _stack.pop()
            if _stack:
                _stack[-1] += el
            _cur[name] = _cur.get(name, 0.0) + (el - kids) * 1e3
    inner.__name__ = name
    setattr(cls, name, inner)


def _wrap_root(cls):
    """Корень — сам тик. ТОЛЩИНУ ГОВОРИТ СЛЕД, а не вызывающий: с 08-26 её решает орган."""
    fn = cls.feed_frame

    def inner(self, *a, **k):
        _cur.clear()
        _stack.clear()
        _gaze_at[0] = None
        _sync()
        _t0[0] = time.perf_counter()
        tr = fn(self, *a, **k)
        _sync()
        el = (time.perf_counter() - _t0[0]) * 1e3
        thin = bool(isinstance(tr, dict) and tr.get("thin"))
        (_tick_thin if thin else _tick_thick).append(el)
        bucket = _thin if thin else _thick
        for nm, ms in _cur.items():
            bucket.setdefault(nm, []).append(ms)
        if not thin and _gaze_at[0] is not None:
            _to_gaze.append(_gaze_at[0] / max(el, 1e-9))
        return tr
    inner.__name__ = "feed_frame"
    cls.feed_frame = inner


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    rec = open_set(n=N)
    if rec is None:
        print(f"  [SKIP] нет записи RT_SET={os.environ.get('RT_SET', 'carla_full')}")
        return 1

    from api.runtime import Runtime
    from process.stream import Stream as VideoStream   # ⊙ тик собран в один файл

    # ⊗⊗ СВЕРКА ЛЕСТНИЦЫ С ТИКОМ — БЕЗ НЕЁ ПРИБОР УСТАРЕВАЕТ МОЛЧА. Имя ступени, пережившее свой
    #    метод, оборачивало пустоту и роняло прогон на первой строке; названное, но отсутствующее
    #    имя обязано быть сказано ВСЛУХ, а не поймано исключением.
    #: ⊙ Статический метод оборачивать НЕЛЬЗЯ: обёртка подставит `self` первым доводом и сломает
    #:   вызов — поймано на `_focus`. Ступень есть то, что зовётся ОТ ЭКЗЕМПЛЯРА.
    _gone = [nm for nm, _ in STAGES
             if not callable(getattr(VideoStream, nm, None))
             or isinstance(inspect.getattr_static(VideoStream, nm, None), staticmethod)]
    if _gone:
        print("  ⊗ ЛЕСТНИЦА РАЗОШЛАСЬ С ТИКОМ — этих ступеней в `Stream` нет: " + " · ".join(_gone))
        print("    Прибор мерит НЕ ТО. Сверить список с `process/stream.feed_frame` и переписать.")
        return 1

    for nm, _ in STAGES:
        _wrap(VideoStream, nm)
    _wrap_root(VideoStream)

    rt = Runtime(auto_load=False)
    n = min(N, rec.n)
    for i in range(n):
        fk = {k: v for k, v in rec.feed_kwargs(i).items() if k != "gift_depth"}
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"),
                            depth_law=fk.get("law"), dt=0.06)

    if not _tick_thick:
        print("  [SKIP] ни одного толстого тика — судить нечего")
        return 1
    tick = float(np.median(_tick_thick))
    print(f"\nзапись {rec.name} · кадров {n} · толстых {len(_tick_thick)} · "
          f"тонких {len(_tick_thin)} ({len(_tick_thin) / max(n, 1):.0%})")
    print(f"толстый тик {tick:.1f} мс"
          + (f" · тонкий {float(np.median(_tick_thin)):.1f} мс" if _tick_thin
             else " · тонких не было"))
    print("\nСТУПЕНИ ТОЛСТОГО ТИКА — СВОЁ время, без вложенных")
    print(f"   {'мс':>7}{'доля':>7}{'зов/тик':>9}   ступень")
    covered = 0.0
    top = (0.0, "")
    for nm, label in STAGES:
        got = _thick.get(nm)
        if not got:
            print(f"   {'—':>7}{'—':>7}{0:>9}   {label}")
            continue
        ms = float(np.median(got))
        share = ms / max(tick, 1e-9)
        covered += ms
        if share > top[0]:
            top = (share, label.strip())
        print(f"   {ms:>7.1f}{share:>6.0%}{len(got) / max(len(_tick_thick), 1):>9.1f}   {label}")

    cov = covered / max(tick, 1e-9)
    print(f"\n⊙ САМОПРОВЕРКА: ступени покрывают {cov:.0%} толстого тика "
          f"({covered:.1f} из {tick:.1f} мс)")
    if cov < 0.85:
        print("  ⚠⚠ ПРИБОР ВИДИТ НЕ ВЕСЬ ТИК — перекос называть нельзя, он может лежать в "
              "невидимой части. Сперва довести покрытие.")
        return 1

    gaze = float(np.median(_to_gaze)) if _to_gaze else float("nan")
    print(f"\n① ПЕРЕКОС: крупнейшая ступень {top[0]:.0%} — {top[1]}")
    print(f"② РУЛЬ: до выбора взгляда проходит {gaze:.0%} толстого тика")
    ok1, ok2 = top[0] >= 0.35, (gaze == gaze and gaze >= 0.50)
    print()
    if ok1 and ok2:
        print("  [PASS] обе половины пре-регистрации сошлись: цена перекошена И руль ждёт всю "
              "дорогу ⇒ конвейеру ЕСТЬ ЧТО ОБГОНЯТЬ.")
        return 0
    print(f"  [**FAIL**] ① перекос ≥35%: {'да' if ok1 else 'НЕТ'} · "
          f"② руль ждёт ≥50%: {'да' if ok2 else 'НЕТ'}")
    print("  ⇒ Сказать вслух: рамка конвейера в этой части замером не подтверждена.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
