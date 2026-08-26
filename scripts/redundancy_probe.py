"""redundancy — СКОЛЬКО РАЗ ЗА ТИК ОДИН И ТОТ ЖЕ ВЫВОД СЧИТАЕТСЯ ЗАНОВО.

⚠⚠⚠⚠ ПОВОД (рамка Игоря 08-26): «у человека всё в одной последовательности считается, значит
сделали 11 лишних органов». Замер, из которого это выросло: вывод фокуса из закона камеры стоял в
ДВЕНАДЦАТИ местах пяти файлов. Свести их в один дом — вылечить симптом; вопрос под симптомом другой:
**почему орган ВЫВОДИТ свой вход вместо того, чтобы ПОЛУЧИТЬ его.**

## ЧТО СЧИТАЕТСЯ ИЗБЫТОЧНОСТЬЮ, А ЧТО НЕТ

Не всякий повторный вызов лишний: тот же орган на ДРУГИХ данных делает другую работу. Лишний —
вызов **той же функции с ТЕМИ ЖЕ аргументами внутри ОДНОГО тика**: ответ уже был получен, и второй
раз он не может отличаться. Поэтому мера:

    вызовов за тик   ·   РАЗНЫХ входов за тик   ·   ИЗБЫТОК = вызовов − разных

⊙ Избыток 0 при десяти вызовах значит десять РАЗНЫХ вопросов — орган работает, а не дублируется.
⊙ Избыток 11 при двенадцати вызовах значит один вопрос, заданный двенадцать раз.

⚠ ПРИБОР ВИДИТ ТОЛЬКО НАЗВАННЫЕ ФУНКЦИИ. Вывод, написанный ВЫРАЖЕНИЕМ (а не вызовом), ему невидим —
такие ищет `twice_probe` по форме. Два прибора, два класса: этот про ПОВТОР, тот про КОПИЮ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/redundancy_probe.py
     RD_N=… кадров (умолчание 30) · RT_SET=… запись
"""
import collections
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

N = int(os.environ.get("RD_N", 30))

#: ⚠ ЧТЕНИЕ ХРАНИМОГО — НЕ ВЫВОД, И СМЕШИВАТЬ ИХ НЕЧЕСТНО (правлено 08-26 в тот же час, когда
#: прибор дал первое число): `baseline`/`eye_h`/`horizon_frac`/`fov_deg` суть одно обращение к
#: словарю состояния — повтор у них даром и разойтись не может. Настоящий класс — ВЫВОДЫ:
#: у них есть арифметика, а значит и место, где она разойдётся.
LOOKUPS = {"phase_visual.baseline", "phase_visual.eye_h", "phase_visual.horizon_frac",
           "phase_visual.scale", "adapters.phase_visual.fov_deg",
           "retina_ops.fovea_deg"}   # ⊙ с 08-26 фовея объявлена углом ⇒ это ЧТЕНИЕ

#: что ловим — ЧИСТЫЕ выводы: у них ответ определён входом, значит повтор бессмыслен по определению
# ⚠⚠⚠⚠ ИТОГОВЫЙ ПРОЦЕНТ ЕСТЬ СВОЙСТВО ЭТОГО СПИСКА, А НЕ ТРАКТА. Мерено 08-30: добавление ОДНОГО
# честного органа (`_one_octave`, 864 вызова и все РАЗНЫЕ) сдвинуло «избыточность» с **53% на 31%**,
# не тронув ни строки кода. ⇒ цитировать это число как свойство дома НЕЛЬЗЯ; читается только
# столбец ИЗБЫТОК по именам, и только вместе со списком, на котором он снят.
WATCH = [
    ("process.retina_ops", "focal_px"), ("process.retina_ops", "optic_frame"),
    ("process.retina_ops", "fovea_deg"), ("process.retina_ops", "q_per_px"),
    ("process.retina_ops", "_floor_q_rows"), ("process.retina_ops", "_floor_q_angles"),
    ("process.retina_ops", "own_error"), ("process.retina_ops", "mad_scale"),
    ("process.retina_ops", "resolvability"), ("process.retina_ops", "_grey"),
    ("adapters.phase_visual", "baseline"), ("adapters.phase_visual", "eye_h"),
    ("adapters.phase_visual", "horizon_frac"), ("adapters.phase_visual", "focal_px"),
    ("adapters.phase_visual", "scale"), ("adapters.phase_visual", "area_px"),
    ("process.video", "phase_noise_px"), ("process.video", "_gaze_pose"),
    ("process.video", "_sample_angles"), ("process.figure_ground", "figure"),
    ("process.figure_ground", "is_floor"),
    # ⊙ БАНК — общий орган ДВУХ этажей: зрение спрашивает у него энергию грани для паспорта Ψ,
    #   буквы — ту же энергию как «удержанную волну» для пера (`letters._held_ink_field`). Вопрос:
    #   считается ли она дважды за тик.
    ("adapters.phase_visual", "RetinalPhaseAdapter.edge_energy"),
    ("adapters.phase_visual", "RetinalPhaseAdapter.encode_cells"),
    ("adapters.phase_visual", "RetinalPhaseAdapter._one_octave"),
]

_TICK = [0]
_CALLS = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))


def _key(args, kwargs):
    """Отпечаток входа. Массивы — по форме и сумме: содержимое читать дорого, а разные карты
    расходятся уже на этом."""
    out = []
    for a in list(args) + [kwargs[k] for k in sorted(kwargs)]:
        if isinstance(a, np.ndarray):
            out.append(("arr", a.shape, round(float(np.nansum(a[::17, ::17])), 4)
                        if a.ndim >= 2 else round(float(np.nansum(a)), 4)))
        elif isinstance(a, dict):
            out.append(("law", tuple(sorted((k, round(float(v), 6))
                                            for k, v in a.items() if isinstance(v, (int, float))))))
        elif isinstance(a, (list, tuple)):
            out.append(("seq", len(a), repr(a)[:60]))
        else:
            out.append(repr(a)[:60])
    return tuple(out)


def _wrap(mod, name):
    """⊙ ИМЯ МОЖЕТ БЫТЬ `Класс.метод`. Первая редакция брала только модульные функции, и потому
    БАНК — самый дорогой орган дома и единственный, кого делят два этажа (зрение ⊕ буквы) — был ей
    невидим ЦЕЛИКОМ. Прибор молчал не потому, что избытка нет, а потому, что не смотрел."""
    import importlib
    m = importlib.import_module(mod)
    host, attr = m, name
    if "." in name:
        cls, attr = name.split(".", 1)
        host = getattr(m, cls, None)
        if host is None:
            return False
    fn = getattr(host, attr, None)
    if fn is None or not callable(fn):
        return False

    def spy(*args, __fn=fn, __nm=f"{mod.split('.')[-1]}.{name}", **kwargs):
        # ⚠ У МЕТОДА ПЕРВЫЙ ДОВОД ЕСТЬ `self`, и он в отпечаток не идёт: один и тот же банк на одном
        #   кадре есть ОДИН вопрос, а не два, сколько бы ссылок на него ни держали этажи.
        _CALLS[__nm][_TICK[0]][_key(args[1:] if "." in name else args, kwargs)] += 1
        return __fn(*args, **kwargs)

    setattr(host, attr, spy)
    return True


def main() -> int:
    from api.runtime import Runtime
    from utils.recording import open_set

    rec = open_set(n=N)
    if rec is None:
        print("  [SKIP] нет записи")
        return 1
    watched = [f"{m}.{n}" for m, n in WATCH if _wrap(m, n)]
    rt = Runtime(auto_load=False)
    for i in range(min(N, rec.n)):
        _TICK[0] = i
        fk = {k: v for k, v in rec.feed_kwargs(i).items() if k != "gift_depth"}
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"),
                            depth_law=fk.get("law"), skip_recall=True, dt=0.06)

    rows = []
    for nm, ticks in _CALLS.items():
        calls = sum(sum(c.values()) for c in ticks.values())
        uniq = sum(len(c) for c in ticks.values())
        n_ticks = len(ticks)
        rows.append((calls - uniq, calls, uniq, n_ticks, nm))
    rows.sort(reverse=True)
    print("=" * 92)
    print(f"ИЗБЫТОЧНОСТЬ ВЫВОДА — {len(watched)} наблюдаемых, {N} кадров")
    print("=" * 92)
    for title, want in (("ВЫВОДЫ — здесь и живёт класс", False), ("чтения хранимого — даром", True)):
        print()
        print(title)
        print(f"{'  имя':32s} {'вызовов':>8s} {'разных':>8s} {'ИЗБЫТОК':>9s}  на тик")
        tot_c = tot_u = 0
        for extra, calls, uniq, n_ticks, nm in rows:
            if (nm in LOOKUPS) != want or not calls:
                continue
            tot_c += calls
            tot_u += uniq
            print(f"  {nm:30s} {calls:8d} {uniq:8d} {extra:9d}   "
                  f"{calls / max(n_ticks, 1):5.1f} → {uniq / max(n_ticks, 1):.1f}")
        print("-" * 92)
        print(f"  {'ИТОГО':30s} {tot_c:8d} {tot_u:8d} {tot_c - tot_u:9d}   "
              f"⇒ {100.0 * (tot_c - tot_u) / max(tot_c, 1):.0f}% не могли отличаться")
    print()
    print("⊙ ИЗБЫТОК = один вопрос, заданный дважды в одном тике: ответ уже был.")
    print("⊙ Ноль избытка при многих вызовах = много РАЗНЫХ вопросов, орган работает.")
    print("⚠ Вывод, написанный ВЫРАЖЕНИЕМ, а не вызовом, этому прибору невидим — его ищет"
          " `twice_probe`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
