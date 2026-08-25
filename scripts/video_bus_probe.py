"""video_bus — ШИНА или ФУНКЦИЯ? Замер ДО правки, с правом убить гипотезу.

⊙ ПОВОД. Тик при 1024 — это видеотракт целиком (`belief_core` 4%), и тонкий тракт, который не
должен ждать, стоит 79 мс вместо 6. Рамка Игоря: тормозит НЕ функция, а ОБЩИЙ ход — `VideoStream`
держит между тиками десятки мегабайт полноразмерного состояния, почти всё во float64, включая RGB
кадр, у которого источник uint8 (`process/metadrive_world.py:281` отдаёт uint8,
`process/video.py:1672` промотирует его в float64 — восемь байт на отсчёт вместо одного).
Если это правда, каждый поэлементный проход тащит вдвое-вшестеро больше байт, чем нужно.

⚠⚠ ЭТУ ГИПОТЕЗУ УЖЕ ОДИН РАЗ ПРОВЕРЯЛИ — И ОНА НЕ ПОДТВЕРДИЛАСЬ. «float32 в органе ГЛУБИНЫ» дал
НОЛЬ, потому что там стена — запуски ядер, а не шина. Значит утверждение «здесь другая стена» надо
не объявить, а ИЗМЕРИТЬ, и измерить ТЕМ, ЧЕМ ЖИВЁТ ПОТРЕБИТЕЛЬ: поэлементный проход живёт в
БАЙТАХ В СЕКУНДУ, а не в вызовах и не в пикселях.

## ПРЕ-РЕГИСТРАЦИЯ (написано ДО прогона, читать до чисел)

Прибор ничего не правит. Он отвечает на два вопроса, и второй имеет право закрыть тему.

**① ПЕРЕПИСЬ РЕЗИДЕНТА.** Сколько байт `VideoStream` держит между тиками, какими dtype и в каких
местах. Перечисляются ВСЕ ndarray-атрибуты подряд (плюс один уровень в контейнеры), а не выбранные
руками, — иначе перепись подтвердит ровно то, что я в неё положил.
  · Ожидание: суммарно десятки МБ, доля float64 > 0.8, и крупнейший элемент — кадр RGB.
  · Что убивает ожидание: доля float64 мала, или резидент — единицы МБ (тогда шины тут нет вовсе).

**② РОЛИК НА СВОИХ ФОРМАХ.** Проход на ТЕХ САМЫХ формах, что нашлись в ①, при float64 против
float32, плюс промоушен uint8 → float. Меряется достигнутая полоса (ГБ/с) и отношение.
  · **Гипотеза «шина» жива, если** float32 идёт быстрее float64 в 1.6-2.0 раза (проход ограничен
    байтами) И достигнутая полоса того же порядка, что у памяти этой машины.
  · **Гипотеза «шина» МЕРТВА, если** отношение ≈ 1.0 (проход ограничен не байтами) — тогда правка
    dtype даст в тике ноль, ровно как дала в органе глубины, и дальше идти НЕ НАДО.

⊙⊙⊙⊙ **И ЗДЕСЬ ПРИБОР ПОЙМАЛ СВОЕГО АВТОРА — ЗАПИСАНО, ЧТОБЫ НЕ ПОВТОРИТЬ.** Первая редакция ② гоняла
`c = a * b` — учебниковый поэлементный проход — и он честно показал ×2.6, то есть «шина». Но тик
живёт НЕ ИМ: его главный примитив — `arr.mean(2)`, перевод RGB в серый, и вот он от dtype не
зависит ВОВСЕ (5.79 мс float64 против 5.93 float32). Стена у него в том, что редукция идёт по оси
ИЗ ТРЁХ элементов: это не один проход по 1.7 млн отсчётов, а 590 тысяч микро-редукций по три.
⇒ ролик обязан гонять ПРИМИТИВ ПОТРЕБИТЕЛЯ, а не свой канонический — иначе он подтверждает
гипотезу на величине, которой в тике нет. Та же ошибка, что «мерю не ту величину, чем живёт орган»,
только совершённая ВНУТРИ ПРИБОРА, где её труднее заметить.

**③ ДОЛЯ ПРОХОДОВ В ТИКЕ.** ① и ② вместе НЕ доказывают ничего: они говорят, что ПРОХОД упирается
в байты, и молчат о том, какую долю тика проходы занимают. Дыра видна арифметикой — тонкий тик при
1024 тратит ~136 нс на пиксель, а полнокадровый поэлементный проход стоит 0.2-0.6 нс на отсчёт,
то есть 80 мс = четыре сотни проходов, чего быть не может. Значит время в основном НЕ в них, и
dtype купит РОВНО свою долю. Она и меряется: `tottime` (СВОЁ время, без вложенных) по видам работы.
  · Гипотеза «шина» окупается, если поэлементная доля ≥ 0.3 — тогда правка даёт ≥ 12 мс из 80,
    что тик уже различает.
  · Гипотеза «шина» НЕ окупается, если доля < 0.15: правка честная, выигрыш ниже шума прибора,
    и грести надо в другом месте — там, где на самом деле стоит время.

⚠ Тик — ШУМНЫЙ прибор (~3%), и им тут ничего не судится: время меряется на ролике, где сигнал в
разы, а не в процентах. Тик появится потом, у правки, и только под гейтом.
⚠ Ролик берёт формы у ЖИВОГО состояния, а не придуманные: «14 МБ» и «1024×576×3» — разные
утверждения, и второе проверяемо.
⚠ Профиль называет ФУНКЦИЮ, а не МЕСТО — за день это соврало трижды. Поэтому ③ печатает сырые
имена рядом с классификацией: классификация, которую нельзя проверить глазами, есть та же догадка.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/video_bus_probe.py
     VB_W / VB_H — окно (умолчание 1024×576) · VB_TICKS — тиков прогрева (умолчание 12)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import time  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

W = int(os.environ.get("VB_W", 1024))
H = int(os.environ.get("VB_H", 576))
TICKS = int(os.environ.get("VB_TICKS", 12))

from utils.determinism import pin  # noqa: E402

pin()


# ── ① перепись резидента ─────────────────────────────────────────────────────
def census(obj, root: str) -> list[tuple[str, tuple, str, int]]:
    """ВСЕ ndarray внутри объекта: (место, форма, dtype, байты). Один уровень в контейнеры.

    Собирается по `vars()` подряд, без списка «интересных» имён: рука, выбирающая, что взвесить,
    взвесит то, что хотела."""
    out: list[tuple[str, tuple, str, int]] = []
    seen: set[int] = set()

    def take(where: str, v) -> None:
        if isinstance(v, np.ndarray):
            if id(v) in seen:
                return                          # один буфер, два имени — не считать дважды
            seen.add(id(v))
            out.append((where, v.shape, str(v.dtype), int(v.nbytes)))

    for name, val in list(vars(obj).items()):
        take(f"{root}.{name}", val)
        if isinstance(val, (list, tuple)) or type(val).__name__ == "deque":
            for i, item in enumerate(list(val)[:64]):
                take(f"{root}.{name}[{i}]", item)
        elif isinstance(val, dict):
            for k, item in list(val.items())[:64]:
                take(f"{root}.{name}[{k!r}]", item)
    return out


def main() -> int:
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    print(__doc__.split("Run:")[0].rstrip())
    print("=" * 78)
    print(f"окно {W}×{H} · прогрев {TICKS} тиков\n")

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(w=W, h=H, lights=[], city=True, seed=2)   # ⚠ то же: VB_W/VB_H
    steer = throttle = 0.0
    t_thin: list[float] = []
    t_thick: list[float] = []
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        # ⊙ ПАРА ГЛАЗ КАЖДЫЙ ТИК, А ТОЛЩИНУ ГОВОРИТ СЛЕД. Удержание второго глаза НЕ делает тик
        # тонким с 08-26 — толщину решает достаточность внутри органа; прежняя форма мерила
        # «толстый тик без стерео» и печатала это как «тонкий».
        t0 = time.perf_counter()
        tr = rt.feed_video_frame(
            frame, depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
            depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed, crash_kinds=kinds,
            skip_recall=True, dt=0.06, frame_right=world.render_right())
        dt = time.perf_counter() - t0
        (t_thin if tr.get("thin") else t_thick).append(dt)
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    vs = getattr(rt, "_video_stream", None)
    if vs is None:
        print("**FAIL** — `_video_stream` не построился, мерить нечего")
        return 1

    rows = census(vs, "video")
    ret = getattr(vs, "_retina", None)
    if ret is not None:
        rows += census(ret, "retina")
    rows.sort(key=lambda r: -r[3])

    total = sum(r[3] for r in rows)
    by_dt: dict[str, int] = defaultdict(int)
    for _w, _s, d, n in rows:
        by_dt[d] += n
    f64 = by_dt.get("float64", 0)

    med_thin = float(np.median(t_thin)) if t_thin else float("nan")
    med_thick = float(np.median(t_thick)) if t_thick else float("nan")
    print(f"тик: тонкий {med_thin * 1e3:.0f} мс · ТОЛСТЫЙ {med_thick * 1e3:.0f} мс "
          f"(справочно — судить правку тиком нельзя, ~3% шум)\n")

    print(f"── ① РЕЗИДЕНТ: {total / 1e6:.1f} МБ в {len(rows)} массивах ──")
    for dt_name, n in sorted(by_dt.items(), key=lambda kv: -kv[1]):
        print(f"   {dt_name:>10}  {n / 1e6:7.2f} МБ  {n / max(1, total):5.0%}")
    print(f"\n   {'место':<38}{'форма':>18}{'dtype':>10}{'МБ':>8}")
    for where, shape, d, n in rows[:16]:
        if n < 200_000:
            break
        print(f"   {where:<38}{str(shape):>18}{d:>10}{n / 1e6:8.2f}")

    checks: list[tuple[str, bool, str]] = []
    checks.append(("резидент — десятки МБ (есть чему быть шиной)", total >= 20e6,
                   f"{total / 1e6:.1f} МБ"))
    checks.append(("доля float64 > 0.8 (промоушен всюду, а не в одном месте)",
                   f64 / max(1, total) > 0.8, f"{f64 / max(1, total):.0%}"))
    big = rows[0] if rows else ("—", (), "—", 0)
    checks.append(("крупнейший резидент — полнокадровый", big[3] >= W * H * 3,
                   f"{big[0]} {big[1]} {big[2]} {big[3] / 1e6:.1f} МБ"))

    # ── ② ролик на СВОИХ формах ─────────────────────────────────────────────
    print("\n── ② РОЛИК: поэлементный проход на найденных формах ──")
    print("   Проход = `c = a * b`: два чтения ⊕ запись, три обхода массива.")
    print(f"   {'форма':>18}{'float64':>12}{'float32':>12}{'×':>7}{'ГБ/с f64':>11}{'ГБ/с f32':>11}")

    shapes = []
    for _w, s, _d, n in rows:
        if n >= 1e6 and s not in shapes:
            shapes.append(s)
        if len(shapes) >= 4:
            break
    if not shapes:
        shapes = [(H, W, 3), (H, W)]

    def bench(shape, dtype, reps=7) -> float:
        a = np.ones(shape, dtype=dtype)
        b = np.full(shape, 1.5, dtype=dtype)
        c = np.empty(shape, dtype=dtype)
        np.multiply(a, b, out=c)                     # прогреть страницы
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            np.multiply(a, b, out=c)
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    ratios = []
    for s in shapes:
        t64 = bench(s, np.float64)
        t32 = bench(s, np.float32)
        n = int(np.prod(s))
        gb64 = n * 8 * 3 / t64 / 1e9
        gb32 = n * 4 * 3 / t32 / 1e9
        ratios.append(t64 / max(t32, 1e-12))
        print(f"   {str(s):>18}{t64 * 1e3:>10.2f} мс{t32 * 1e3:>10.2f} мс"
              f"{t64 / max(t32, 1e-12):>7.2f}{gb64:>11.1f}{gb32:>11.1f}")

    # промоушен кадра: ровно то, что делает `np.asarray(frame, dtype=float)`
    u8 = np.random.default_rng(0).integers(0, 255, (H, W, 3), dtype=np.uint8)

    def promo(dtype, reps=7) -> float:
        np.asarray(u8, dtype=dtype)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            np.asarray(u8, dtype=dtype)
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    p64, p32 = promo(np.float64), promo(np.float32)
    print(f"\n   промоушен кадра uint8 → float64 {p64 * 1e3:.2f} мс · "
          f"→ float32 {p32 * 1e3:.2f} мс · ×{p64 / max(p32, 1e-12):.2f}"
          f"   (это `video.py:1672`, один раз за тик)")

    med_ratio = float(np.median(ratios)) if ratios else 1.0
    peak_gb = max((int(np.prod(s)) * 4 * 3 / bench(s, np.float32) / 1e9) for s in shapes)

    # ⊙⊙⊙⊙ ПРИМИТИВ ПОТРЕБИТЕЛЯ, а не канонический: тик живёт `arr.mean(2)`, и именно на нём
    # решается судьба гипотезы. Рядом — замена, БИТ В БИТ равная (у mean по трём элементам
    # редукция последовательна, поэтому (a+b+c)/3 совпадает точно, а не «в пределах эпсилон»).
    print("\n   ПРИМИТИВ ТИКА — перевод RGB в серый на (H, W, 3):")
    hdr = f"   {'':>22}{'float64':>12}{'float32':>12}{'×dtype':>9}"
    print(hdr)
    for label, fn in (("arr.mean(2)", lambda a: a.mean(2)),
                      ("(a+b+c)/3 — бит в бит", lambda a: (a[..., 0] + a[..., 1] + a[..., 2]) / 3),
                      ("a @ [⅓,⅓,⅓]", lambda a: a @ np.full(3, 1 / 3, dtype=a.dtype))):
        row = []
        for dtn in (np.float64, np.float32):
            x = np.ones((H, W, 3), dtype=dtn)
            fn(x)
            ts = []
            for _ in range(7):
                _t0 = time.perf_counter(); fn(x); ts.append(time.perf_counter() - _t0)
            row.append(float(np.median(ts)))
        print(f"   {label:>22}{row[0] * 1e3:>10.2f} мс{row[1] * 1e3:>10.2f} мс"
              f"{row[0] / max(row[1], 1e-12):>9.2f}")
        if label.startswith("arr.mean"):
            mean_base = row[0]                       # то, что стоит в коде сейчас (float64)
        elif label.startswith("(a+b+c)"):
            mean_alt = row[0]                        # бит-в-бит замена, тот же float64
    _x = np.random.default_rng(0).random((H, W, 3))
    _exact = bool(np.array_equal(_x.mean(2), (_x[..., 0] + _x[..., 1] + _x[..., 2]) / 3))
    print(f"   `(a+b+c)/3` == `mean(2)` бит в бит: {_exact}"
          f"   ⊙ у mean по ТРЁМ элементам редукция последовательна, потому совпадение точное")
    # ⚠ Отношение dtype у `mean(2)` МЕЖДУ ПРОГОНАМИ ГУЛЯЕТ (видено 1.02 и 1.47) — на нём утверждение
    # не строится. Устойчивы два: у примитива есть БИТ-В-БИТ замена втрое-вчетверо дешевле, и
    # дешевеет она не от dtype, а от того, что редукция по оси из трёх превращается в три прохода.
    checks.append(("② у главного примитива есть БИТ-В-БИТ замена ≥2× дешевле (дело не в dtype)",
                   _exact and mean_alt > 0 and mean_base / mean_alt >= 2.0,
                   f"mean(2) {mean_base * 1e3:.2f} мс → {mean_alt * 1e3:.2f} мс "
                   f"(×{mean_base / max(mean_alt, 1e-12):.1f}), бит в бит {_exact}"))

    # ── ③ доля поэлементных проходов в тике ─────────────────────────────────
    import cProfile  # noqa: PLC0415
    import pstats  # noqa: PLC0415

    N_PROF = 6
    prof = cProfile.Profile()
    for _ in range(N_PROF):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()                      # мир НЕ профилируется — вопрос про тик
        prof.enable()
        tr = rt.feed_video_frame(
            frame, depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
            depth_law=world.depth_law(), skip_recall=True, dt=0.06)
            # ⊗⊗ ПРАВОГО ГЛАЗА ЗДЕСЬ БЫТЬ НЕ ДОЛЖНО, и я его сюда поставил (08-12), нарушив правило,
            # которое сам же цитировал: пара нужна ТОЛЬКО толстому тику, глубина зарабатывается там.
            # Цена ошибки видна ровно этим прибором: профилируемый ТОНКИЙ тик 11 мс → 221 мс, из них
            # 189 — `panda3d.renderFrame`, то есть ВТОРОЙ РЕНДЕР МИРА на каждом тонком кадре.
            # ⊙ Глубину зарабатывает прогрев выше — он чередует тонкие и толстые как продакшен.
        prof.disable()
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    # ⚠ Классификация ПЕЧАТАЕТСЯ рядом с сырым именем: её нельзя проверить — значит это догадка.
    _MARKS = (
        ("torch/GPU", ("torch", "aten::", "cuda")),
        ("фурье", ("fft", "pocketfft")),
        ("ndimage", ("ndimage", "_nd_image", "scipy")),
        # ⊙ РЕДУКЦИЯ отделена от поэлементного НАМЕРЕННО, и это не вкус: у прохода стена в байтах,
        # а у редукции по КОРОТКОЙ оси — в числе микро-редукций. Слитые вместе, они дали 55%
        # «поэлементного» и подтвердили гипотезу, которой ② противоречит. Категория, скрывающая
        # разницу в МЕХАНИЗМЕ, есть способ подтвердить что угодно.
        ("РЕДУКЦИЯ", ("numpy.ufunc", "'sum'", "'mean'", "'max'", "'min'", "'any'", "'all'",
                      "'argmin'", "'argmax'", "_methods", "fromnumeric")),
        ("ПОЭЛЕМЕНТНО", ("built-in method numpy", "'astype'", "'nonzero'", "copyto", "'clip'",
                         "'round'", "'take'", "'repeat'", "'reshape'", "core.numeric",
                         "'copy'", "stride_tricks")),
    )

    def kind(fn) -> str:
        s = f"{fn[0]}::{fn[2]}".lower()
        for label, marks in _MARKS:
            if any(m.lower() in s for m in marks):
                return label
        return "прочее"

    st = pstats.Stats(prof)
    per: dict[str, float] = defaultdict(float)
    items = []
    for fn, rec in st.stats.items():
        tt = rec[2] / N_PROF                         # СВОЁ время, без вложенных
        k = kind(fn)
        per[k] += tt
        items.append((tt, k, fn))
    items.sort(reverse=True)
    tot_self = sum(per.values())

    print(f"\n── ③ ГДЕ СТОИТ ТОНКИЙ ТИК: своё время по видам ({tot_self * 1e3:.0f} мс на тик) ──")
    for k, v in sorted(per.items(), key=lambda kv: -kv[1]):
        print(f"   {k:>14}  {v * 1e3:7.1f} мс  {v / max(tot_self, 1e-9):5.0%}")
    print(f"\n   {'мс':>7}  {'вид':<14} сырое имя (проверяемо глазами)")
    for tt, k, fn in items[:18]:
        where = f"{os.path.basename(fn[0])}:{fn[1]}:{fn[2]}"
        print(f"   {tt * 1e3:7.2f}  {k:<14} {where[:78]}")

    # ── ④ МЕСТО, а не функция ───────────────────────────────────────────────
    # Самая крупная строка ③ — сводная («reduce» всех редукций разом), и как указание она пуста.
    # Здесь она разворачивается в вызывающих, а рядом печатается своё время СУБСТРАТНЫХ мест.
    print("\n── ④ МЕСТО: кто зовёт крупнейшую строку ③, и где стоит СВОЁ время субстрата ──")
    def _is_ours(fn) -> bool:
        return fn[0].startswith(_ROOT) and ".venv" not in fn[0] and "scripts" not in fn[0]

    def blame(fn, amount: float, seen=()) -> dict:
        """Своё время библиотечной строки — вверх по вызывающим до СУБСТРАТНОГО места.

        Делится пропорционально cumtime рёбер. Приблизительно — и сказано, что приблизительно;
        зато отвечает на «кто виноват», а не «чем именно занят процессор»."""
        if _is_ours(fn) or fn in seen:
            return {fn: amount}
        callers = st.stats.get(fn, (0, 0, 0, 0, {}))[4]
        tot = sum(r[3] for r in callers.values())
        if not callers or tot <= 0 or len(seen) > 16:
            return {fn: amount}
        out: dict = defaultdict(float)
        for cfn, rec in callers.items():
            for k, v in blame(cfn, amount * rec[3] / tot, seen + (fn,)).items():
                out[k] += v
        return out

    charged: dict = defaultdict(float)
    for tt, _k, fn in items:
        if _is_ours(fn):
            charged[fn] += tt                        # своё время субстратной строки — её собственное
        else:
            for k, v in blame(fn, tt).items():
                charged[k] += v
    top_blame = sorted(((v, k) for k, v in charged.items()), reverse=True)
    print("   ВИНА за чужое время, отнесённая вверх до субстратного места (приблизительно):")
    for v, fn in top_blame[:12]:
        rel = (os.path.relpath(fn[0], _ROOT).replace("\\", "/")
               if isinstance(fn[0], str) and os.path.isabs(fn[0]) else str(fn[0]))
        print(f"      {v * 1e3:7.2f} мс · {rel}:{fn[1]}:{fn[2]}")

    own = [(tt, fn) for tt, _k, fn in items
           if fn[0].startswith(_ROOT) and "scripts" not in fn[0]]
    own.sort(reverse=True)
    print("\n   своё время субстратных мест (без вложенных):")
    for tt, fn in own[:10]:
        rel = os.path.relpath(fn[0], _ROOT).replace("\\", "/")
        print(f"      {tt * 1e3:7.2f} мс · {rel}:{fn[1]}:{fn[2]}")

    elem_share = per.get("ПОЭЛЕМЕНТНО", 0.0) / max(tot_self, 1e-9)
    checks.append(("③ поэлементная доля ≥ 0.3 (dtype окупает себя в тике)", elem_share >= 0.3,
                   f"{elem_share:.0%} = {per.get('ПОЭЛЕМЕНТНО', 0.0) * 1e3:.0f} мс, "
                   f"а редукций {per.get('РЕДУКЦИЯ', 0.0) / max(tot_self, 1e-9):.0%} — "
                   f"и они от dtype НЕ зависят"))

    # ⚠ Пре-регистрированный потолок 2.0 был МОЙ ПРОМАХ, и он записан здесь, а не молча расширен:
    # у прохода на 3-канальном кадре рабочий набор при float64 — 42 МБ (мимо L3), при float32 —
    # 21 МБ (внутрь), поэтому отношение ЗАКОННО превышает два. Утверждение проверяет ПОЛ.
    checks.append(("ролик: float32 быстрее float64 ≥1.6× (проход ограничен БАЙТАМИ)",
                   med_ratio >= 1.6, f"медиана ×{med_ratio:.2f} (потолок 2.0 в пре-регистрации "
                                     f"был поставлен неверно — переход через L3)"))
    checks.append(("достигнутая полоса — порядок памяти, а не кэша-регистров",
                   peak_gb >= 3.0, f"пик {peak_gb:.1f} ГБ/с"))

    print("\n" + "=" * 78)
    fails = 0
    for label, ok, detail in checks:
        if not ok:
            fails += 1
        print(f"  [{'PASS' if ok else '**FAIL**'}] {label} — {detail}")

    print()
    if elem_share < 0.15:
        print("⊗ ГИПОТЕЗА «ШИНА» МЕРТВА КАК ГЛАВНАЯ ПРИЧИНА — по СВОЕМУ пре-регистрированному условию.")
        print(f"  Резидент действительно полнокадровый и во float64 (①), канонический проход")
        print(f"  действительно ограничен байтами (×{med_ratio:.1f}) — но чисто поэлементного в тике")
        print(f"  {elem_share:.0%} при заявленном пороге 30%, а половина стоит в РЕДУКЦИЯХ, которые")
        print(f"  дешевеют не от dtype. ⇒ потолок правки dtype "
              f"~{per.get('ПОЭЛЕМЕНТНО', 0.0) * 0.5e3:.0f} мс из {tot_self * 1e3:.0f} — ниже шума тика.")
        print("  ⊙ Куда грести — говорит ④: смотреть не ВИД работы, а МЕСТО, и там величины")
        print("    у потребителей УГЛОВЫЕ, а считаются они на плотности источника.")
    elif med_ratio < 1.3:
        print("⊗ ГИПОТЕЗА «ШИНА» МЕРТВА на ролике: проход на своих формах от dtype НЕ зависит.")
        print("  Правка dtype даст в тике ноль — ровно как дала в органе глубины. Не идти дальше.")
    elif fails == 0:
        print("⊙ ГИПОТЕЗА «ШИНА» ЖИВА по всем: резидент полнокадровый и во float64, проход ограничен")
        print("  байтами, главный примитив тоже, и поэлементного достаточно. Дальше — dtype и гейт.")
    else:
        print("⚠ ЧАСТИЧНО: см. FAIL выше — какой именно ноги не хватает, той и нет.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
