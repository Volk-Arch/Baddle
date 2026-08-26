"""swallowed — ЧТО ПАДАЕТ ВНУТРИ ТИКА И БЫВАЕТ ПРОГЛОЧЕНО. Один прибор на весь класс.

⊙⊙⊙⊙ ПОВОД. За одну сессию 08-01 тракт молча умирал ШЕСТЬ раз, и каждый раз это было проглоченное
`except`: `NameError` после переименования импорта · `UnboundLocalError` от импорта в чужой ветке ·
обращение к переменной, которую я же и удалил. Ловил их КАЖДЫЙ РАЗ ДРУГОЙ прибор:
  · перепись — по НУЛЮ вызовов у органа, обязанного сработать;
  · гейт дверей — по «объявлен, но не входил»;
  · ездовой гейт — по скорости 4.264 → 0.840, потому что поле не строилось (оно не открывает
    двери и не числится органом, так что первые два его не видели).
Три прибора, три класса — и ни один не общий. А общее у всех шести ОДНО: **исключение ВОЗБУЖДАЛОСЬ**.
Проглоченное — значит не дошло до вывода, но не значит не случившееся.

⇒ Здесь ловится сам факт. `sys.settrace` с событием `exception` видит КАЖДОЕ возбуждение внутри
тика, включая те, что через строку уходят в `except: pass`.

## ПРЕ-РЕГИСТРАЦИЯ

**ЧТО СЧИТАТЬ ДЕФЕКТОМ — объявлено ДО прогона, а не подобрано по результату.**
Дефект: `NameError` · `UnboundLocalError` · `AttributeError` · `TypeError` · `IndexError`.
Эти пять НИКОГДА не бывают потоком управления — они значат «код не сошёлся сам с собой».
Не дефект: `ImportError` (необязательная зависимость), `KeyError`, `ValueError`, `StopIteration`,
`ZeroDivisionError` — ими законно проверяют форму данных.
  · ЗДОРОВО: ни одного из пяти за прогон.
  · БОЛЬНО: хоть одно ⇒ где-то тракт молча не исполняется, и тик от этого только БЫСТРЕЕ.

⚠ `settrace` дорог — миллисекунды здесь читать нельзя, читаются ИМЕНА и МЕСТА.
⚠ Проба видит Python-кадры; исключение, возбуждённое и пойманное внутри C-расширения, ей невидимо.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/swallowed_probe.py
     SW_TICKS — тиков (умолчание 4)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from collections import defaultdict  # noqa: E402

TICKS = int(os.environ.get("SW_TICKS", 4))

from utils.determinism import pin  # noqa: E402

pin()

#: ПЯТЬ, которые никогда не бывают потоком управления: они значат, что код не сошёлся сам с собой.
FATAL = ("NameError", "UnboundLocalError", "AttributeError", "TypeError", "IndexError")

SEEN: dict = defaultdict(int)          # (тип, место) → сколько раз


def _tracer(frame, event, arg):
    if event == "exception":
        exc = arg[0].__name__ if arg and arg[0] is not None else "?"
        fn = frame.f_code.co_filename
        if fn.startswith(_ROOT) and ".venv" not in fn and "scripts" not in fn:
            place = f"{os.path.relpath(fn, _ROOT).replace(chr(92), '/')}:{frame.f_lineno}"
            SEEN[(exc, place, frame.f_code.co_name)] += 1
    return _tracer


def _self_test() -> bool:
    """⊙⊙⊙⊙ САМОПРОВЕРКА ПРИБОРА — потому что его ответ есть НОЛЬ, а ноль без проверки инструмента
    не значит ничего. Возбуждаем заведомое исключение и глотаем его ровно так, как это делает
    продакшен; трассировщик обязан его увидеть. Не увидел — гейт падает, а не радуется."""
    import process.video as vid
    probe = "\n".join(("def _swallow_selftest():",
                       "    try:",
                       "        raise NameError('self-test')",
                       "    except Exception:",
                       "        pass", ""))
    exec(compile(probe, os.path.join(_ROOT, "process", "video.py"), "exec"), vid.__dict__)
    before = len(SEEN)
    sys.settrace(_tracer)
    try:
        vid._swallow_selftest()
    finally:
        sys.settrace(None)
    caught = any(k[0] == "NameError" for k in list(SEEN)[before:])
    for k in [k for k in SEEN if k[2] == "_swallow_selftest"]:
        del SEEN[k]                                  # след самопроверки не должен попасть в отчёт
    return caught


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    print("=" * 88)

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    if not _self_test():
        print("⊗ **FAIL** — САМОПРОВЕРКА НЕ ПРОШЛА: трассировщик не увидел заведомо проглоченного")
        print("  исключения. Значит его «ноль дефектов» ничего не означает, и читать его нельзя.")
        sys.stdout.flush(); os._exit(1)
    print("⊙ самопроверка прошла: трассировщик видит проглоченное\n")

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(lights=[], city=True, seed=2)
    steer = throttle = 0.0
    for i in range(2):                                    # прогрев — БЕЗ трассировки
        world.step(0.06, steer=steer, throttle=throttle)
        # ⚠ ДОВОДЫ ФИЛЬТРУЮТСЯ ПО СИГНАТУРЕ — приём дома. Он же и ОПАСЕН: исчезнувший
        #   довод выбрасывается МОЛЧА, и проба идёт зелёной без своего входа. Здесь это
        #   безвредно (нужен сам ТИК), но там, где довод и есть вопрос, — гейт над пустотой.
        _kw = dict(semantic=world.semantic, nav=float(world.nav_hint()), depth_law=world.depth_law(), skip_recall=True, dt=0.06)
        _ok = set(__import__('inspect').signature(rt.feed_video_frame).parameters)
        rt.feed_video_frame(world.render(), **{k: v for k, v in _kw.items() if k in _ok})
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle)
        fr, dep, sem = world.render(), world.depth, world.semantic
        nav, law = float(world.nav_hint()), world.depth_law()
        sys.settrace(_tracer)
        try:
            _kw = dict(semantic=sem, nav=nav, depth_law=law, skip_recall=True, dt=0.06, frame_right=world.render_right())
            _ok = set(__import__('inspect').signature(rt.feed_video_frame).parameters)
            tr = rt.feed_video_frame(fr, **{k: v for k, v in _kw.items() if k in _ok})
        finally:
            sys.settrace(None)
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    # ── ВТОРОЙ ЭТАП: ПУТЬ ПАМЯТИ. Езда всегда идёт со `skip_recall=True` (все четыре вызова в
    # `drive_runner`), поэтому первый этап НЕ КАСАЕТСЯ узнавания, мозаики саккад и вспоминания —
    # а это большой кусок поверхности. ⊙⊙ Мерено 08-06 статически: из 398 проглоченных `except`
    # **378 суть `except Exception: pass`**, то есть по тексту не отличимые друг от друга; типом
    # их не разделить, и остаётся один вопрос — КАКИЕ СРАБАТЫВАЮТ. Значит покрытие прибора и есть
    # предмет работы: «ноль» стоит ровно столько, сколько путей он прошёл.
    n_drive = sum(SEEN.values())
    for i in range(max(2, TICKS // 2)):
        world.step(0.06, steer=steer, throttle=throttle)
        fr, dep, sem = world.render(), world.depth, world.semantic
        sys.settrace(_tracer)
        try:
            rt.feed_video_frame(fr, depth_law=world.depth_law(), skip_recall=False, dt=0.18)
        finally:
            sys.settrace(None)
    n_recall = sum(SEEN.values()) - n_drive
    world.close()
    print(f"   покрыто: тик езды (skip_recall=True) · тик ПАМЯТИ (skip_recall=False)")
    print(f"   возбуждений: на езде {n_drive} · на памяти {n_recall}")
    print("   ⚠ НЕ покрыто и потому не судится: чат · LLM · задачи · ночь/консолидация\n")

    # ── СВЕРКА ДВУХ НЕЗАВИСИМЫХ ПРИБОРОВ на одном классе. `settrace` видит ВОЗБУЖДЕНИЕ и слеп за
    # пределами прогоняемых путей; счётчик `utils.swallow` пишется в самом `except` и потому не
    # знает покрытия вовсе — зато не видит того, что возбудилось и НЕ было проглочено.
    # ⊙⊙ Расхождение между ними есть находка САМО ПО СЕБЕ: settrace без счётчика значит, что
    # исключение поймал НЕ инструментированный `except`; счётчик без settrace — что глотание
    # случилось вне трассируемого окна.
    from utils.swallow import report as _sw_report, total as _sw_total
    print(f"   счётчик `utils.swallow`: проглочено {_sw_total()} "
          f"(мест {len(_sw_report())}), из них дефектных {len(_sw_report(True))}")
    for _f, _ln, _t, _n in _sw_report()[:8]:
        print(f"      {_t:<20} ×{_n:<4} {os.path.relpath(_f, _ROOT)}:{_ln}")
    print()

    fatal = {k: v for k, v in SEEN.items() if k[0] in FATAL}
    other = defaultdict(int)
    for (exc, _pl, _fn), v in SEEN.items():
        if exc not in FATAL:
            other[exc] += v

    print(f"тиков: {TICKS}\n")
    print(f"   возбуждений всего: {sum(SEEN.values())} · из них ДЕФЕКТНЫХ: {sum(fatal.values())}")
    if other:
        print(f"   законные (поток управления): "
              f"{' · '.join(f'{k} ×{v}' for k, v in sorted(other.items(), key=lambda kv: -kv[1]))}")
    if fatal:
        print("\n   ⊗ ДЕФЕКТНЫЕ — код не сошёлся сам с собой:")
        for (exc, place, fname), n in sorted(fatal.items(), key=lambda kv: -kv[1]):
            print(f"      {exc:<20} ×{n:<4} {place}  ({fname})")

    print("\n" + "=" * 88)
    if fatal:
        print(f"⊗ **FAIL** — внутри тика возбуждено {sum(fatal.values())} исключений, которые не бывают")
        print("  потоком управления. Каждое означает МОЛЧА НЕ ИСПОЛНЕННЫЙ участок: работа не падает")
        print("  наружу, она просто не делается, и тик от этого становится БЫСТРЕЕ.")
        code = 1
    else:
        print("⊙ ПРОГЛОЧЕННЫХ ДЕФЕКТОВ НЕТ: ни NameError, ни UnboundLocal, ни Attribute/Type/Index.")
        print("  ⚠ Видны Python-кадры; исключение, пойманное внутри C-расширения, этой пробе невидимо.")
        code = 0
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
