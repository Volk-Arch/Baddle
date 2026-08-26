"""source_readers — КТО ОТКРЫЛ ДВЕРЬ К ИСТОЧНИКУ. Не вывод по профилю, а список имён.

⊙⊙⊙⊙ ЗАЧЕМ ОТДЕЛЬНО ОТ `vision_scaling_probe`. Тот ловит нарушителя по ОТНОШЕНИЮ ВРЕМЁН при
удвоении плотности — и это вывод, а не факт. У вывода две дыры, и обе я видел за день:
  · он ШУМИТ НА ГРАНИЦЕ — место, стоящее у самого бара, качается через него между прогонами;
  · он МОЛЧИТ ПРО ДЕШЁВОГО ЧИТАТЕЛЯ — орган, который берёт полный кадр, но делает с ним что-то
    копеечное, в отношении не вылезет вовсе, а плотность источника всё равно потребует.
Здесь читатель объявляет себя САМИМ ДОСТУПОМ: у `phase_visual.Look` ровно две двери на полную
плотность (`.src` и `.grey_src`), и обе умеют сказать, кто вошёл. Гейт сверяет вошедших со
списком тех, кому это ОБЪЯВЛЕНО каскадом.

## ПРЕ-РЕГИСТРАЦИЯ

Прогон тиков со снятой пробой-наблюдателем. На каждое обращение к двери записывается МЕСТО —
первый кадр стека вне самого адаптера. Потом список сверяется с объявленным.
  · **ЗДОРОВО:** вошли только объявленные (фовея ⊕ грани ⊕ чтение). Значит второй слой ДЕРЖИТ:
    не «мы посмотрели профиль и вроде никто», а «дверь одна, и вот кто в неё входил».
  · **БОЛЬНО:** вошёл кто-то ещё ⇒ либо орган читает источник зря, либо список неполон, и тогда
    его надо ДОПОЛНИТЬ С ПРИЧИНОЙ из каскада, а не молча.
⚠ Проба видит только тех, кто ходит ЧЕРЕЗ ВЗГЛЯД. Орган, которому массив передали напрямую, ей
невидим — это и есть предел второго слоя на сегодня, и он назван, а не замолчан.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/source_readers_probe.py
     SR_TICKS — тиков (умолчание 6)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from collections import defaultdict  # noqa: E402

TICKS = int(os.environ.get("SR_TICKS", 6))

from utils.determinism import pin  # noqa: E402

pin()

#: КОМУ ПОЛНАЯ ПЛОТНОСТЬ ОБЪЯВЛЕНА — та же цитата каскада, что и в `vision_scaling_probe`:
#: «ГРАНИ предмета (силуэт·цвет·структура·фактура) — ПОЛНОЕ», фовея полная по определению,
#: чтению нужна деталь глифа. ⚠ Дописать сюда имя = объявить, что орган живёт в пикселях
#: источника, и это требует такой же цитаты. Молча — значит отменить инвариант.
DECLARED = {
    "process/video.py:_select_gaze",     # фовея: её радиус объявлен в пикселях ИСТОЧНИКА
    "process/video.py:_track_object",    # грани предмета + фовеальный кроп + чтение
    # ⊙ Полоса под бампером живёт в пикселях ИСТОЧНИКА: сдвиг, который она возвращает, измеряется
    # в них же и кормит ВЫУЧЕННЫЕ шкалы темпа (`_gflow_peak`). Перевести её на поле = поделить
    # величину вчетверо и потянуть за собой эти шкалы — это правка ТЕМПА, а не плотности, и она
    # требует своего гейта. ⊘ Пока не сделана — строка держится с этой причиной, не «на всякий».
    "process/video.py:_ground_flow",
}

HITS: dict = defaultdict(lambda: defaultdict(int))     # место → дверь → сколько раз


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    print("=" * 88)

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    import adapters.phase_visual as pv

    def watcher(door: str) -> None:
        f = sys._getframe(2)                       # 0 — тут, 1 — property, 2 — вошедший
        while f is not None:
            fn = f.f_code.co_filename
            if fn.startswith(_ROOT) and "phase_visual" not in fn and "scripts" not in fn:
                place = f"{os.path.relpath(fn, _ROOT).replace(chr(92), '/')}:{f.f_code.co_name}"
                HITS[place][door] += 1
                return
            f = f.f_back

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(lights=[], city=True, seed=2)
    steer = throttle = 0.0
    for i in range(2):                              # прогрев без наблюдателя
        world.step(0.06, steer=steer, throttle=throttle)
        # ⚠ ДОВОДЫ ФИЛЬТРУЮТСЯ ПО СИГНАТУРЕ — приём дома. Он же и ОПАСЕН: исчезнувший
        #   довод выбрасывается МОЛЧА, и проба идёт зелёной без своего входа. Здесь это
        #   безвредно (нужен сам ТИК), но там, где довод и есть вопрос, — гейт над пустотой.
        _kw = dict(semantic=world.semantic, nav=float(world.nav_hint()), depth_law=world.depth_law(), skip_recall=True, dt=0.06)
        _ok = set(__import__('inspect').signature(rt.feed_video_frame).parameters)
        rt.feed_video_frame(world.render(), **{k: v for k, v in _kw.items() if k in _ok})
    pv.watch_source(watcher)
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle)
        tr = rt.feed_video_frame(world.render(), depth_law=world.depth_law(), skip_recall=True, dt=0.06, frame_right=world.render_right())
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
    pv.watch_source(None)

    print(f"тиков: {TICKS}\n")
    print(f"   {'место':<44}{'src':>7}{'grey_src':>10}   объявлено")
    undeclared = []
    for place in sorted(HITS, key=lambda k: -sum(HITS[k].values())):
        d = HITS[place]
        ok = place in DECLARED
        if not ok:
            undeclared.append(place)
        print(f"   {place:<44}{d.get('src', 0):>7}{d.get('grey_src', 0):>10}"
              f"   {'да' if ok else '⚠ НЕТ'}")
    unused = sorted(DECLARED - set(HITS))
    if unused:
        print(f"\n   ⊙ объявлены, но НЕ входили: {', '.join(unused)}")
        print("     ⇒ строка в списке без входящего — кандидат на УДАЛЕНИЕ, а не на «пусть будет»")

    print("\n" + "=" * 88)
    if undeclared:
        print(f"⊗ **FAIL** — дверь к источнику открыли НЕобъявленные ({len(undeclared)}):")
        for u in undeclared:
            print(f"      {u}")
        print("  ⇒ либо орган читает источник зря (перевести на `.field`), либо это законно —")
        print("    и тогда строка в DECLARED с ЦИТАТОЙ каскада, а не молча.")
        code = 1
    else:
        print("⊙ ДВЕРЬ ДЕРЖИТ: в полную плотность входили только объявленные.")
        print("  ⚠ Видны лишь те, кто ходит ЧЕРЕЗ ВЗГЛЯД; орган с массивом напрямую этой пробе")
        print("    невидим — предел второго слоя на сегодня, названный, а не замолчанный.")
        code = 0
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
