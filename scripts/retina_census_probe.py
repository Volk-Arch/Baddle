"""retina_census — СКОЛЬКО РАЗ за тик исполняется преобразование, и над сколькими РАЗНЫМИ входами.

⊙⊙⊙⊙ ПОВОД (Игорь 08-01): «мне всё ещё кажется, что у нас слишком много преобразований в целом.
С двух глаз идёт КАРТИНКА, не десять захватов каждый раз, и дальше каскад преобразований
исходного… у всего есть потребители».

Это проверяемое утверждение, и проверять его надо в правильной величине. «Много преобразований»
может значить две РАЗНЫЕ вещи, и лечатся они противоположно:
  · **много РАЗНЫХ** преобразований — тогда лишние надо снимать, и вопрос «кто потребитель»;
  · **много ИСПОЛНЕНИЙ** одного и того же над одним и тем же кадром — тогда снимать нечего,
    а надо ДЕРЖАТЬ результат: потребители ходят за сырым кадром и переоткрывают одно и то же.
Первое — про состав органа, второе — про его устройство. Прибор считает ОБА числа порознь.

⊙ И у второго есть точная биологическая форма. Сетчатка НЕ отдаёт сырое изображение каждой
зрительной области: она один раз считает небольшой набор параллельных каналов (магно ⊕ парво,
ON/OFF, цветооппонентные), и всё, что выше, читает ИХ. Никакая V4 не фотографирует мир заново.
Если у нас одно преобразование исполняется над одним кадром пять раз — это не «дорого»,
это ДРУГАЯ АРХИТЕКТУРА, и держатель (один вход, набор каналов, все читают их) — не приём
экономии, а возврат к той, что в биологии.

## ЧТО СЧИТАЕТСЯ

Оборачиваются функции фронт-энда — прямо в пробе, БЕЗ правки продакшена (обёртка снимается в
конце). На каждый тик пишется: сколько ВЫЗОВОВ, сколько РАЗНЫХ входов (по тождеству объекта,
ссылки удерживаются в пределах тика, чтобы `id` не переиспользовался), и сколько мегапикселей
суммарно прошло. Отношение «вызовов / разных входов» и есть ответ на вопрос Игоря:
  · ≈ 1.0 — каждый вход обработан однажды, лишнего нет;
  · > 1.0 — ровно во столько раз одно и то же считается заново.

⊙⊙⊙⊙ **И ПРИБОР ЧУТЬ НЕ СОВРАЛ В СВОЮ ПОЛЬЗУ — записано, чтобы не повторить.** Первая редакция
считала ВЫЗОВЫ и объявляла их повторы «пересчётом». Но у двух преобразований (`field`, `_prep`)
есть ПАМЯТЬ ПО ТОЖДЕСТВУ КАДРА: их повторный вызов стоит поиска в словаре, а не работы. Отдать
это как «38% работы впустую» значило бы отдать РАСПРЕДЕЛЕНИЕ ЭКСТРЕМУМОМ. Поэтому колонка
«память» объявлена явно, и лишними считаются только исполнения БЕЗ неё.
⊙ Заодно это и есть довод за держатель: сегодня повтор гасится ДВУМЯ САМОДЕЛЬНЫМИ мемо, каждое
из которых — отдельное место, где можно протухнуть или разъехаться при двух потоках. Держатель
делает то же одним устройством: один вход → набор каналов → все читают их.

⚠ Тождество входа — не хеш содержимого (эвристика, которая однажды вернёт чужое) и не адрес
(переиспользуется после сборки мусора): ссылки держатся до конца тика.
⚠ Обёртка добавляет свою цену, поэтому МИЛЛИСЕКУНДЫ здесь читать не надо — для них есть
`vision_scaling_probe`. Здесь читаются СЧЁТЧИКИ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/retina_census_probe.py
     RC_W / RC_H — окно (умолчание 1024×576) · RC_TICKS — тиков (умолчание 6)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

W = int(os.environ.get("RC_W", 1024))
H = int(os.environ.get("RC_H", 576))
TICKS = int(os.environ.get("RC_TICKS", 6))

from utils.determinism import pin  # noqa: E402

pin()

CALLS: dict = defaultdict(int)          # имя → вызовов за прогон
INPUTS: dict = defaultdict(set)         # имя → множество тождеств входов (в пределах тика)
PIXELS: dict = defaultdict(float)       # имя → мегапикселей прошло
_KEEP: list = []                        # держим ссылки, чтобы `id` не переиспользовался

#: У КОГО ЕСТЬ ПАМЯТЬ ПО ТОЖДЕСТВУ КАДРА — их повторный вызов стоит поиска в словаре, а не работы.
#: Объявлено явно, потому что иначе повтор вызова читается как повтор РАБОТЫ, а это разные вещи.
MEMOISED = {"ВЫБОРКА В ПОЛЕ", "фронт-энд банка"}

#: ⊗⊗⊗ ОРГАНЫ, КОТОРЫЕ ОБЯЗАНЫ СРАБОТАТЬ НА ТОЛСТОМ ТИКЕ. Ноль вызовов у любого из них = тракт
#: МОЛЧА УМЕР, и это ловится ТОЛЬКО счётчиком: упавшая работа не замедляет тик, она его УСКОРЯЕТ.
#: За один день 08-01 так сломалось ТРИ раза, и каждый раз VITALS с ездовыми пробами оставались
#: зелёными — потому что фовеальное кодирование ни одной из них не судится. Поэтому проверка
#: живёт здесь: она не про цену, она про то, что орган ВООБЩЕ работает.
MUST_FIRE = ("серый", "ВЫБОРКА В ПОЛЕ", "сегментация", "сегменты глубины", "силуэт",
             "цвет предмета", "структура", "фактура", "банк Gabor", "фронт-энд банка",
             "надвигание", "эгодвижение", "зум", "поток пола")


def _fingerprint(a) -> int:
    """Тождество входа. Ссылка удерживается — иначе `id` соврёт после сборки мусора."""
    _KEEP.append(a)
    return id(a)


def wrap(mod, name: str, label: str, argi: int = 0) -> None:
    fn = getattr(mod, name, None)
    if fn is None or getattr(fn, "_census", False):
        return

    def wrapped(*a, **kw):
        CALLS[label] += 1
        if len(a) > argi:
            x = a[argi]
            try:
                arr = np.asarray(x) if not isinstance(x, (list, tuple)) else np.asarray(x[0])
                INPUTS[label].add(_fingerprint(x))
                PIXELS[label] += float(arr.shape[0] * arr.shape[1]) / 1e6 if arr.ndim >= 2 else 0.0
            except Exception:
                pass
        return fn(*a, **kw)

    wrapped._census = True
    wrapped._orig = fn
    setattr(mod, name, wrapped)


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    print("=" * 88)

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld
    import adapters.phase_chromatic as pc
    import adapters.phase_visual as pv
    import process.video as vid

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(w=W, h=H, lights=[], city=True, seed=2)   # ⚠ перепись мерит
    #   КОНКРЕТНУЮ плотность (RC_W/RC_H) — она и есть её предмет

    # ── обёртки: фронт-энд ⊕ производные слои ────────────────────────────────
    for nm, lb in (("_grey", "серый"), ("_egomotion", "эгодвижение"),
                   # ⊗ `_global_scale` снят 08-05 — зум читается радиальной компонентой поля движения
                   ("_ground_flow", "поток пола"),
                   ("_depth_segments", "сегменты глубины"), ("_segment_objects", "сегментация"),
                   ("_shape_signature", "силуэт"), ("_mask_chroma", "цвет предмета"),
                   ("_object_texture", "фактура"), ("_object_structure", "структура"),
                   ("_looming", "надвигание"), ("_temporal_activity", "активность"),
                   ("_motion_stack", "стопка движения"), ("_block_max", "макс по блоку")):
        wrap(vid, nm, lb)
    wrap(pv, "field", "ВЫБОРКА В ПОЛЕ")
    wrap(pv.RetinalPhaseAdapter, "_prep_raw", "фронт-энд банка", argi=1)
    wrap(pv.RetinalPhaseAdapter, "encode_local", "банк Gabor", argi=1)
    wrap(pc.ChromaticPhaseAdapter, "_opponent", "цветооппонентность", argi=1)

    steer = throttle = 0.0
    for i in range(2):                                   # прогрев — кеши, ленивые импорты
        world.step(0.06, steer=steer, throttle=throttle)
        rt.feed_video_frame(world.render(), depth=None, semantic=world.semantic,
                            nav=float(world.nav_hint()), depth_law=world.depth_law(),
                            skip_recall=True, dt=0.06, thin=False,
                            frame_right=world.render_right())
    CALLS.clear(); INPUTS.clear(); PIXELS.clear(); _KEEP.clear()

    n_thick = 0
    for i in range(TICKS):
        world.step(0.06, steer=steer, throttle=throttle)
        tr = rt.feed_video_frame(world.render(), depth=None, semantic=world.semantic,
                                 nav=float(world.nav_hint()), depth_law=world.depth_law(),
                                 skip_recall=True, dt=0.06, thin=False)
        n_thick += 1
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    print(f"окно {W}×{H} · ТОЛСТЫХ тиков {n_thick}\n")
    print(f"   {'преобразование':<22}{'вызовов':>9}{'РАЗНЫХ':>8}{'вызовов/вход':>14}"
          f"{'Мпикс':>9}   ")
    rows = sorted(CALLS.items(), key=lambda kv: -kv[1])
    tot_calls = 0
    redundant = 0
    for lb, n in rows:
        d = max(1, len(INPUTS[lb]))
        per = n / n_thick
        ratio = n / d
        tot_calls += n
        memo = lb in MEMOISED
        if ratio > 1.35 and not memo:
            redundant += n - d
        flag = ("  · память гасит" if memo and ratio > 1.35 else
                ("  ⚠ ПЕРЕСЧЁТ" if ratio > 1.35 else ""))
        print(f"   {lb:<22}{per:>9.1f}{d / n_thick:>8.1f}{ratio:>14.2f}"
              f"{PIXELS[lb] / n_thick:>9.2f}{flag}")

    print(f"\n   РАЗНЫХ преобразований в органе: {len(rows)}")
    print(f"   ИСПОЛНЕНИЙ на толстый тик: {tot_calls / n_thick:.0f}")
    print(f"   ЛИШНИХ исполнений (повтор над тем же входом, БЕЗ памяти): "
          f"{redundant / n_thick:.0f} ({redundant / max(tot_calls, 1):.0%})")
    _memo_hits = sum(CALLS[l] - len(INPUTS[l]) for l in MEMOISED if l in CALLS) / n_thick
    print(f"   ⊙ ещё {_memo_hits:.0f} повторных вызовов гасят САМОДЕЛЬНЫЕ мемо — это не работа,")
    print("     но это ДВА отдельных места, где можно протухнуть; держатель заменяет их одним")
    dead = [lb for lb in MUST_FIRE if CALLS.get(lb, 0) == 0]
    print("\n" + "=" * 88)
    if dead:
        print(f"⊗⊗⊗ **FAIL** — МОЛЧА УМЕРШИЕ ОРГАНЫ ({len(dead)}): {', '.join(dead)}")
        print("  Ноль вызовов — число, которого быть не может. Работа, которая ПАДАЕТ, быстрая:")
        print("  тик не замедлится, а УСКОРИТСЯ, и все прочие гейты останутся зелёными.")
        print("  ⇒ искать проглоченное исключение (`except`) на пути к этим органам.")
        return 1
    print("⊙ ВСЕ органы, обязанные сработать, сработали — молча умерших нет")
    if redundant / max(tot_calls, 1) > 0.15:
        print("⊙ «Слишком много преобразований» — про ИСПОЛНЕНИЯ, а не про состав: одно и то же")
        print("  считается заново, потому что потребители ходят за СЫРЫМ кадром каждый свой раз.")
        print("  ⇒ Лечится ДЕРЖАТЕЛЕМ (один вход → набор каналов → все читают их), а не удалением.")
    else:
        print("⊙ Пересчёта почти нет — значит «много преобразований» про СОСТАВ органа, и вопрос")
        print("  к каждому: КТО ЕГО ПОТРЕБИТЕЛЬ. Держатель тут не поможет, поможет снятие лишних.")
    return 0


if __name__ == "__main__":
    _code = main()
    # ⚠ Разборка движка MetaDrive/panda3d роняет процесс сегфолтом ПОСЛЕ того, как всё посчитано
    # и напечатано, и код возврата становится 139 — то есть непригоден как сигнал гейта. Выходим
    # мимо неё: приговор уже вынесен, а разбирать мир незачем.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(_code)
