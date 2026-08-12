"""_tracts — ЧЕТЫРЕ ТРАКТА СУБСТРАТА ОДНИМ ОПИСАНИЕМ. Общий харнесс для приборов честности.

⊙ ЗАЧЕМ ОТДЕЛЬНЫМ МОДУЛЕМ. Приборов, которым нужно «прогнать субстрат по всем его путям», уже два
и они спрашивают РАЗНОЕ: `defaulted_probe` — какие `getattr` отдали умолчание, `reach_probe` — какие
строки вообще выполнялись. Вопросы разные, а харнесс один; вторая копия тракта была бы ровно тем
«вторым представлением», которое мы вычищаем в субстрате.

⚠ ЧТО ТРАКТ ЗНАЧИТ ЧЕСТНО:
  · **drive** — тик зрения ⊕ поле ⊕ мотор. Единственный, что гонялся до 08-10;
  · **chat** — язык. Требует ЖИВОГО рта: без него петля ампутирована, и «чисто» значит «не было»;
  · **night** — REM. Требует бандла С ГРАФОМ: `warm_school` греет тело и гиппокамп при НУЛЕ узлов
    графа, и ночь на нём — пустой тракт (проверено 08-10). ⊘ Самый УЗКИЙ из четырёх: 834 строки
    против 5976 у чата и 13588 у езды, и ни одного сторожа сверх чатовых;
  · **tasks** — граф ⊕ оценка ёмкости. Рот не нужен.

⊘ НЕ ПОКРЫТО НИ ОДНИМ: UI-роуты · радио · книга · рука/рисование · слух. Всякий вывод «не сработало
нигде» ограничен этим списком, и приборы обязаны его повторять.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#: ⊙ КОРПУС РЕПЛИК БЕРЁТСЯ ГОТОВЫЙ, а не сочиняется здесь: 26 разных сообщений (самопознание ⊕
#: разговор о жизни) уже стоят в `dialogue_regression`. Сочинить свой значило бы (а) завести второй
#: корпус, который разойдётся с первым, и (б) подогнать материал под ожидаемое число. Импорт чист —
#: в модуле только константы и `main()`.
from dialogue_regression import DIALOGUE  # noqa: E402

TRACTS = ("drive", "chat", "night", "tasks")

#: ⊙⊙⊙⊙ У КАЖДОГО ТРАКТА СВОЯ ЕДИНИЦА ДЛИНЫ, И ЭТО НЕ УДОБСТВО. Бар судится только прогоном, в
#: котором величина успела ВЫЙТИ НА ПОЛКУ; тракт, исполненный одним куском, отдаёт сэмплеру одну
#: точку, а одна точка есть `min == max`. Мерено 08-12: три тракта из четырёх были одноразовы, и
#: потому из 25 сравнений судимо было ДВА.
#:   · чат  — единица КОММИТНУТОЕ СООБЩЕНИЕ. Так сказано самим субстратом: `_chip_n >= 8` («первые
#:     восемь сообщений загружаются молча») и `_form_typ_n < 8` («холодный — принимает любую форму»)
#:     суть пороги ВЫБОРКИ, а не шкалы. Ниже девяти сообщений оба органа спят по построению;
#:   · ночь — единица ЦИКЛ REM, и ЕЁ ДЛИНА НЕ В ЦИКЛАХ. ⊗ Мерено 08-12 и закрыто отрицательно:
#:     1 цикл — 834 строки, 4 цикла — 836. Три лишние ночи дали ДВЕ СТРОКИ, и `scale_probe` на
#:     четырёх циклах судит ровно столько же, сколько на одном (ноль). Пре-регистрировано это было
#:     ДО прогона: ночи шли подряд БЕЗ ДНЯ между, а консолидация переигрывает ПРОЖИТОЕ — второй
#:     ночи нечего консолидировать. ⇒ **длительность ночи покупается ДНЁМ, а не циклом**, и цикл
#:     остаётся один: платить вчетверо за две строки нечестно;
#:   · езда — единица КАДР, и 900 их МАЛО: `_lag_n` (бар 8, счётчик подгонок лага тела) встаёт на 7
#:     к 900 и берёт бар к 2700. Короче — счётчики тела не судятся.
CAP = {"night": 1}          # сколько шагов тракт может дать ОСМЫСЛЕННО, сверх — повтор (мерено)


def length(tract: str, asked: int) -> int:
    """Сколько шагов тракт даст на самом деле. Урезание ОБЪЯВЛЯЕТСЯ — молчаливый клип и есть способ
    получить «величина не сдвинулась» про всё подряд и не узнать, что виноват харнесс."""
    if tract == "chat":
        return min(asked, len(DIALOGUE))
    return min(asked, CAP.get(tract, asked))


def make_runtime(warm: str = ""):
    from api.runtime import Runtime
    return Runtime(data_path=warm, auto_load=True) if warm else Runtime(auto_load=False)


def content(rt) -> tuple:
    """Чем тракт вообще МОЖЕТ быть занят: узлы графа ⊕ снимки гиппокампа. Пустой тракт даёт ноль по
    любой величине, и этот ноль неотличим от здоровья ничем, кроме счётчика содержания."""
    nodes = len(getattr(rt.graph, "nodes", ()) or ())
    pm = len(getattr(getattr(rt, "substrate", None), "phase_memory", ()) or ())
    return nodes, pm


def ready(rt, tract: str) -> tuple[bool, str]:
    """Годен ли рантайм для этого тракта. Возвращает (годен, причина-если-нет).

    ⚠⚠ `_llm_active()` ПРОВЕРЯЕТ, ОБЪЯВЛЕН ЛИ РОТ, А НЕ ОТВЕЧАЕТ ЛИ ОН. Мерено 08-10: при
    `BADDLE_LLM_URL=http://127.0.0.1:9` он возвращает True, и чат честно отрабатывает тракт без
    единого ответа. ⇒ этот гейт ловит НЕОБЪЯВЛЕННЫЙ рот и не ловит МЁРТВЫЙ; «живой рот: True» надо
    читать как «рот назван». Отличить можно только вызовом, а вызов и есть сам тракт."""
    nodes, _pm = content(rt)
    if tract in ("chat", "night") and not rt._llm_active():
        return False, "РОТ НЕ ОБЪЯВЛЕН — тракт ампутирован; поднять `lms load qwen/qwen3-8b`"
    if tract == "night" and nodes < 10:
        return False, f"ГРАФ ПУСТ ({nodes} узлов) — REM нечего консолидировать; подать DF_WARM с графом"
    return True, ""


def run(rt, tract: str, frames: int = 90, seed: int = 0, arm=None, on_tick=None):
    """Прогнать тракт. `arm(True/False)` — включение прибора вокруг САМОГО тракта, чтобы в замер не
    попали постройка мира и загрузка бандла. `on_tick(rt, i)` — СНЯТЬ СОСТОЯНИЕ после каждого шага.

    ⊙⊙ ДВА РОДА ПРИБОРОВ, И МОДУЛЬ ОБЯЗАН НЕСТИ ОБА. `arm` служит тому, кто ставит ловушку ГЛОБАЛЬНО
    и потом читает счётчик (`defaulted_probe`, `reach_probe`): ему важно лишь, чтобы в замер не
    попала постройка мира. `on_tick` служит тому, кто СЭМПЛИРУЕТ — читает величины субстрата кадр за
    кадром (`scale_probe`: прожитый размах). Без него сэмплер вынужден держать СВОЮ копию тракта,
    а копия расходится — ровно это и случилось с `defaulted_probe`, чей харнесс уехал на ДАРОВУЮ
    глубину, пока общий модуль давал заработанную.
    ⚠ Шаг у каждого тракта СВОЙ (кадр · сообщение · цикл REM · операция над задачей), и `on_tick`
    зовётся по нему. Неделима только ночь ВНУТРИ цикла: `run_rem_cycle` есть цельная фаза.
    """
    def _arm(on):
        if arm is not None:
            arm(on)

    def _tick(i):
        if on_tick is not None:
            on_tick(rt, i)

    steps = length(tract, frames)
    if steps != frames:
        print(f"⊙ тракт `{tract}`: {steps} шагов вместо запрошенных {frames} — "
              f"{'корпус реплик кончился' if tract == 'chat' else 'дальше пошёл бы повтор'}")
    if tract == "drive":
        import inspect
        from process.metadrive_world import MetaDriveWorld
        accepts = set(inspect.signature(rt.feed_video_frame).parameters)
        world = MetaDriveWorld(lights=[], city=True, seed=seed, traffic=0.4)
        steer = throttle = 0.0
        for i in range(steps):
            world.step(0.06, steer=steer, throttle=throttle)
            frame = world.render()
            crashed, cspeed, kinds = world.take_hits()
            thin = (i % 3 != 0)
            kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                      depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, g_lat=float(world.g_lat), g_lon=float(world.g_lon),
                      offroad=bool(world.offroad), skip_recall=True, dt=0.06, thin=thin)
            if not thin:
                kw["frame_right"] = world.render_right()
            _arm(True)
            tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
            _arm(False)
            m = tr.get("motor") or {}
            steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
            _tick(i)
        return True
    _arm(True)
    try:
        # ⊙⊙ ШАГ ТРАКТА — ЕДИНИЦА, НА КОТОРОЙ У ВЕЛИЧИНЫ ПОЯВЛЯЕТСЯ РАЗМАХ. Тракт, исполненный
        # ОДНИМ куском, отдаёт сэмплеру одну точку, а одна точка даёт `min == max` ⇒ прибор,
        # меряющий размах, честно отчитается «величина не сдвинулась» про всё подряд. Это тот же
        # вырожденный случай, что и «нет распределения → бар недостижим», только пришедший со
        # стороны харнесса. ⇒ где у тракта есть СВОЙ естественный шаг — дробить по нему.
        if tract == "chat":
            for i, q in enumerate(DIALOGUE[:steps]):
                rt.chat(q, prefer_chat=True, session_id="tracts")
                _tick(i)
        elif tract == "night":
            from process.rem_cycle import run_rem_cycle
            for i in range(steps):
                run_rem_cycle(rt.graph, None, rt.text_encoder, rt.llm_gateway,
                              rt.substrate, rt.loop.state, runtime=rt,
                              skip_emotional=False, skip_nrem=False,
                              health_score=rt._current_pattern_health())
                _tick(i)
        elif tract == "tasks":
            from process.tasks import add_task
            tid = add_task(rt.graph, "проверить проводку задач", category="work",
                           complexity=0.4, base_minutes=30)
            _tick(0)
            rt.task_capacity_check_for_task(tid); _tick(1)
            rt.touch_task(tid); _tick(2)
            rt.complete_task(tid); _tick(3)
        elif tract != "night":
            return False
    finally:
        _arm(False)
    if tract == "night":
        _tick(0)          # ⊙ REM неделим: один цикл — один снимок, размаха тут нет по существу
    return True


def env(prefix: str):
    """Ручки одни на все приборы честности: TRACT · WARM · FRAMES · SEED."""
    return (os.environ.get(f"{prefix}_TRACT", "drive"),
            os.environ.get(f"{prefix}_WARM", ""),
            int(os.environ.get(f"{prefix}_FRAMES", 90)),
            int(os.environ.get(f"{prefix}_SEED", 0)))
