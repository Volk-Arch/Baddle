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
  · **tasks** — граф ⊕ оценка ёмкости. Рот не нужен;
  · **idle** — ЖИЗНЬ МЕЖДУ ВХОДАМИ (`rt.tick`): скаут · idea-pool · wave-search · мост аналогий ·
    рефлексии · вечерний брифинг. До 08-12 его не звал НИ ОДИН тракт, а именно там живут
    `analogy` · `self_goals` · `introspection` · `open_question` · `runtime_affect`. Требует рта:
    почти всё содержание тика — LLM-зажигающие драйвы;
  · **ui** — РОУТЫ Flask через тест-клиент, БЕЗ сервера и без сети. Рантайм подсовывается синглтону
    (`api._core._runtime`), чтобы маршруты говорили с ТЕМ ЖЕ субстратом, который читает сэмплер.
    ⚠ Только GET без параметров и мимо `_UI_FORBIDDEN`: прибор не вправе сносить данные ради покрытия;
  · **day** — ПРОЖИТЬ ДЕНЬ И КОНСОЛИДИРОВАТЬ ЕГО НОЧЬЮ. Не новый материал, а КОМПОЗИЦИЯ трёх выше
    на ОДНОМ рантайме, и следом ночь. Заведён потому, что ночь на статичном бандле выходит на полку
    с первого цикла (834 строки против 836 у четырёх): консолидации нечего переигрывать, когда
    прожитого нет. ⚠ Гейт содержания стоит ПОСЛЕ дня, а не до: если день не нарастил ни снимков,
    ни узлов, ночной ноль значит «день был пуст», а не «консолидация узка».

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

TRACTS = ("drive", "chat", "night", "tasks", "day", "idle", "ui", "book", "hearing")

#: ⊙ КНИГА берётся ЭТАЛОННАЯ, а не сочинённая: `docs/etalon/world_meori.md` уже кормит шесть проб
#: (`analogy_niche` · `causal_chat` · `causal_seed_debug` · …). Свой текст был бы вторым корпусом.
_BOOK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "docs", "etalon", "world_meori.md")

#: ⊗ РОУТЫ, КОТОРЫЕ ТРАКТ НЕ ТРОГАЕТ. Тракт ходит только по GET без параметров — читателям. Но и
#: среди них бывает необратимое, а прибор не вправе сносить чужие данные ради покрытия: цена ошибки
#: тут не «неверное число», а потерянный бандл.
_UI_FORBIDDEN = ("reset", "delete", "clear", "wipe", "shutdown", "stop", "save", "export",
                 "import", "restore", "purge", "forget")
#: ⊙⊙ POST ходит по РАЗРЕШИТЕЛЬНОМУ списку, а не по запретительному, и это не перестраховка: у
#: запретительного ошибка молчалива — новый роут проходит по умолчанию. Здесь наоборот, новый роут
#: по умолчанию НЕ трогается, и цена ошибки — недобранное покрытие, а не испорченные данные.
#: ⊗ Осознанно ВНЕ списка: `/api/config` и `/api/persona` ПИШУТ настройки пользователя ·
#: `polar/*` говорит с железом · `sim/drive/*` поднимает ПОТОК (харнесс детерминирован) ·
#: `voice/*` берёт микрофон и динамик · `radio/upload` грузит файл · `read_aloud` может зазвучать.
#: ⊗⊗ И `/api/book/feed` СНЯТ ОТДЕЛЬНО, хотя тело у него безобидное: внутри он зовёт `rt.save()`,
#: то есть настоящий текст туда ПЕРЕЗАПИСАЛ БЫ бандл. Пустое тело спасает (400 до сохранения), но
#: тракт не вправе оставаться заряженным: следующая сессия подаст настоящий текст ради покрытия и
#: не узнает, что заплатила бандлом. ⊙ Проверено по всем роутам — на диск пишут ровно два POST
#: (`book/feed`, `voice/listen`) и один GET (`sim/drive/field.jpg`, сайдкар в `media/`).
_UI_POST_OK = ("/api/input/live", "/api/sensor/keystroke", "/api/sensor/audio",
               "/api/sensor/image", "/api/sensor/video", "/api/chat",
               "/api/vision/teach", "/api/vision/teach_reading", "/api/vision/learn_alphabet",
               "/api/vision/teach_form", "/api/vision/recognise", "/api/vision/read_word",
               "/api/vision/think_read", "/api/vision/teach_word", "/api/vision/teach_pointing",
               "/api/vision/draw")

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
    if tract in ("chat", "night", "day", "idle") and not rt._llm_active():
        return False, "РОТ НЕ ОБЪЯВЛЕН — тракт ампутирован; поднять `lms load qwen/qwen3-8b`"
    if tract == "night" and nodes < 10:
        return False, f"ГРАФ ПУСТ ({nodes} узлов) — REM нечего консолидировать; подать DF_WARM с графом"
    # ⊙ У ДНЯ пустой граф — НОРМА, а не отказ: день его и наращивает. Гейт содержания у него
    # ПОСЛЕ, внутри `run`, и там он смотрит на ПРИРОСТ, а не на уровень.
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
    if tract == "day":
        # ⊙⊙ ДЕНЬ ЕСТЬ ПОРЯДОК, А НЕ СОДЕРЖАНИЕ. Езда наполняет гиппокамп снимками, чат и задачи —
        # граф узлами; ночь переигрывает ровно это. Своего материала у дня НЕТ и быть не должно:
        # завести его значило бы третий корпус рядом с двумя живыми.
        # ⊙⊙⊙ ДЕНЬ ИДЁТ БЕЗ ПРИБОРА, И ЭТО НЕ ЭКОНОМИЯ. Подсудимый здесь — НОЧЬ: вопрос тракта в
        # том, делает ли консолидация на прожитом больше, чем на статичном бандле (834 строки).
        # Прибор, включённый на весь день, смешал бы ответ с покрытием езды и чата, которое уже
        # меряется их собственными трактами. `arm` для того и заведён — держать замер на ПОДСУДИМОМ.
        before = content(rt)
        for sub in ("drive", "chat", "tasks"):
            run(rt, sub, frames=frames, seed=seed, on_tick=on_tick)
        after = content(rt)
        print(f"⊙ ДЕНЬ ПРОЖИТ: узлов {before[0]} → {after[0]} · снимков {before[1]} → {after[1]}")
        # ⊗⊗⊗⊗ ГЕЙТ НА ПРИРОСТ, И ОН ЗДЕСЬ ГЛАВНЫЙ. Ночь на пустом дне даст тот же ноль, что ночь на
        # статичном бандле, и различить их нечем, кроме этого счётчика. Ноль прироста ⇒ ночной
        # результат читать НЕЛЬЗЯ: он говорит о дне, а не о консолидации.
        if after == before:
            print("⚠⚠ ДЕНЬ НИЧЕГО НЕ НАРАСТИЛ — ночь на нём есть ПУСТОЙ тракт, и её ноль\n"
                  "   значит «нечего было консолидировать», а не «консолидация узка».")
            return False
        return run(rt, "night", frames=frames, seed=seed, arm=arm, on_tick=on_tick)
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
            # ⊙ ПАРА ГЛАЗ КАЖДЫЙ ТИК — ровно то, что подаёт прод (`drive_runner`). Прежде здесь
            # стояло `thin = (i % 3 != 0)` и второй глаз удерживался на двух тиках из трёх: это
            # имело смысл, пока тракту ГОВОРИЛИ `thin`. С 08-26 он решает сам и просит мерить
            # почти всегда — а удержание осталось, и судьи мерили одноглазый тракт.
            kw = dict(semantic=world.semantic, nav=float(world.nav_hint()),
                      depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                      crash_kinds=kinds, frame_right=world.render_right(),
                      offroad=bool(world.offroad), skip_recall=True, dt=0.06)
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
        elif tract == "idle":
            # ⊙⊙ У ТИКА ПОКРЫТИЕ ЖИВЁТ СОДЕРЖАНИЕМ, а не числом шагов: драйвам нужно, НАД ЧЕМ
            # работать. Мерено 08-12 при равных 20 тиках — холодный рантайм 2315 строк, прогретый
            # (149 узлов) 4452, и союз сторожей сдвинулся 249 → 228. ⚠ Отказывать, как ночь, тут
            # нельзя: холодный тик исполняет настоящие пути, он просто БЕДНЕЕ.
            if content(rt)[0] < 10:
                print("⚠ ГРАФ ПУСТ — тик исполнится, но драйвам не над чем работать; "
                      "покрытие будет вдвое беднее. Прогретый бандл: RP_WARM/SC_WARM/DF_WARM")
            for i in range(steps):
                rt.tick(1)
                _tick(i)
        elif tract == "ui":
            # ⊙⊙ РАНТАЙМ ПОДСОВЫВАЕТСЯ ДО ИМПОРТА ПРИЛОЖЕНИЯ. `get_runtime()` — ленивый синглтон;
            # не займи его сейчас, и маршруты построят СВОЙ субстрат, а сэмплер будет читать чужой.
            # Тогда «величина не сдвинулась» означало бы «мы смотрели не туда» — молчаливо.
            import api._core as _core
            _core._runtime = rt
            from api.app import app
            rules = sorted({r.rule for r in app.url_map.iter_rules()
                            if "GET" in (r.methods or ()) and not r.arguments
                            and not any(w in r.rule.lower() for w in _UI_FORBIDDEN)})
            print(f"⊙ роутов под трактом: {len(rules)} (GET без параметров, мимо необратимых)")
            client = app.test_client()
            for i, rule in enumerate(rules[:steps]):
                try:
                    client.get(rule)
                except Exception:
                    pass            # ⊙ упавший роут — тоже пройденный путь; вердикт даёт прибор, не тракт
                _tick(i)
            # ⊙ POST — вход субстрата, и пустое тело тут не халтура: сторожа роутов в основном
            # ПРОВЕРЯЮТ ВХОД, и 400 на пустом теле проходит ровно по ним. Чату даётся настоящая
            # реплика — иначе обёртка роута отсечётся на валидации, не дойдя до `process/chat`.
            posts = sorted({r.rule for r in app.url_map.iter_rules()
                            if "POST" in (r.methods or ()) and not r.arguments
                            and r.rule in _UI_POST_OK})
            print(f"⊙ POST-роутов под трактом: {len(posts)} (разрешительный список)")
            for j, rule in enumerate(posts):
                body = {"message": "привет"} if "chat" in rule else {}
                try:
                    client.post(rule, json=body)
                except Exception:
                    pass
                _tick(len(rules) + j)
        elif tract == "book":
            # ⊙ ДВА ЗВЕНА, И ВТОРОЕ ДО СИХ ПОР ИМЕЛО ОДНУ ДВЕРЬ — POST-роут. `ingest_book` кладёт
            # текст волной, `think_about_reading` превращает ПРОЧИТАННОЕ в мысль тем же входом, что
            # книга. Ни один тракт не звал второе, поэтому «конец тракта чтения» числился недостижимым.
            with open(_BOOK, encoding="utf-8") as fh:
                text = fh.read()
            sent = [s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 20]
            for i in range(steps):
                chunk = ". ".join(sent[i * 20:(i + 1) * 20])
                if not chunk:
                    break
                rt.ingest_book(chunk, source=f"tracts:meori:{i}", max_sentences=20)
                rt.think_about_reading({"text": chunk, "source": f"tracts:meori:{i}"})
                _tick(i)
        elif tract == "hearing":
            # ⊙ МАТЕРИАЛ — ТОТ ЖЕ, ЧТО У `sound_memory_probe`: чистые тоны ⊕ шум на 22050 Гц. Для
            # ПОКРЫТИЯ содержание звука безразлично (тракт исполняет пути, а не судит величину), но
            # тишина гасится гейтом молчания ⇒ ноль подан НАРОЧНО, отдельным шагом: это тоже путь.
            import numpy as _np
            t = _np.linspace(0, 0.3, int(22050 * 0.3), endpoint=False)
            waves = [_np.sin(2 * _np.pi * f * t) for f in (2500.0, 150.0, 440.0)]
            waves.append(_np.random.default_rng(1).normal(0, 1, t.size))
            waves.append(_np.zeros(t.size))
            for i in range(steps):
                w = waves[i % len(waves)]
                rt.feed_audio(w, store_memory=(i % 2 == 0), streaming=(i % 3 == 2))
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
