"""lived_judge_probe — ② СУДЬЯ ВОЖДЕНИЯ ЕСТЬ ПРОЖИТОЕ, и он обязан различать три способа прожить.

⊗ Вычисленный курс на точку впереди построен и снесён 08-31 как чужая математика (`planning/rejected.md`): зелёный по всем чтениям — и не вопрос субстрата. Здесь судья собран ТОЛЬКО из того,
что субстрат прожил сам, и ни одна величина не берётся у геометрии мира:

  неожиданность   `InnerEye.step` — чего поле, перенесённое ходом мира, НЕ объяснило в прямом взгляде
                  кадра — с КАЖДОГО шага мира (обёртка `_world_step`: живьём шаг делает выбор взгляда
                  парво, а скан идёт не на каждом тике); ⊗ по фиксациям — нет: там тонкое необъяснено
                  по построению, и 09-02 это дало ≈ 1 у всех троих
  невязка акта    |объявленный поворот − ход, прочитанный из биения| (рад) — «ждал X, мир сдвинулся Y»;
                  пока тело поворот не объявляет — пусто, и это честно
  темп            ход тела (поток земли, `Body.flow`) в доле проектного
  вестибуляр      |g_lon| · |g_lat| · |yaw_rate| — закон источника, датчик, не арифметика
  боль            удары (hits кольца) в минуту

⚠ ПРЕ-РЕГИСТРАЦИЯ (09-13, после первого прогона трёх условий по 300 с): неожиданность по ВСЕМ кадрам судьёй быть
  не может — субстрат-блуждание бьётся 21 раз в минуту и стоит у стены (темп 0.163), а стоящему миру удивляться нечему:
  0.1535 против 0.1724 у автопилота, «судья не различает». Прибор мерил не ту величину, чем живёт вождение: судья есть
  ТРОЙКА (неожиданность НА ХОДУ · темп · удары в минуту) — автопилот обязан быть не хуже субстрата по всем трём, и руль
  (6) судится тем же: с прайором маршрута темп выше и ударов меньше, чем у блуждания, при неожиданности на ходу не выше.
  `CL_ONLY` принимает список через запятую (`autopilot,substrate`), `CL_CHAIN=1` держит один субстрат на все условия.
⚠ ПРЕ-РЕГИСТРАЦИЯ (09-13, вечер, после цепочки автопилот → субстрат на одном субстрате): и тройка не различила —
  свои чтения субстрата ВРУТ под ударами: таран стены читается потоком как наплыв («ход» — темп 1.115 у субстрата против
  0.424 у автопилота), объяснённое у стены высоко (мир стал больше — и это предсказуемо). Различила только боль: 0.40 против
  21.8 ударов в минуту. ⇒ судья пере-собран: БОЛЬ — ПЕРВЫЙ КАНАЛ (факт мира от хоста); ТЕМП — по позе мира (скорость
  кадра из меты кольца, дар судьи, как и лог позы, — не чтение субстрата); НЕОЖИДАННОСТЬ НА ХОДУ — на шагах, где ХОД
  ЕСТЬ ПО ПОЗЕ МИРА (темп мира > 0.1), а не по собственному чтению темпа, которое у стены наплывает. Автопилот обязан
  быть не хуже субстрата по всем трём в этом порядке; собственный темп тела печатается рядом как чтение органа, без бара.
⚠ (10-03, роадмап 5 закрыт снятием): неожиданность на ходу — и по полосам темпа мира — не различила ни разу (0.390 против
  0.231; 0.411 против 0.310) и кормится каналом самого подсудимого: судья — боль и темп мира. `CL_DUMP=<имя>` (роадмап 3): всё, что парво взял живьём (пара, закон, время мира), пишется записью
  в media/<имя> с истиной позы из лога хоста — тот же судья на записи (`record_judge lived`) переигрывает ровно живые
  кадры; сойдётся с записью захвата — разница живого и записи в такте, не в кадрах.
Три условия на ЖИВОЙ CARLA (порт 2000), по CL_SECONDS секунд каждое, один и тот же субстрат:
  AUTOPILOT   машину ведёт мир (`BADDLE_AUTOPILOT=1` у хоста) — умелый водитель
  SUBSTRATE   свой руль субстрата (сегодня — блуждание Орнштейна-Уленбека)
  STANDING    педаль −1, руль 0 — «тёмная комната»

⚠ ПРЕ-РЕГИСТРАЦИЯ. Судья есть ПАРА (предсказуемо, ехал), и складывать её в одно число нельзя:
  · AUTOPILOT обязан дать неожиданность НИЖЕ, чем SUBSTRATE, при темпе не ниже;
  · STANDING даст самую низкую неожиданность при темпе ≈ 0 — и НЕ должен читаться как лучший.
Если у автопилота неожиданность не ниже, судья не различает прожитое, и строить руль (роадмап 6) на нём нельзя.

ЖИВОЙ ТРАКТ (09-10, роадмап 1) — тот же прибор судит ЗРЕНИЕ БЕЗ РУЛЯ в условии AUTOPILOT. Истина судьи — поза
CARLA (`BADDLE_POSE_LOG` хоста: x, y, курс, гироскоп на каждый тик), тело её не видит. На каждый шаг мира
пишутся время кадра, объявленный поворот, прочитанный поворот, шаг пути, объяснённое, следы объектных
файлов и меток осмотра. Истину судья проверяет сам: на интервале шага поза и гироскоп мира обязаны
согласиться (`TRUTH_AGREE_DEG`); где нет — авария (разрешение проникновения поворачивает кузов без
гироскопа, 09-10: 34 скачка курса за 20 с и расхождение 53°), и шаг с полусекундой вокруг выбрасывается;
доля выброшенного печатается.
⚠ ПРЕ-РЕГИСТРАЦИЯ (09-10, после двух правок живого пути: тело чувствует тонким путём, глаз — только парво;
пара — кадры одного тика):
  ① где тело повернуло (истинная скорость курса ≥ `TURN_DEG_S` на интервале шага): чтение поля против
     позы — медиана меньше фовеи (2.5°; до 09-27, пока «фовей» было три, — края полосы 1.44°); ⊗ невязка |прочитанное − объявленное| судьёй не служит:
     она мала и тогда, когда чтение идёт за неверным приором (до правок: 0.26° при чтении 0.39 поворота);
  ② курс тела против позы: наклон Σ объявленного на Σ истинный по секундным окнам — в пределах ±5%;
  ③ путь тела за минуту против позы — в пределах ±8% (как на записи);
  ④ доля объяснённого НА ХОДУ (> 1 м/с) не ниже 0.67 — стоя поле объясняет почти всё, и среднее по
     прогону росло бы временем у светофора;
  ⑤ объектный файл вещи живёт дольше метки осмотра (медианы жизни в шагах мира; порог жизни — половина,
     `HALF_SATURATED`, тот же, что у органа).
  Мощность: меньше 30 шагов поворота или меньше минуты хода — вердикта нет.
⚠ ПРЕ-РЕГИСТРАЦИЯ (09-11, вечер; Игорь: «мир судьи пусть ждёт, иначе получается меряют разное» — судья оценивает
работу субстрата, а не синхронизацию времени). Мир судьи ЖДЁТ глаз (`FreeRun(world_kw={"waits": True})`: следующий
тик — когда глаз взял прошлый кадр, тело его прочувствовало и узнавание взяло прошлый миг), длительность — в секундах
МИРА; тело отдаёт шагу мира интегралы на времени его кадра (`Body.take(at)`). Переигровка живого сырья 09-11 нашла
двое часов: приор поворота мимо позы на 0.21…0.31° на поворотах, на резком (≥ 20°/с) поле шло за ним, путь 0.64…0.79.
  ⓪ одни часы: время, съеденное шагом, равно интервалу кадров глаза до 1 мс в ≥ 99% шагов — «тот же миг», да или
     нет. Каналы, съеденные шагом, против позы на тех же кадрах печатаются БЕЗ бара (Игорь 09-11: у человека
     собственное движение — вектор, а не точные цифры; градусы — прибор, не гейт; остаток там — правило правой
     точки гироскопа, 0.085° против 0.037° у трапеции, и за ним не гонимся);
  печатается, не судится: длины шагов мира (ждём 0.05 с почти всюду) · путь по скорости поворота (резкий ждём
  ≥ 0.85).
⚠ ПРЕ-РЕГИСТРАЦИЯ (09-12; Игорь: «зачем все эти градусы, ошибка пути в 8%… человек этого всего не считает»;
`docs/eye.md` §13 — отношение сокращает масштаб оценщика пары, абсолют несёт его целиком: пара читает диспаритет
масштабом 0.86, мерено 08-28). ③ меряет не метры, а ОДНОРОДНОСТЬ масштаба — неоднородный кривит карту (прямая длиннее
поворота), ровный её лишь растягивает, и всякое отношение, которым живёт потребитель, его сокращает:
  ③ путь тела к позе по полосам истинной скорости поворота (0…2 · 2…5 · 5…10 · 10…20 · 20…30 · 30+°/с) и скорости
     хода (3…6 · 6…9 · 9…12 · 12+ м/с), в полосе ≥ 100 шагов, — в пределах ±8% от уровня всего хода (> 3 м/с); нужно
     ≥ 3 полос поворота и ≥ 2 полос скорости. Уровень и путь за минуту печатаются без бара.
  Полосы поворота двух последних дампов видены 09-11 (20616 — медиана хода, 24448 — ландшафт), полосы скорости — нет.
  Ждём: 20616 — FAIL (10…20 и 20+°/с выше уровня на 9…21%); 24448 — PASS по поворотам, по скорости неизвестно.
  Итог переигровки (09-12): 20616 FAIL (поворот 0.93 · 0.96 · 1.08 · 1.09 · 1.18 · 1.22 уровня 1.043), 24448 PASS
  (поворот 1.02 · 0.99 · 0.96 · 0.97, скорость 1.07 · 0.99 уровня 1.080).
⚠ ПРЕ-РЕГИСТРАЦИЯ (09-12, роадмап 3 — замыкание петли живьём). Хост ведёт машину КРУГОМ (`BADDLE_ROUTE`: Traffic
Manager берёт один и тот же поворот на каждом перекрёстке — квартал, 383…391 м круг, мерено 09-12); круги считает
судья по позе — возврат к старту ближе 8 м при курсе в 30°, пройдя ≥ 100 м и отойдя от него на 50 м:
  ⑥ петля: мест, встреченных на ≥ 2 кругах, ≥ 4 (тот же бар, что у `place_name_probe` на записи) · каждый круг после
     первого роет не больше трети ям первого — второго слоя ям нет. Печатаются без бара: невязка возврата тела к своей
     точке старта на каждом круге (м и доля круга: ровный масштаб петлю не размыкает, размыкает её курс) и путь круга
     к уровню хода. Без кругов ⑥ не судится.
  ⑦ что впереди (09-13, роадмап 4): на входе в яму орган называет следующую (`PlaceFloor.ahead`); на кругах после
     первого названная совпадает с той, куда тело вошло следом, чаще 0.3 и втрое чаще случая (одна из прожитых ям);
     молчание — промах. Меньше 5 входов — не судится. Бар перенесён из `ahead_probe` до прогона.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lived_judge_probe.py
     CL_SECONDS — длительность условия в секундах МИРА (75) · CL_WALL_CAP — страховка стенкой · CL_PORT — порт CARLA (2000)
     CL_ONLY=autopilot|substrate|standing — одно условие · живой тракт: CL_ONLY=autopilot CL_SECONDS=300
     (автопилоту нужны повороты)
"""
import os
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

SECONDS = float(os.environ.get("CL_SECONDS", 75))          # секунды МИРА — мир судьи ждёт глаз
WALL_CAP_S = float(os.environ.get("CL_WALL_CAP", 12.0 * SECONDS + 300.0))   # страховка стенкой от застрявшего мира
#: РАЗГОВОР НА ХОДУ (`CL_TALK=1`, роадмап VI · 61 текстом, 45): на своей ноге рот говорит с тем же субстратом, что ведёт тело
TALK = ("привет! ты сейчас едешь?", "что ты видишь впереди?", "тебе сейчас трудно ехать?", "где ты сейчас?",
        "о чём мы с тобой говорили?")
PORT = int(os.environ.get("CL_PORT", 2000))
ONLY = os.environ.get("CL_ONLY")
DUMP = os.environ.get("CL_DUMP")             # роадмап 3: имя записи, куда лечь тому, что парво взял живьём
WARM = os.environ.get("CL_WARM")             # роадмап 6: связка после круга автопилота — карта строится раз, руль пробуется коротко
SPAWN = int(os.environ["CL_SPAWN"]) if os.environ.get("CL_SPAWN") else None   # роадмап 5: точка старта — второй маршрут (без неё хост берёт самую длинную полосу до перекрёстка)
SAVE = os.environ.get("CL_SAVE")             # …и куда её сохранить после условия «автопилот»
TURN_DEG_S = 5.0        # «тело повернуло»: истинная скорость курса на интервале шага (объявлено до прогона 1)
TRUTH_AGREE_DEG = 0.5   # поза и гироскоп мира согласны на интервале шага (чисто: 0.03°, p90 0.11°); дальше — авария


def record_steps(rt, sim) -> list:
    """СЫРЬЁ ЖИВОГО ТРАКТА НА КАЖДЫЙ ШАГ МИРА — обёртки мига глаза, один прибор на живой мир и на запись (09-12, `record_judge
    lived`): шаг мира (`Vision.world_step`: свой ход головы, видимые клетки) → память мига (`ThingFloor.moment`: тело шагнуло,
    файлы поехали, путь лёг) → метки взгляда (`Marks.carry`: до и после). `sim` — время кадра, который несёт шаг (живьём —
    время пары, на записи — время кадра записи). На шаг: время кадра · поворот, съеденный шагом у каналов тела ·
    прочитанный поворот · шаг пути · объяснённое · следы объектных файлов · метки осмотра до и после · время, съеденное
    шагом · место (⑥) · остаток по кольцам · набегание · поток земли."""
    steps: list = []
    held: dict = {}                         # метки осмотра по id: ссылка держит id уникальным
    # яма прошлого шага — вход в новую есть вопрос органу (⑦) · шея прошлого шага · свой ход и видимое шага · строка шага
    last = {"cur": None, "neck": None, "own": None, "seen": None, "row": None}
    _ws, _moment, _carry = rt.vision.world_step, rt.thing.moment, rt.gaze.marks.carry

    def world_step(sight, own, *a, **kw):
        last["own"], last["seen"] = own, sight.seen
        return _ws(sight, own, *a, **kw)

    def moment(*a, **kw):
        own, w = last["own"], rt.vision.world
        took = own["took"]                                       # поворот и время, съеденные шагом (`Head.feel`)
        y0 = float(took[0])
        # поле стоит в системе ГОЛОВЫ: его поворот за шаг есть поворот тела ⊕ поворот шеи. Судья ① сверяет чтение с
        #   позой ТЕЛА — поворот шеи за шаг (её проприоцепция, тем же, чем орган сам строит приор) из чтения вычтен
        #   (⊗ 09-20: без этого ① показывал 2.27° на теле с шеей — скорость головы, а не промах поля)
        neck = own["neck"]
        dneck = 0.0 if neck is None or last["neck"] is None else float(neck) - last["neck"]
        last["neck"] = None if neck is None else float(neck)
        t_eat = float(took[2])                                   # время, съеденное шагом
        t = rt.thing._things
        body = rt.body
        # ⊙ МЕСТО НА ЭТОМ ШАГЕ (09-12, ⑥): сколько ям, в которой тело, узнана ли, где тело по своей одометрии — пишет их
        #   узнавание, шаг мира лишь снимает
        pf = rt.place._places
        place = None
        if pf is not None:
            cur = rt.place._place_cur
            # ⊙ ЧТО ВПЕРЕДИ (09-13, роадмап 4, ⑦): на входе в яму орган называет следующую — тот же `ahead` (шаг по
            #   `W_asym` между узлами мест), что ждёт взгляд; спрошено раз на вход, судится против ямы, в которую тело вошло
            #   следом. ⊗ `ahead_probe` на грубом захвате маршрута (5 к/с, 2 ямы на круг) не задавал ни одного вопроса —
            #   грань ям есть грань живого мира, и вопрос живёт у его судьи.
            ahead = None
            if cur is not None and cur != last["cur"]:
                a_ = rt.place.ahead()["view"]
                ahead = int(a_[1:]) if a_ else None
            last["cur"] = cur
            place = (int(pf.n_wells), cur, bool(rt.place._place_known),
                     float(body.x), float(body.y), float(body.heading), ahead)
        # ⊙ ОСТАТОК ПО КОЛЬЦАМ (09-14, роадмап 2 — прибор без бара): объяснено по полосам самой сетчатки — фовея ·
        #   окрестность · периферия, долей телесного угла, как ④; куда уходит периферия, среднее по клеткам не говорит
        fld = rt.vision.field()
        rings = None
        if fld.unexplained is not None and not w["suppressed"]:   # магно молчало (саккада) — остатка не мерили
            from vision.eye import _BAND_EDGES as _BE
            _a = fld._area[:, None] * np.asarray(last["seen"], dtype=bool)
            _m = np.asarray(fld.unexplained, dtype=float)
            rings = tuple(float(1.0 - (_m[lo:hi] * _a[lo:hi]).sum() / max(float(_a[lo:hi].sum()), 1e-12))
                          for lo, hi in ((_BE[0], _BE[1]), (_BE[1], _BE[2]), (_BE[2], _BE[3])))
        # ⊙ набегание стоящего на своём ходу и поток земли (09-28, прибор без бара): как часто и как быстро что-то стоящее
        #   набегает, и поток земли против хода позы
        r = rt.path.reading
        _loom = float("nan") if r is None or r["loom"] is None else float(r["loom"])
        _ground = float(body.flow)
        # путь тела за шаг — его поток земли × время шага, высот глаза; метры знает прибор (высота глаза закона источника)
        _law = rt.law
        _eh = float(_law["eye_h"]) if _law and "eye_h" in _law else float("nan")
        _moved = float(body.flow) * t_eat * _eh if body.flow == body.flow else 0.0
        # поворот, прочитанный полем: на шаге, где магно молчало, не читан (поворот мира там — объявленный телом)
        last["row"] = [float(sim()), y0, float("nan") if w["suppressed"] else -float(w["shift"][0]) - dneck,
                       _moved, float(w["explained"]), None if t is None else (t.trace.copy(), t.lived.copy()),
                       None, None, t_eat, place, rings, _loom, _ground]
        return _moment(*a, **kw)

    def carry(*a, **kw):
        # ⊙ метки осмотра ДО шага: всякая, что положил скан, лежит здесь хотя бы шаг — иначе истаявшая за первый же шаг не
        #   попала бы ни в один снимок и жизнь меток читалась бы длиннее, чем есть
        before = list(rt.gaze.marks.acts)
        out = _carry(*a, **kw)
        row = last["row"]
        if row is not None:
            acts = rt.gaze.marks.acts
            for m in before + acts:
                held.setdefault(id(m), m)
            row[6], row[7] = [id(m) for m in before], [(id(m), float(m[2])) for m in acts]
            steps.append(tuple(row))
            last["row"] = None
        return out
    rt.vision.world_step, rt.thing.moment, rt.gaze.marks.carry = world_step, moment, carry
    return steps


def motor_read(rt, law) -> tuple:
    """Что прочли звенья тонкого такта — прибор снаружи, по выходам органов: (why — free: глаз читает · blind — нет ·
    no_body — тела нет; путь, как его прочли звенья: набегание 1/с, курс рад, дуга цепи 1/высота глаза, газ, тормоз, открыто —
    или None)."""
    if law is None:
        return "no_body", None
    r = rt.path.reading

    def v(key, nd):
        return None if r is None or r[key] is None else round(float(r[key]), nd)
    ask, pedal = rt.acts._ask, rt.acts.pedal
    return ("blind" if v("loom", 3) is None else "free",
            None if r is None else (v("loom", 3), v("way", 4), None if ask is None else round(ask, 4),
                                    round(max(0.0, pedal), 2), round(max(0.0, -pedal), 2), v("open", 2)))


class PlaceDiag(list):
    """Строки диагноза стартов ⊕ истина видов; класс на уровне модуля — сырьё судьи пишется pickle."""
    true_pose: dict = {}


def record_places(rt, truth, seed=None) -> list:
    """ДИАГНОЗ КАЖДОГО СТАРТА МЕСТА (09-14, роадмап 3 — прибор без бара): почему круг не замыкается. На старте места
    (первый объяснённый кадр после события) снимается то, чем решает орган — живые ямы и ответ чтения (позы у места нет с
    10-05), — и ИСТИНА судьи: ближайшая яма, у которой есть вид с
    ПРЕЖНЕГО круга в 3 м и 30° от позы мира сейчас (виды помнят, где их рыли, — здесь по позе судьи, не по одометрии).
    `truth()` → (x, y, курс°, круг) кадра, который читается. Судит `report_places`: старт — попадание · прежнее (истинная
    яма — только что кончившееся место: тело ещё в нём после события мира) · отказ (прежняя есть, а чтение сказало
    «никто») · чужая яма · новое место (прежних кругов рядом нет). `seed` — истина видов загруженной
    карты (индекс вида → поза), снятая тем же диагнозом на круге, где их рыли: связка хранит виды по порядку."""
    diag = PlaceDiag()
    true_pose: dict = dict(seed or {})       # индекс вида → (x, y, курс, круг) по истине судьи
    _pm = rt.place.moment

    def place_moment(f, walked, event, plan):
        pf = rt.place._places_core()
        tx, ty, tyaw, lap = truth()
        before = None
        starts = rt.place._place_cur is None and not event > 0.0
        if starts and walked is not None and pf.lived.size and f.size and np.any(f):
            before = (rt.place._place_prev, {int(w) for w in pf.alive()})
        n0 = pf.n
        # ⊙ ПЛАН (09-16): что мысль держала впереди В МИГ ВХОДА — путь боя, толкнутого прошлым местом (место → место)
        plan_before = list(plan)
        out = _pm(f, walked, event, plan)
        for k in range(n0, pf.n):
            true_pose[k] = (tx, ty, tyaw, int(lap))
        if before is not None and rt.place._place_cur is not None:      # старт — решение органа (узнал или вырыл); чтения перехода стартами не считаются
            prev, alive = before
            res = rt.place._place_cur
            best, bd = None, float("inf")
            well = pf.well[:n0]
            for w in alive:
                for tp in (true_pose.get(int(k)) for k in np.flatnonzero(well == w)):
                    if tp is None or tp[3] >= int(lap):
                        continue
                    dd = float(np.hypot(tp[0] - tx, tp[1] - ty))
                    if dd < bd and abs((tp[2] - tyaw + 180.0) % 360.0 - 180.0) < 30.0:
                        best, bd = int(w), dd
            diag.append({"lap": int(lap),
                         "n_alive": len(alive), "res": None if res is None else int(res), "known": bool(rt.place._place_known),
                         "true": best, "true_d": bd,
                         "prev": prev, "new": res is not None and int(res) not in alive, "plan": plan_before})
        return out
    rt.place.moment = place_moment
    diag.true_pose = true_pose                # истина видов — сеять диагнозу загруженной карты
    return diag


def report_places(diag: list) -> dict:
    """Старты мест по кругам: попадание · прежнее · отказ · чужая · новое. Без бара — прибор к ⑥; отдаёт
    классы по кругам — судьи считают от них, а не вторым классификатором."""
    if not diag:
        print("   старты мест: нет записей — диагноз не снят")
        return {}
    laps = sorted({d["lap"] for d in diag})
    print("   старты мест (истина — яма прежних кругов в 3 м и 30°): круг → попадание · прежнее · отказ · чужая · новое")
    out = {}
    for lap in laps:
        rows = [d for d in diag if d["lap"] == lap]
        cls = {"hit": 0, "same": 0, "refused": 0, "wrong": 0, "new": 0}
        for d in rows:
            if d["true"] is None or d["true_d"] > 3.0:
                cls["new"] += 1
            elif d["res"] == d["true"]:
                cls["hit"] += 1
            elif d["true"] == d["prev"]:
                cls["same"] += 1               # тело ещё в кончившемся месте: кандидатом оно не бывает (правило органа)
            elif d["new"] or d["res"] is None:
                cls["refused"] += 1
            else:
                cls["wrong"] += 1
        old = sum(cls.values()) - cls["new"]
        # ⊙ ПЛАН (09-16, прибор без бара; ждём: на кругах после первого называет вошедшее не реже ⑦ — первый шаг тот же)
        had = sum(1 for d in rows if d.get("plan"))
        named = sum(1 for d in rows if d["res"] is not None and f"место:p{d['res']}" in (d.get("plan") or []))
        first = sum(1 for d in rows if d["res"] is not None and (d.get("plan") or [None])[0] == f"место:p{d['res']}")
        print(f"      круг {lap}: стартов {len(rows)} · прежних рядом {old} → попадание {cls['hit']} · прежнее {cls['same']} "
              f"· отказ {cls['refused']} · чужая {cls['wrong']} · новое {cls['new']}")
        print(f"         план мысли в миг входа: держал места {had}/{len(rows)} · назвал вошедшее {named} · первым {first}")
        out[int(lap)] = cls
    return out


class _Dump:
    """ЧТО ПАРВО ВЗЯЛ ЖИВЬЁМ — записью того же вида, что захват (`carla_live_capture`): frames · frames_right · poses
    (`POSE_COLS`; истина x·y·yaw — из лога позы хоста по времени мира кадра, круг — тем же правилом возврата к старту,
    скорость — темп мира из меты, тело — из закона кадра) · times · optics (поле глаза · разворот глаз наружу — закон кадра).
    Пишется в память диска сразу (memmap), режется по числу взятых кадров в конце."""

    def __init__(self, name: str, seconds: float):
        import numpy as _np
        self.name, self.cap, self.k = str(name), int(seconds * 20.0) + 400, 0
        self.dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", self.name)
        self.tmp = os.path.join(self.dir, ".tmp")
        os.makedirs(self.tmp, exist_ok=True)
        self.frames = self.rights = None
        self.optics = None                                           # оптика пары (`optics.npy`)
        self.half = None                                             # полуширина кузова, м (`body.npy`)
        self.law = _np.zeros((self.cap, 10))         # t · g_lat · g_lon · yaw_rate · тангаж · крен позы (град.) · eye_h · steer · throttle · neck

    def take(self, frame, right, law: dict, pose) -> None:
        """`pose` — поза кузова этого кадра (тангаж, крен, град.) и чем вели (руль, педаль) из мета кольца: истина мира судье,
        в законе органа её нет."""
        import numpy as _np
        if self.k >= self.cap:
            return
        # запись — светом дома (RGB), как у захвата: кольцо везёт кадр движка как есть (`law["planes"]`)
        rgb = [law["planes"].index(c) for c in "RGB"]
        f, right = _np.asarray(frame)[..., rgb], _np.asarray(right)[..., rgb]
        if self.frames is None:
            shape = (self.cap,) + tuple(f.shape)
            self.frames = _np.lib.format.open_memmap(os.path.join(self.tmp, "frames.npy"), mode="w+", dtype=_np.uint8, shape=shape)
            self.rights = _np.lib.format.open_memmap(os.path.join(self.tmp, "frames_right.npy"), mode="w+", dtype=_np.uint8, shape=shape)
            # оптика пары — закон записи, как у захвата ⊕ сдвиг чувств к кадру: хост кладёт к кадру чувства его тика — 0
            self.optics = (float(law["fov_deg"]), float(law["toe"]), 0.0)
            self.half = float(law["half"]) if "half" in law else None
        self.frames[self.k] = f.astype(_np.uint8)
        self.rights[self.k] = _np.asarray(right).astype(_np.uint8)
        self.law[self.k] = (float(law["t"]), float(law["g_lat"]), float(law["g_lon"]), float(law["yaw_rate"]),
                            float(pose[0]), float(pose[1]), float(law["eye_h"]),
                            float(pose[2]), float(pose[3]),                  # чем вели — мета кольца
                            float(law["neck"]) if "neck" in law else 0.0)
        self.k += 1

    def finish(self, pose_log: str, world_pace_at) -> None:
        import math
        import shutil
        import numpy as _np
        from world.carla_host import V_DESIGN_MS
        from world.record import POSE_COLS, POSE_N
        k = self.k
        if k == 0 or self.frames is None or not os.path.exists(pose_log):
            print(f"   [dump {self.name}] нечего писать: кадров {k}, лог позы {'есть' if os.path.exists(pose_log) else 'нет'}")
            return
        pl = _np.loadtxt(pose_log, delimiter=",", ndmin=2)                 # ctr · sim · x · y · yaw · ay · gz
        order = _np.argsort(pl[:, 1])
        pt, px, py, pyaw = pl[order, 1], pl[order, 2], pl[order, 3], pl[order, 4]
        law = self.law[:k]
        j = _np.clip(_np.searchsorted(pt, law[:, 0]), 1, len(pt) - 1)
        j = _np.where(_np.abs(pt[j - 1] - law[:, 0]) < _np.abs(pt[j] - law[:, 0]), j - 1, j)
        miss = float(_np.abs(pt[j] - law[:, 0]).max())
        LAP_R, LAP_AWAY, LAP_MIN_M = 8.0, 50.0, 100.0                     # правило круга захвата
        poses = _np.zeros((k, POSE_N + 1))
        lap, far, start, s_at, travelled, prev = 0, False, None, 0.0, 0.0, None
        for i in range(k):
            x, y, yaw = float(px[j[i]]), float(py[j[i]]), float(pyaw[j[i]])
            if prev is not None:
                travelled += math.hypot(x - prev[0], y - prev[1])
            prev = (x, y)
            if start is None and travelled > 5.0:
                start, s_at = (x, y, yaw), travelled
            if start is not None:
                d = math.hypot(x - start[0], y - start[1])
                far = far or d > LAP_AWAY
                if (far and d < LAP_R and abs((yaw - start[2] + 180.0) % 360.0 - 180.0) < 30.0
                        and travelled - s_at > LAP_MIN_M):
                    lap, s_at, far = lap + 1, travelled, False
            pace = world_pace_at(float(law[i, 0]))
            speed = (pace if _np.isfinite(pace) else 0.0) * V_DESIGN_MS              # темп мира → м/с (проектная скорость)
            poses[i] = (x, y, yaw, lap, speed, law[i, 4], law[i, 5], law[i, 6],
                        law[i, 7], law[i, 8], law[i, 1], law[i, 2], law[i, 3], law[i, 9])   # ⊕ шея — столбец за раскладкой
        assert tuple(POSE_COLS[-3:]) == ("g_lat", "g_lon", "yaw_rate"), POSE_COLS
        for name, arr in (("frames", self.frames), ("frames_right", self.rights)):
            dst = _np.lib.format.open_memmap(os.path.join(self.dir, name + ".npy"), mode="w+", dtype=arr.dtype,
                                             shape=(k,) + arr.shape[1:])
            for s in range(0, k, 64):
                dst[s:s + 64] = arr[s:min(s + 64, k)]
            dst.flush()
            del dst
        _np.save(os.path.join(self.dir, "optics.npy"), _np.asarray(self.optics, dtype=float))
        if self.half is not None:
            _np.save(os.path.join(self.dir, "body.npy"), _np.asarray((self.half,), dtype=float))
        _np.save(os.path.join(self.dir, "poses.npy"), poses)
        _np.save(os.path.join(self.dir, "times.npy"), law[:, 0].copy())
        # черновые memmap держат файлы открытыми, пока жив хоть один их массив (на Windows `rmtree` молча оставлял
        #   25 ГБ черновика на прогон — 09-17): закрыть отображения явно, потом сносить папку
        import gc
        mms = [a._mmap for a in (self.frames, self.rights)]
        del arr, self.frames, self.rights
        self.frames = self.rights = None
        gc.collect()
        for mm in mms:
            try:
                mm.close()
            except BufferError as e:            # отображение ещё кем-то держится — черновик останется, и это видно ниже
                print(f"   [dump {self.name}] отображение не закрылось: {e}")
        shutil.rmtree(self.tmp, ignore_errors=True)
        if os.path.isdir(self.tmp) and os.listdir(self.tmp):
            print(f"   [dump {self.name}] ⚠ черновик не снят: {self.tmp}")
        dts = _np.diff(law[:, 0])
        print(f"   [dump {self.name}] {k} кадров, взятых парво · кругов {lap} · {travelled:.0f} м · шаг мира медиана "
              f"{_np.median(dts):.4f} с (макс {dts.max():.3f}) · поза к кадру не хуже {miss:.3f} с → media/{self.name}")


def _wait_carla(port: int, seconds: float = 240.0) -> None:
    """Сервер CARLA умирает между условиями (после сноса мира) — снаружи его поднимает сторож; здесь ждём, пока порт
    ответит, иначе второе условие цепочки падало «CARLA НЕ ОТВЕЧАЕТ» и та же субстрат-память пропадала даром."""
    import socket
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=2.0):
                time.sleep(3.0)                       # порт открыт — дать серверу дожить до готовности
                return
        except OSError:
            time.sleep(5.0)
    raise RuntimeError(f"CARLA не ответила на порту {port} за {seconds:.0f} с")


def live(condition: str, rt=None) -> dict:
    import tempfile
    _wait_carla(PORT)
    from house.runtime import Runtime
    from world.drive_ring import S_POSE_PITCH, S_POSE_ROLL, S_SIM_TIME, S_SPEED, S_STEER, S_THROTTLE
    from world.carla_host import V_DESIGN_H
    from world.sources import FreeRun
    pose_log = None
    if condition == "autopilot":
        os.environ["BADDLE_AUTOPILOT"] = "1"
        # ⊙ живой тракт: истина судьи — поза CARLA; её пишет хост, тело её не видит
        pose_log = os.path.join(tempfile.gettempdir(), f"baddle_lived_pose_{os.getpid()}.csv")
        os.environ["BADDLE_POSE_LOG"] = pose_log
    else:
        os.environ.pop("BADDLE_AUTOPILOT", None)
        os.environ.pop("BADDLE_POSE_LOG", None)
        if condition == "substrate":
            # поза мира своей ноги — рассказу прогона и судье элементарных реакций (на дороге ли); с `CL_DUMP` нога пишется и записью
            #   (`<имя>_own`): чем тело ударилось, видно только по кадрам перед ударом. Судьёй зрения эта нога не судится
            #   (истина судьи — путь хорошего водителя)
            pose_log = os.path.join(tempfile.gettempdir(), f"baddle_lived_pose_{os.getpid()}_own.csv")
            os.environ["BADDLE_POSE_LOG"] = pose_log
    # ситуация ступени 51: своя нога стартует носом к стене (`CL_NOSE` — градусы от оси полосы); учитель — как всегда
    if condition == "substrate" and os.environ.get("CL_NOSE"):
        os.environ["BADDLE_SPAWN_YAW"] = os.environ["CL_NOSE"]
    else:
        os.environ.pop("BADDLE_SPAWN_YAW", None)
    # ситуация ступени 52: на своей ноге в наученной полосе стоит машина (`CL_OBSTACLE` = «метров вперёд:метров вправо»)
    if condition == "substrate" and os.environ.get("CL_OBSTACLE"):
        os.environ["BADDLE_OBSTACLE"] = os.environ["CL_OBSTACLE"]
    else:
        os.environ.pop("BADDLE_OBSTACLE", None)
    # судья элементарных реакций: другие на дороге (`CL_TRAFFIC` = сколько живых машин; `carla_host`: `BADDLE_TRAFFIC`)
    if os.environ.get("CL_TRAFFIC"):
        os.environ["BADDLE_TRAFFIC"] = os.environ["CL_TRAFFIC"]
    else:
        os.environ.pop("BADDLE_TRAFFIC", None)
    # ⊙ КРУГ (09-12, ⑥): `CL_ROUTE` — поворот на каждом перекрёстке (`carla_host`: `BADDLE_ROUTE`); без него автопилот блуждает
    if condition == "autopilot" and os.environ.get("CL_ROUTE"):
        os.environ["BADDLE_ROUTE"] = os.environ["CL_ROUTE"]
    else:
        os.environ.pop("BADDLE_ROUTE", None)
    rt = rt if rt is not None else Runtime(auto_load=False)
    # обёртки этого условия снимаются в его конце: на одном рантайме (CL_CHAIN) следующее условие ставило свои ПОВЕРХ
    #   прежних, и кадры второй ноги текли в уже закрытую запись первой (её черновик `.tmp` рос заново на 25 ГБ — 09-17)
    _unwrapped = (rt.feed_video_frame, rt.vision.world_step, rt.thing.moment, rt.gaze.marks.carry, rt.sleep)
    # ⊙ 09-15: часы субстрата держит мир — тонкий путь отдаёт полю веры время мира каждого кадра (`FreeRun._loop` → `live`);
    #   ⊗ прежде рядом с часами мира судьи, который ждёт глаз, шёл поток такта стенки
    rec = {"surprise": [], "explained": [], "act_res": [], "g_lon": [], "g_lat": [], "step_pace": [],
           "world_pace": [], "step_world_pace": [],
           "yaw": [], "hits": 0, "ticks": 0, "thick": 0, "t0": None, "steps": [], "why": {}, "motor_trace": [],
           "kinds": [], "story": [], "tact": [], "nights": 0, "g_vert": [], "eye_h": []}
    # ⊙ ТАКТ (роадмап III · 6): чего стоит тик тела и взгляд в стенке и сколько ночей пришло, пока тело жило мир — снаружи, обёрткой
    _sleep = rt.sleep

    def _counted_night():
        rec["nights"] += 1
        return _sleep()
    rt.sleep = _counted_night
    dump = (_Dump(DUMP if condition == "autopilot" else DUMP + "_own", SECONDS)
            if (DUMP and pose_log is not None) else None)                       # что взял парво — записью (3)
    tl = threading.local()                  # время кадра, который несёт этот поток
    # ⊙ ТЕМП МИРА — по позе мира (09-13): скорость кадра из меты кольца, тем же даром судьи, что и лог позы; собственное
    #   чтение темпа субстратом у стены наплывает (таран читается ходом), и судить им нельзя. (время кадра, темп мира)
    world_v: list = []

    def world_pace_at(t_frame: float) -> float:
        """Темп мира на кадре времени `t_frame` — последний известный не позже него (доля проектной скорости)."""
        import bisect
        if not world_v or not np.isfinite(t_frame):
            return float("nan")
        i = bisect.bisect_right(world_v, (t_frame, float("inf"))) - 1
        return float(world_v[i][1]) if i >= 0 else float("nan")
    if pose_log is not None:
        rec["steps"] = record_steps(rt, lambda: getattr(tl, "sim", float("nan")))

    _ws = rt.vision.world_step
    from world.carla_host import V_DESIGN_MS                     # проектный ход — единица судьи

    def world_step(sight, own, *a, **kw):
        out = _ws(sight, own, *a, **kw)
        w, at, body = out[0], own["when"], rt.body
        # шаг, где магно молчало (саккада), неожиданности не мерил
        rec["surprise"].append(float("nan") if w["suppressed"] else float(w["surprise"]))
        # чтение органа — темп тела: поток земли в доле проектного хода (метры и проектный ход знает прибор)
        _law = rt.law
        rec["step_pace"].append(float(body.flow) * float(_law["eye_h"]) / V_DESIGN_MS   # проектный ход знает прибор
                                if _law and body.flow == body.flow else float("nan"))
        rec["step_world_pace"].append(world_pace_at(float(at) if at is not None                       # ход по позе мира
                                                    else float(getattr(tl, "sim", float("nan")))))
        rec["explained"].append(float(w["explained"]))
        # сколько лестница поля дочитала сверх объявленного телом поворота головы — прибор судьи, не чтение органа
        _turn = own["turn"]
        if not w["suppressed"]:
            rec["act_res"].append(float(np.hypot(w["shift"][0] + _turn[0], w["shift"][1] + _turn[1])))
        rec["thick"] += 1
        return out
    rt.vision.world_step = world_step

    _fvfr = rt.feed_video_frame

    def feed_video_frame(*a, **kw):
        if dump is not None and kw.get("parvo") and kw.get("frame_right") is not None:
            dump.take(a[0], kw["frame_right"], kw["depth_law"], (float(tl.meta[S_POSE_PITCH]), float(tl.meta[S_POSE_ROLL]),
                                                                 float(tl.meta[S_STEER]), float(tl.meta[S_THROTTLE])))
        _t = time.perf_counter()
        tr = _fvfr(*a, **kw)
        rec["tact"].append((bool(kw.get("parvo")), time.perf_counter() - _t))
        if rec["t0"] is None:
            rec["t0"] = time.time()
        rec["ticks"] += 1
        rec["hits"] += int(bool(kw.get("touch")))
        law = kw.get("depth_law") or {}
        rec["g_lon"].append(abs(float(law.get("g_lon", 0.0))))
        rec["g_lat"].append(abs(float(law.get("g_lat", 0.0))))
        rec["yaw"].append(abs(float(law.get("yaw_rate", 0.0))))
        if "g_vert" in law:                                                       # P0c: вертикаль отолита ⊕ высота глаза
            rec["g_vert"].append((float(getattr(tl, "sim", float("nan"))), float(law["g_vert"]), float(law["gravity"])))
            rec["eye_h"].append(float(law["eye_h"]))
        if isinstance(tr, dict) and "motor" in tr:                                # ⊙ руль: читал ли глаз (6)
            why, field = motor_read(rt, kw.get("depth_law"))
            rec["why"][why] = rec["why"].get(why, 0) + 1
            rec["story"].append((float(getattr(tl, "sim", float("nan"))), why, float(tr["motor"]["throttle"]),
                                 rt.place._place_at, bool(rt.head.back)))
            _b = rt.body
            rec["motor_trace"].append((float(getattr(tl, "sim", float("nan"))), tr["motor"]["steer"], tr["motor"]["throttle"],
                                       why,
                                       # путь, как его прочли звенья: набегание стоящего (1/с), куда тело идёт (рад),
                                       #   дуга цепи (1/высота глаза), газ, тормоз, открыто
                                       field,
                                       # поза тела (высот глаза) и его поток земли (1/с)
                                       None if _b is None else (float(_b.x), float(_b.y), float(_b.heading), float(_b.flow)),
                                       float(law["g_lat"]) if "g_lat" in law else float("nan"), bool(kw.get("touch")),
                                       # цепь «глаз → шея → руки» порознь: где голова, куда смотрит глаз (в голове), тяга шеи
                                       (float(law["neck"]) if "neck" in law else float("nan"), rt.gaze.hold["dir"],
                                        tr["motor"]["neck"],
                                        # продольный бросок тика и прожитые усиления рук и ног — когда звено себя узнало
                                        float(law["g_lon"]) if "g_lon" in law else float("nan"),
                                        rt.acts._gain("steer")),
                                       # наклон тела против мира (прибор судьи): тангаж позы мира (град.), канал тангажа (рад/с),
                                       #   свой интеграл каналов (рад) и ход мира (телеметрия хоста, высот глаза/с ÷ 2.6)
                                       (float(tl.meta[S_POSE_PITCH]),
                                        float(law["pitch_rate"]) if "pitch_rate" in law else float("nan"),
                                        float("nan") if _b is None else float(_b.pitch_sum), float(tl.meta[S_SPEED]))))
        rec["world_pace"].append(world_pace_at(float(getattr(tl, "sim", float("nan")))))
        if condition == "standing" and isinstance(tr, dict) and "motor" in tr:
            # зажим ЗАМЕРА: тело стоит (колесо и педаль держит мир), глаз и голова живут — шея и наклон тянут свои тяги
            tr = dict(tr)
            tr["motor"] = {**tr["motor"], "steer": 0.0, "throttle": 0.0}   # долгий тормоз на месте мир обратил бы в задний ход
        return tr
    rt.feed_video_frame = feed_video_frame

    # ⊙ МИР СУДЬИ ЖДЁТ ГЛАЗ (09-11): прожитое не зависит от того, как быстр компьютер; длительность — секунды мира
    run = FreeRun(rt, duration_s=SECONDS,
                  world_kw={"engine": "carla10", "carla_port": PORT, "spawn": SPAWN, "waits": True},
                  fps=20.0)
    _lat, _latr = run.ring.latest, run.ring.latest_right
    _hs = run.ring.hits_since

    def hits_since(last_head):
        """Чем тело коснулось мира — судье порознь (`drive_host.HIT_*`): боль считает тело, краску — только судья."""
        head, crashed, speed, kinds = _hs(last_head)
        if kinds:
            rec["kinds"].append((float(getattr(tl, "sim", float("nan"))), int(kinds)))
        return head, crashed, speed, kinds
    run.ring.hits_since = hits_since

    def latest(after):
        s = _lat(after)
        if s is not None:
            tl.sim = float(s["meta"][S_SIM_TIME])
            tl.meta = s["meta"]                  # мета кадра этого потока — поза кузова судье (записи своей ноги)
            # семейство телеметрии хоста: `S_SPEED` = высот глаза в секунду / 2.6 — назад в долю проектной скорости
            world_v.append((tl.sim, 2.6 * float(s["meta"][S_SPEED]) / V_DESIGN_H))
        return s

    def latest_right(after, copy):
        p = _latr(after, copy)
        if p is not None:
            tl.sim = float(p["sim_time"])
        return p
    run.ring.latest, run.ring.latest_right = latest, latest_right
    rt.drive_run = run
    run.start()
    talk = []
    if os.environ.get("CL_TALK") and condition == "substrate" and rt.llm_gateway.active():
        def _talk():
            """Рот говорит, пока тело едет: ход за ходом, пока мир живёт."""
            while run.running and int(getattr(run, "frames", 0)) <= 3:
                time.sleep(0.5)
            for msg in TALK:
                if not run.running:
                    break
                s0, w0 = float(run.sim_time), time.time()
                resp, _rid, _ln = rt.chat(msg, session_id="drive_talk")
                talk.append((msg, (resp or "").strip(), time.time() - w0, float(run.sim_time) - s0,
                             " ".join(str(x) for x in (rt.theme() or []))))
                if rt.voice_thread is not None:
                    rt.voice_thread.join(timeout=60)
        threading.Thread(target=_talk, name="talk", daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 90 and not (run.running and int(getattr(run, "frames", 0)) > 3):
        if run.error:
            break
        time.sleep(0.5)
    if run.error:
        run.stop()
        raise RuntimeError(f"[{condition}] мир не поднялся: {run.error}")
    t1 = time.time()
    while time.time() - t1 < WALL_CAP_S and run.running:      # прогон сам кончается на `duration_s` мира
        time.sleep(0.5)
    run.stop()
    rt.feed_video_frame, rt.vision.world_step, rt.thing.moment, rt.gaze.marks.carry, rt.sleep = _unwrapped
    wall = max(1e-6, (time.time() - rec["t0"]) if rec["t0"] else 1e-6)
    world_s = max(1e-6, float(run.sim_time))
    _wp = np.asarray(rec["step_world_pace"], dtype=float)
    _su = np.asarray(rec["surprise"], dtype=float)
    _mv = (_wp > 0.1) if _wp.size == _su.size else np.zeros(0, dtype=bool)    # ход — по позе мира, не по чтению органа
    if dump is not None:
        dump.finish(pose_log, world_pace_at)
    _wpa = np.asarray(rec["world_pace"], dtype=float)
    out = {"condition": condition, "thick": rec["thick"], "ticks": rec["ticks"],
           "surprise": float(np.nanmean(_su)) if np.isfinite(_su).any() else float("nan"),
           "surprise_move": (float(np.nanmean(_su[_mv])) if (_mv & np.isfinite(_su)).any()
                             else float("nan")),   # на ходу — то, чем живёт вождение
           "moving_share": float(_mv.mean()) if _mv.size else float("nan"),
           "explained": (float(np.nanmean(rec["explained"])) if np.isfinite(np.asarray(rec["explained"], dtype=float)).any()
                         else float("nan")),
           "act_res_deg": float(np.degrees(np.mean(rec["act_res"]))) if rec["act_res"] else float("nan"),
           "pace": (float(np.nanmean(rec["step_pace"])) if np.isfinite(np.asarray(rec["step_pace"], dtype=float)).any()
                    else float("nan")),                                                              # чтение органа
           "world_pace": float(np.nanmean(_wpa)) if _wpa.size and np.isfinite(_wpa).any() else float("nan"),
           "g_lon": float(np.mean(rec["g_lon"])) if rec["g_lon"] else float("nan"),
           "g_lat": float(np.mean(rec["g_lat"])) if rec["g_lat"] else float("nan"),
           "yaw": float(np.mean(rec["yaw"])) if rec["yaw"] else float("nan"),
           "hits_per_min": 60.0 * rec["hits"] / world_s, "wall_s": wall, "world_s": world_s,
           "why": dict(rec["why"]), "error_tb": run.error_tb,
           "turn_gain": (None if rt.acts._gain("steer") is None else round(rt.acts._gain("steer"), 4)),
           "turn_lag": (round(rt.acts._muscles["steer"].lag, 2) if "steer" in rt.acts._muscles else None),
           "talk": list(talk),
           "motor_trace": rec["motor_trace"],
           "touch": touches(rec["kinds"], world_s), "story": story(rec, world_v, pose_log),
           "elementary": elementary(rec["kinds"], pose_log),
           "standing": standing(rec),
           "hands": hands_acts(rec, world_s),
           "tact": tact(rec, run, world_s),
           "below": below_premise(rec, world_s)}
    if pose_log is not None and os.path.exists(pose_log):
        import pickle
        with open(pose_log[:-4] + "_steps.pkl", "wb") as f:     # сырьё: переигровка судьи офлайн — секунды
            pickle.dump(rec["steps"], f)
        out["d"] = judge_d(rec["steps"], pose_log)
        out["d"]["raw"] = pose_log
        # ⊙ упало ли что в прогоне (09-11): судья, не видевший упавшего узнавания, судил бы глаз без памяти
        out["d"]["run"] = {"error": run.error, "world_s": world_s, "wall_s": wall}
    return out


#: на дороге — центр тела не дальше этого от оси ближайшей полосы проезжей части, м: полуширина полосы (~1.75) ⊕ колесо за
#:   бордюром; полосы любые — встречная тоже дорога (своя ли сторона — отдельной долей)
ON_ROAD_M = 2.5
#: перекрёсток: тики, где ближайшая полоса лежит в перекрёстке, со щелями короче этого, с, — один перекрёсток; после выхода
#:   судится ещё столько, с, — сошло ли тело с дороги сразу за ним
JUNC_GAP_S, JUNC_AFTER_S = 1.0, 3.0
#: поворот в перекрёстке — ось дороги по ходу тела после выхода против оси до входа, град.: дальше этого — налево или
#:   направо, дальше второго — назад
TURN_SIDE_DEG, TURN_BACK_DEG = 30.0, 150.0


def elementary(kinds: list, pose_log) -> dict:
    """СУДЬЯ ЭЛЕМЕНТАРНЫХ РЕАКЦИЙ (Игорь 09-23: «оно либо едет, и не важно, по полосам или нет, — главное, чтобы не
    сталкивалось с другими и поворачивало»): чем тело ударилось — другие (машины, люди) · стоящее (дома, столбы) · бордюр
    (край дороги, событий); ехало ли — доля тиков с ходом мира больше 1 м/с после первого хода и самая долгая стоянка после
    него, с; осталось ли на дороге — доля тиков в `ON_ROAD_M` от оси ближайшей полосы; путь, м, и сколько повернуло, град. Без
    полос и без метров от учителя (⊗ до 09-23: изгиб судился выходом в 1.5 м от пути учителя и курсом в 15° от его курса —
    судья мерил подражание, а не езду). Рядом, истиной карты мира (в орган не идёт): по своей стороне — доля тиков на дороге,
    где курс тела согласен с направлением ближайшей полосы (встречная — полоса против курса), вне перекрёстков (там полосы
    лежат крест-накрест); перекрёстки — каждый проход: когда вошло, с каким ходом, осталось ли на дороге в нём и `JUNC_AFTER_S`
    после, куда повернуло, на своей ли стороне вышло. Лог позы без столбца перекрёстка (старше 09-30) — `junctions` None."""
    from world.drive_ring import HIT_KERB, HIT_STATIC, HIT_VEHICLE, HIT_WALKER
    out = {"others": sum(1 for _t, k in kinds if k & (HIT_VEHICLE | HIT_WALKER)),
           "static": sum(1 for _t, k in kinds if k & HIT_STATIC),
           "kerb": sum(1 for _t, k in kinds if k & HIT_KERB)}
    if pose_log is None or not os.path.exists(pose_log):
        return out
    P = np.loadtxt(pose_log, delimiter=",", ndmin=2)
    if len(P) < 3:
        return out
    t, x, y = P[:, 1], P[:, 2], P[:, 3]
    v = np.hypot(np.gradient(x, t), np.gradient(y, t))
    go = np.flatnonzero(v > 1.0)
    stop, longest = 0.0, 0.0
    if go.size:
        for k in range(int(go[0]) + 1, len(t)):
            stop = stop + (t[k] - t[k - 1]) if v[k] <= 1.0 else 0.0
            longest = max(longest, stop)
    out["moving"] = float((v[int(go[0]):] > 1.0).mean()) if go.size else 0.0
    out["stop_s"] = float(longest) if go.size else float(t[-1] - t[0])
    out["on_road"] = float((P[:, 7] <= ON_ROAD_M).mean()) if P.shape[1] > 7 else float("nan")
    out["path_m"] = float(np.hypot(np.diff(x), np.diff(y)).sum())
    out["turned_deg"] = float(np.degrees(np.abs(np.diff(np.unwrap(np.radians(P[:, 4])))).sum()))
    out["world_s"] = float(t[-1] - t[0])
    if P.shape[1] <= 9:                                    # лог без курса полосы — ни стороны, ни перекрёстков
        out["own_side"], out["junctions"] = float("nan"), None
        return out
    road = P[:, 7] <= ON_ROAD_M
    own = np.abs((P[:, 4] - P[:, 9] + 180.0) % 360.0 - 180.0) < 90.0
    axis = np.where(own, P[:, 9], P[:, 9] + 180.0)         # ось дороги по ходу тела: встречная полоса, развёрнутая к курсу
    # лог без столбца перекрёстка перекрёстков не видит — сторона судится на всех тиках дороги
    junc = (P[:, 10] > 0.5) if P.shape[1] > 10 else np.zeros(len(P), dtype=bool)
    out["own_side"] = float(own[road & ~junc].mean()) if (road & ~junc).any() else float("nan")
    if P.shape[1] <= 10:
        out["junctions"] = None
        return out
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    eps: list = []                                         # [первый, последний] тик перекрёстка
    for i in np.flatnonzero(junc):
        if eps and t[i] - t[eps[-1][1]] < JUNC_GAP_S:
            eps[-1][1] = int(i)
        else:
            eps.append([int(i), int(i)])
    out["junctions"] = []
    for i0, i1 in eps:
        after = np.flatnonzero((t > t[i1]) & (t <= t[i1] + JUNC_AFTER_S))
        end = int(after[-1]) if after.size else i1
        turn = (float((axis[end] - axis[i0 - 1] + 180.0) % 360.0 - 180.0)
                if i0 > 0 and after.size else float("nan"))
        out["junctions"].append({
            "t": float(t[i0]), "path_m": float(s[i0]), "pace": float(v[i0]), "inside_s": float(t[i1] - t[i0]),
            "on_road": bool(road[i0:end + 1].all()), "turn_deg": turn,
            "own_after": float(own[after].mean()) if after.size else float("nan"),
            "whole": bool(t[-1] >= t[i1] + JUNC_AFTER_S)})
    return out


def print_elementary(el: dict) -> None:
    """Строки судьи элементарного: ЭЛЕМЕНТАРНО и ПЕРЕКРЁСТКИ — сводка и строка на каждый проход. Без лога позы — ни одной."""
    if "moving" not in el:
        return
    print(f"   ЭЛЕМЕНТАРНО: другие {el['others']} · стоящее {el['static']} · бордюр {el['kerb']} · ехало "
          f"{el['moving'] * 100:.0f}% (самая долгая стоянка {el['stop_s']:.1f} с) · на дороге {el['on_road'] * 100:.0f}% · "
          f"путь {el['path_m']:.0f} м · повернуло {el['turned_deg']:.0f}° · мира {el['world_s']:.0f} с · "
          f"по своей стороне {el['own_side'] * 100:.0f}%")
    js = el["junctions"]
    if js is None:
        print("   ПЕРЕКРЁСТКИ: в логе позы нет столбца перекрёстка — не судятся")
        return
    if not js:
        print("   ПЕРЕКРЁСТКИ: 0 — в перекрёсток нога не входила")
        return

    def way(d):
        return ("не виден" if not np.isfinite(d) else "назад" if abs(d) > TURN_BACK_DEG
                else "направо" if d > TURN_SIDE_DEG else "налево" if d < -TURN_SIDE_DEG else "прямо")

    from collections import Counter
    ways = Counter(way(j["turn_deg"]) for j in js)
    print(f"   ПЕРЕКРЁСТКИ: {len(js)} · по дороге в нём и {JUNC_AFTER_S:.0f} с после {sum(j['on_road'] for j in js)}/{len(js)} · "
          f"ход на входе p50 {float(np.median([j['pace'] for j in js])):.1f} м/с · поворот "
          + " · ".join(f"{k} {n}" for k, n in ways.items()))
    for j in js:
        turn = f"поворот {way(j['turn_deg'])}" + (f" ({j['turn_deg']:+.0f}°)" if np.isfinite(j["turn_deg"]) else "")
        side = ("—" if not np.isfinite(j["own_after"])
                else f"{'своя сторона' if j['own_after'] >= 0.5 else 'встречная'} {j['own_after'] * 100:.0f}%")
        print(f"      {j['t']:5.1f} с · путь {j['path_m']:3.0f} м · вход {j['pace']:4.1f} м/с · внутри {j['inside_s']:4.1f} с · "
              f"по дороге {'да' if j['on_road'] else 'НЕТ'} · {turn} · после выхода {side}"
              f"{'' if j['whole'] else ' · нога кончилась раньше'}")


def tact(rec: dict, run, world_s: float) -> dict:
    """Такт ноги: тонкий тик (тело и руль) и взгляд (парво) стенкой, мс; ночей на ходу; почему мир кончился — ошибкой,
    сроком мира или страховкой стенки (`WALL_CAP_S`: мир не дожил своего срока)."""
    thin = np.asarray([dt for parvo, dt in rec["tact"] if not parvo], dtype=float) * 1000.0
    eye = np.asarray([dt for parvo, dt in rec["tact"] if parvo], dtype=float) * 1000.0
    return {"thin_p90": float(np.percentile(thin, 90)) if thin.size else float("nan"),
            "eye_p50": float(np.percentile(eye, 50)) if eye.size else float("nan"),
            "nights": int(rec["nights"]),
            "end": str(run.error) if run.error else ("сроком" if world_s >= SECONDS - 1.0 else "страховкой стенки")}


def standing(rec: dict) -> dict:
    """Ход СТОЯЩЕГО тела (62): чтение тела на шагах мира, где поза мира стоит (ход мира < 0.05 м/с), м/с — девятый дециль и
    сколько таких шагов. Стоящее тело хода не читает (⊗ до 09-24: 0.5…0.8 м/с за фургоном — отолиты несли наклон дороги)."""
    from world.carla_host import V_DESIGN_MS
    p, w = np.asarray(rec["step_pace"], dtype=float), np.asarray(rec["step_world_pace"], dtype=float)
    if p.size != w.size or not p.size:
        return {"n": 0}
    m = np.isfinite(p) & np.isfinite(w) & (w * V_DESIGN_MS < 0.05)
    return {"n": int(m.sum()), "p90": float(np.percentile(p[m], 90) * V_DESIGN_MS) if m.any() else float("nan")}


def hands_acts(rec: dict, world_s: float) -> dict:
    """РУКИ — как колесо живёт: доля тиков, где оно держится (не движется), и сколько раз оно трогается с места — в минуту
    мира (у водителя руление — ступеньки, которые держатся: Markkula и др. 2018)."""
    st = [float(m[1]) for m in rec["motor_trace"]]
    moving = [abs(b - a) > 1e-6 for a, b in zip(st, st[1:])]
    starts = sum(1 for a, b in zip(moving, moving[1:]) if b and not a)
    return {"held": (1.0 - sum(moving) / len(moving)) if moving else float("nan"),
            "acts_per_min": 60.0 * starts / max(world_s, 1e-6)}


def below_premise(rec, world_s: float) -> dict:
    """P0c (пре-рег. 10-13): толчок снизу в свой вес (|g_vert − g| ≥ g) ловит ≥ 0.8 бордюров судьи (±0.3 с), ложных — вдали от
    бордюра и касания, сериями за 0.5 с — ≤ 1 в минуту мира; высота глаза закона — в ±5 % от 1.55 м. Бордюр легче веса тела —
    факт мира (Q8), не повод для бара."""
    from world.drive_ring import HIT_KERB, HIT_TOUCH
    gv = rec["g_vert"]
    over = [t for t, v, g in gv if abs(v - g) >= g]
    kerbs = [t for t, k in rec["kinds"] if k & HIT_KERB]
    near = kerbs + [t for t, k in rec["kinds"] if k & HIT_TOUCH]
    peak = [max([abs(v - g) / g for t, v, g in gv if abs(t - tk) <= 0.3] or [float("nan")]) for tk in kerbs]
    false, last = 0, -9.0
    for t in over:
        if not any(abs(t - tn) <= 0.3 for tn in near):
            false += int(t - last > 0.5)
            last = t
    return {"n": len(gv), "kerbs": len(kerbs), "caught": sum(1 for p in peak if p >= 1.0),
            "peak_g": [round(p, 2) for p in peak], "false_per_min": 60.0 * false / max(world_s, 1e-9),
            "eye_h": float(np.median(rec["eye_h"])) if rec["eye_h"] else float("nan"),
            "jolt_p99_g": (float(np.percentile([abs(v - g) / g for _t, v, g in gv], 99)) if gv else float("nan"))}


def touches(kinds: list, world_s: float) -> dict:
    """Чем тело коснулось мира, событий в минуту мира, порознь: столкновение · бордюр · краска (без бара)."""
    from world.drive_ring import HIT_KERB, HIT_PAINT, HIT_STATIC, HIT_VEHICLE, HIT_WALKER
    per = 60.0 / max(world_s, 1e-6)
    return {"collision": sum(1 for _t, k in kinds if k & (HIT_STATIC | HIT_VEHICLE | HIT_WALKER)) * per,
            "kerb": sum(1 for _t, k in kinds if k & HIT_KERB) * per,
            "paint": sum(1 for _t, k in kinds if k & HIT_PAINT) * per}


def story(rec: dict, world_v: list, pose_log) -> list:
    """Рассказ прогона десятисекундными окнами мира: кто вёл · ход · педаль · место · сколько от оси полосы · чем
    коснулось. Уход с пути на десятой секунде виден строкой, а не разбором сырья на другой день."""
    from world.carla_host import V_DESIGN_MS
    from world.drive_ring import HIT_KERB, HIT_PAINT, HIT_STATIC, HIT_VEHICLE, HIT_WALKER
    st = rec["story"]
    if not st:
        return []
    t = np.array([r[0] for r in st], dtype=float)
    lane = None
    if pose_log is not None and os.path.exists(pose_log):
        P = np.loadtxt(pose_log, delimiter=",", ndmin=2)              # ctr · sim · x · y · yaw · ay · gz · от оси полосы
        lane = P[:, [1, 7]] if P.shape[1] > 7 else None
    wv = np.array(world_v, dtype=float) if world_v else np.zeros((0, 2))
    out = []
    for lo in np.arange(0.0, float(np.nanmax(t)) + 1e-6, 10.0):
        m = np.flatnonzero((t >= lo) & (t < lo + 10.0))
        if not m.size:
            continue
        why: dict = {}
        for i in m:
            why[st[i][1]] = why.get(st[i][1], 0) + 1
        places = [st[i][3] for i in m if st[i][3] is not None]
        inw = (wv[:, 0] >= lo) & (wv[:, 0] < lo + 10.0) if len(wv) else np.zeros(0, dtype=bool)
        row = {"t": float(lo), "why": {k: v / m.size for k, v in why.items()},
               "pedal": float(np.mean([st[i][2] for i in m])),
               "back": float(np.mean([st[i][4] for i in m])),
               "place": (int(places[0]), int(places[-1])) if places else None,
               "v": float(np.mean(wv[inw, 1]) * V_DESIGN_MS) if inw.any() else float("nan"),
               "hits": {k: sum(1 for tt, kk in rec["kinds"] if lo <= tt < lo + 10.0 and kk & b) for k, b in
                        (("столкн", HIT_STATIC | HIT_VEHICLE | HIT_WALKER), ("бордюр", HIT_KERB), ("краска", HIT_PAINT))}}
        if lane is not None:
            w = lane[(lane[:, 0] >= lo) & (lane[:, 0] < lo + 10.0), 1]
            if len(w):
                row["lane"] = (float(np.nanmedian(w)), float(np.nanmax(w)), float((w <= ON_ROAD_M).mean()))
        out.append(row)
    return out


def judge_d(steps, pose_log) -> dict:
    """Живой тракт — зрение без руля против позы CARLA. Интервал поля — от кадра прошлого шага мира до кадра этого."""
    from vision.eye import default_eye
    from house.laws import HALF_SATURATED
    P = np.loadtxt(pose_log, delimiter=",", ndmin=2)
    P = P[np.argsort(P[:, 1], kind="stable")]
    t, x, y, gz = P[:, 1], P[:, 2], P[:, 3], P[:, 6]
    yaw = np.unwrap(np.radians(P[:, 4]))
    cg = np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t))])
    seg = np.hypot(np.diff(x), np.diff(y))
    vgt = np.convolve(np.hypot(np.gradient(x, t), np.gradient(y, t)), np.ones(5) / 5.0, mode="same")
    S = [s for s in steps if np.isfinite(s[0])]
    rows = []
    for p, s in zip(S[:-1], S[1:]):
        dt = s[0] - p[0]
        if dt <= 1e-6:
            continue
        m = (t[1:] > p[0]) & (t[1:] <= s[0])
        d_true = float(np.interp(s[0], t, yaw) - np.interp(p[0], t, yaw))
        canal = float(np.interp(s[0], t, cg) - np.interp(p[0], t, cg))
        rg = s[10] if (len(s) > 10 and s[10] is not None) else (float("nan"),) * 3
        rows.append((s[0], dt, d_true, s[1], s[2], s[3], s[4], float(np.interp(s[0], t, vgt)),
                     float(seg[m].sum()), float(abs(np.degrees(canal - d_true)) <= TRUTH_AGREE_DEG),
                     float(s[8]) if len(s) > 8 else float("nan"), *rg,
                     float(s[11]) if len(s) > 11 else float("nan"), float(s[12]) if len(s) > 12 else float("nan")))
    d = {"n": len(rows)}
    if len(rows) < 10:
        return d
    sim, dt, dtr, prior, read, moved, ex, vt, path, agree, teat, rf, rn, rp, loom, ground = np.array(rows, dtype=float).T
    bad = sim[agree < 0.5]
    ok = (np.min(np.abs(sim[:, None] - bad[None, :]), axis=1) > 0.5) if bad.size else np.ones(len(sim), bool)
    turn = ok & (np.degrees(np.abs(dtr)) / dt >= TURN_DEG_S) & np.isfinite(read)   # шаг, где магно молчало, поворота не читал
    e_read = np.degrees(np.abs(read - dtr))
    d.update(dropped=float(1.0 - ok.mean()), n_turn=int(turn.sum()),
             fovea=float(np.degrees(default_eye().thf)),
             move_s=float(dt[ok & (vt > 1.0)].sum()))
    # ⓪ ОДНИ ЧАСЫ (09-11): каналы и время, съеденные шагом мира, — на интервале кадров, которые сравнил глаз
    rate = np.degrees(np.abs(dtr)) / dt
    t10 = ok & (rate >= 10.0)
    if t10.any():
        miss = np.degrees(np.abs(prior - dtr))[t10]
        d.update(clock_yaw=float(np.median(miss)), clock_yaw_p90=float(np.percentile(miss, 90)),
                 n_turn10=int(t10.sum()))
    fin = np.isfinite(teat)
    d["clock_t"] = float(np.mean(np.abs(teat[fin] - dt[fin]) <= 1e-3)) if fin.any() else float("nan")
    q = np.round(dt / 0.05) * 0.05
    d["steps_dt"] = ([(f"{v:.2f}", float(np.mean(np.isclose(q, v)))) for v in (0.05, 0.10, 0.15)]
                     + [("≥0.20", float(np.mean(q >= 0.2 - 1e-9)))])
    # ③ ОДНОРОДНОСТЬ МАСШТАБА (09-12): полосы судятся к уровню всего хода, а не к единице (`docs/eye.md` §13)
    mv3 = ok & (path / dt > 3.0)
    d["level"] = float(moved[mv3].sum() / max(path[mv3].sum(), 1e-9)) if mv3.any() else float("nan")
    vel = path / dt
    d["bands"], d["vbands"] = [], []
    for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 30), (30, 999)):
        k = mv3 & (rate >= lo) & (rate < hi)
        if k.sum() >= 10:
            d["bands"].append((lo, hi, int(k.sum()), float(moved[k].sum() / max(path[k].sum(), 1e-9))))
    for lo, hi in ((3, 6), (6, 9), (9, 12), (12, 999)):
        k = mv3 & (vel >= lo) & (vel < hi)
        if k.sum() >= 10:
            d["vbands"].append((lo, hi, int(k.sum()), float(moved[k].sum() / max(path[k].sum(), 1e-9))))
    if turn.any():
        d.update(read_err=float(np.median(e_read[turn])), read_p90=float(np.percentile(e_read[turn], 90)),
                 act=float(np.median(np.degrees(np.abs(read - prior))[turn])),
                 true_turn=float(np.median(np.degrees(np.abs(dtr[turn])))))
    win = np.floor((sim - sim[0]) / 1.0).astype(int)
    sp, st = [], []
    for k in np.unique(win[ok]):
        mk = ok & (win == k)
        if np.all(ok[win == k]):
            sp.append(prior[mk].sum())
            st.append(dtr[mk].sum())
    sp, st = np.array(sp), np.array(st)
    d["heading"] = float((sp * st).sum() / max((st ** 2).sum(), 1e-12)) if st.size else float("nan")
    d["minutes"] = []
    for a0 in np.arange(sim[0], sim[-1], 60.0):
        mk = (sim > a0) & (sim <= a0 + 60.0)
        if mk.any() and np.all(ok[mk]) and path[mk].sum() >= 20.0:
            d["minutes"].append((float(moved[mk].sum()), float(path[mk].sum())))
    mv = ok & (vt > 1.0)
    d["explained_moving"] = float(np.nanmean(ex[mv])) if mv.any() and np.isfinite(ex[mv]).any() else float("nan")
    d["explained_all"] = float(np.nanmean(ex)) if np.isfinite(ex).any() else float("nan")
    d["suppressed"] = float(np.mean(~np.isfinite(ex)))                      # доля шагов, где магно молчало (саккады)
    # ⊙ набегание на ходу (09-28, прибор без бара): как часто что-то стоящее набегает на своём ходу и как быстро; поток земли
    #   на единицу хода позы — обратная высота глаза, если поток читается верно
    lm = mv & np.isfinite(loom)
    nz = lm & (loom > 0.0)
    gm = mv & np.isfinite(ground) & (vt > 1.0)
    d["loom"] = {"read": float(np.mean(lm[mv])) if mv.any() else float("nan"),
                 "nonzero": float(np.mean(nz[lm])) if lm.any() else float("nan"),
                 "p50": float(np.percentile(loom[nz], 50)) if nz.any() else float("nan"),
                 "p90": float(np.percentile(loom[nz], 90)) if nz.any() else float("nan"),
                 "ground_per_v": float(np.median(ground[gm] / vt[gm])) if gm.any() else float("nan")}
    # ⊙ остаток по кольцам (роадмап 2): объяснено на ходу по полосам сетчатки, и то же по полосам скорости
    d["rings_moving"] = tuple(float(np.nanmean(r[mv])) if mv.any() and np.isfinite(r[mv]).any() else float("nan")
                              for r in (rf, rn, rp))
    d["rings_vbands"] = []
    for lo, hi in ((1, 3), (3, 6), (6, 9), (9, 999)):
        k = ok & (vt >= lo) & (vt < hi) & np.isfinite(rp)
        if k.sum() >= 10:
            d["rings_vbands"].append((lo, hi, int(k.sum()), tuple(float(np.nanmean(r[k])) for r in (rf, rn, rp))))
    # ⑤ жизни файла и метки — и порознь стоя (поза мира тише 0.5 м/с при рождении) и на ходу (быстрее 1 м/с): файл обязан
    #   жить дольше метки и стоя (роадмап 48)
    v_pose = np.r_[0.0, np.hypot(np.diff(x), np.diff(y)) / np.maximum(np.diff(t), 1e-3)]

    def speed_at(ts) -> float:
        return float(v_pose[min(int(np.searchsorted(t, ts)), len(v_pose) - 1)])
    alive, f_life, prev = {}, [], None
    for s in S:
        if s[5] is None:
            continue
        tr, lv = s[5]
        grew = set(range(len(prev) if prev is not None else 0, len(lv)))
        if prev is not None:
            grew |= set(np.flatnonzero(lv[:len(prev)] > prev).tolist())
        for k in grew:
            alive.setdefault(int(k), [0, speed_at(s[0])])
        for k in list(alive):
            alive[k][0] += 1
            if tr[k] <= HALF_SATURATED:
                f_life.append(tuple(alive.pop(k)))
        prev = lv
    live_m, done, m_life = {}, set(), []
    for s in S:
        post = dict(s[7])
        for k in s[6]:                      # лежала до шага — положена сканом не позже прошлого тика
            if k not in done and k not in live_m:
                live_m[k] = [0, speed_at(s[0])]
        for k in list(live_m):
            live_m[k][0] += 1
            if post.get(k, 0.0) < HALF_SATURATED:
                m_life.append(tuple(live_m.pop(k)))
                done.add(k)

    def med(lives, keep) -> tuple:
        n = [a for a, sp in lives if keep(sp)]
        return (float(np.median(n)) if n else float("nan")), len(n)
    (d["file_life"], d["n_files"]), (d["mark_life"], d["n_marks"]) = med(f_life, lambda sp: True), med(m_life, lambda sp: True)
    d["file_life_standing"], d["mark_life_standing"] = med(f_life, lambda sp: sp < 0.5), med(m_life, lambda sp: sp < 0.5)
    d.update(_laps(S, t, x, y, yaw, seg, sim, ok, moved, path))
    return d


def _laps(S, t, x, y, yaw, seg, sim, ok, moved, path) -> dict:
    """⑥ ПЕТЛЯ (09-12): круги считает поза — возврат к старту ближе 8 м при курсе в 30°, пройдя ≥ 100 м и отойдя от него
    на 50 м; яма, её узнанность и положение тела — прожитое самого тела (`s[9]`: пишет его поток узнавания)."""
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    hd = np.degrees(yaw)
    run = np.flatnonzero(cum > 5.0)
    marks = []
    if run.size:
        i0 = int(run[0])
        s_at, far = cum[i0], False
        marks.append(float(t[i0]))
        for i in range(i0 + 1, len(t)):
            dd = float(np.hypot(x[i] - x[i0], y[i] - y[i0]))
            far = far or dd > 50.0
            if far and dd < 8.0 and abs((hd[i] - hd[i0] + 180.0) % 360.0 - 180.0) < 30.0 and cum[i] - s_at > 100.0:
                marks.append(float(t[i]))
                s_at, far = cum[i], False
    out = {"laps": [], "multi": None}
    pl = [(s[0], s[9]) for s in S if len(s) > 9 and s[9] is not None]
    if len(marks) < 2 or not pl:
        return out
    ps = np.array([p[0] for p in pl])
    per = [(k, np.flatnonzero((ps > marks[k]) & (ps <= marks[k + 1]))) for k in range(len(marks) - 1)]
    seen: dict = {}                                   # яма → круги, на которых тело в ней было
    for k, idx in per:
        for j in idx:
            if pl[j][1][1] is not None:
                seen.setdefault(int(pl[j][1][1]), set()).add(k)
    for k, idx in per:
        if idx.size == 0:
            continue
        cur = [pl[j][1][1] for j in idx]
        b0, b1 = pl[idx[0]][1], pl[idx[-1]][1]
        mk = ok & (sim > marks[k]) & (sim <= marks[k + 1])
        # ⊙ «узнано» — доля шагов круга в ямах, впервые встреченных на ПРЕЖНЕМ круге; флаг узнанности живёт один шаг
        #   события (`_place_known`) и долей шагов не читается
        out["laps"].append({"k": k, "dug": int(b1[0] - (b0[0] if k > 0 else 0)),
                            "wells": len({int(w) for w in cur if w is not None}),
                            "old": float(np.mean([w is not None and min(seen[int(w)]) < k for w in cur])),
                            "back": float(np.hypot(b1[3] - b0[3], b1[4] - b0[4])),
                            "true": float(path[mk].sum()), "body": float(moved[mk].sum())})
    out["multi"] = int(sum(1 for v in seen.values() if len(v) >= 2))
    # ⑦ ЧТО ВПЕРЕДИ: вход в яму — вопрос, ответ против ямы, в которую тело вошло следом, на кругах после первого
    #   (рёбра мест есть лишь с прожитого); молчание органа — промах; случай — одна из ям, прожитых к вопросу
    lap_of = {int(j): k for k, idx in per for j in idx}
    ent = [j for j in range(len(pl)) if pl[j][1][1] is not None and (j == 0 or pl[j][1][1] != pl[j - 1][1][1])]
    asked = hit = silent = 0
    rnd, known = 0.0, set()
    for a, b in zip(ent[:-1], ent[1:]):
        known.add(int(pl[a][1][1]))
        if lap_of.get(a, 0) < 1:
            continue
        guess = pl[a][1][6] if len(pl[a][1]) > 6 else None
        asked += 1
        silent += int(guess is None)
        hit += int(guess is not None and guess == int(pl[b][1][1]))
        rnd += 1.0 / max(1, len(known))
    out["ahead"] = {"asked": asked, "silent": silent, "hit": hit / asked if asked else float("nan"),
                    "rnd": rnd / asked if asked else float("nan")}
    return out


def report_d(d) -> bool:
    print("ЖИВОЙ ТРАКТ — зрение без руля против позы CARLA (истина судьи; тело её не видит)")
    if d.get("n", 0) < 10:
        print(f"   ⊘ шагов мира с кадром {d.get('n', 0)} — судить нечем")
        return False
    print(f"   шагов мира {d['n']} · выброшено у аварий {d['dropped']:.0%} · поворотных {d['n_turn']} · "
          f"ход {d['move_s']:.0f} с · сырьё {d.get('raw', '—')} (+ _steps.pkl)")
    r = d.get("run") or {}
    print(f"   прогон: ошибка узнавания или глаза: {r.get('error') or 'нет'} · мира {r.get('world_s', 0.0):.0f} с за "
          f"{r.get('wall_s', 0.0):.0f} с стенки")
    print("   шаги мира: " + " · ".join(f"{v} с {s:.0%}" for v, s in d.get("steps_dt", [])))
    print("   путь по скорости поворота (> 3 м/с): " + " · ".join(
        f"{lo}…{hi if hi < 999 else ''}°/с {x:.3f} (n {n})" for lo, hi, n, x in d.get("bands", [])))
    print("   путь по скорости хода: " + " · ".join(
        f"{lo}…{hi if hi < 999 else ''} м/с {x:.3f} (n {n})" for lo, hi, n, x in d.get("vbands", [])))
    if d["n_turn"] < 30 or d["move_s"] < 60.0:
        print("   ⊘ мощности нет (меньше 30 шагов поворота или минуты хода) — вердикта нет")
        return False
    g0 = d["clock_t"] >= 0.99
    print(f"   ⓪ одни часы: время шага = интервалу кадров глаза до 1 мс в {d['clock_t']:.1%} шагов — "
          f"{'PASS' if g0 else 'FAIL'} (≥ 99%) · каналы шага против позы на кадрах глаза, поворот ≥ 10°/с "
          f"(n={d.get('n_turn10', 0)}): медиана {d.get('clock_yaw', float('nan')):.3f}° "
          f"(p90 {d.get('clock_yaw_p90', float('nan')):.2f}°) — прибор, без бара")
    g1 = d["read_err"] < d["fovea"]
    print(f"   ① поворот, где тело повернуло (истинный {d['true_turn']:.2f}°/шаг): чтение поля против позы "
          f"{d['read_err']:.3f}° (p90 {d['read_p90']:.2f}°) при фовее {d['fovea']:.2f}° — "
          f"{'PASS' if g1 else 'FAIL'}   (невязка органа {d['act']:.3f}° — сама себя судить не может)")
    g2 = abs(d["heading"] - 1.0) <= 0.05
    print(f"   ② курс тела против позы по секундным окнам: наклон {d['heading']:.3f} — {'PASS' if g2 else 'FAIL'} (±5%)")
    lv = d.get("level", float("nan"))
    tb = [(lo, hi, x / lv) for lo, hi, n, x in d.get("bands", []) if n >= 100]
    vb = [(lo, hi, x / lv) for lo, hi, n, x in d.get("vbands", []) if n >= 100]
    g3 = len(tb) >= 3 and len(vb) >= 2 and all(abs(r - 1.0) <= 0.08 for _lo, _hi, r in tb + vb)
    print("   ③ масштаб одинаков — полосы к уровню хода: поворот " + " · ".join(
        f"{lo}…{hi if hi < 999 else ''}°/с {r:.3f}" for lo, hi, r in tb) + " · скорость " + " · ".join(
        f"{lo}…{hi if hi < 999 else ''} м/с {r:.3f}" for lo, hi, r in vb)
          + f" — {'PASS' if g3 else 'FAIL'} (±8%; полоса ≥ 100 шагов, нужно ≥ 3 полос поворота и ≥ 2 скорости)")
    rs = [b / g for b, g in d["minutes"]]
    print(f"      уровень пути к позе {lv:.3f} — прибор, без бара (§9bis: абсолют несёт масштаб оценщика пары) · "
          f"за минуту: " + (" · ".join(f"{b:.0f}/{g:.0f} м ({r:.2f})" for (b, g), r in zip(d["minutes"], rs))
                            or "полных минут хода нет"))
    g4 = d["explained_moving"] >= 0.67
    print(f"   ④ объяснено на ходу {d['explained_moving']:.3f} (всё {d['explained_all']:.3f}) — "
          f"{'PASS' if g4 else 'FAIL'} (≥ 0.67)")
    lo_ = d.get("loom")
    if lo_ is not None and lo_["read"] == lo_["read"]:
        print(f"      набегание на ходу (09-28, прибор, без бара): прочитано в {lo_['read']:.0%} шагов, стоящее набегает в "
              f"{lo_['nonzero']:.0%} · p50 {lo_['p50']:.2f} · p90 {lo_['p90']:.2f} 1/с · поток земли на ход позы "
              f"{lo_['ground_per_v']:.3f} 1/м (обратная высота глаза, если читается верно)")
    rm = d.get("rings_moving")
    if rm is not None and np.isfinite(rm).any():
        print(f"      по кольцам на ходу (прибор, без бара): фовея {rm[0]:.3f} · окрестность {rm[1]:.3f} · периферия {rm[2]:.3f}"
              + (" · по скорости: " + " · ".join(
                  f"{lo}…{hi if hi < 999 else ''} м/с {r[0]:.2f}/{r[1]:.2f}/{r[2]:.2f} (n {n})"
                  for lo, hi, n, r in d.get("rings_vbands", [])) if d.get("rings_vbands") else ""))
    (fs, nfs), (ms, nms) = d["file_life_standing"], d["mark_life_standing"]
    g5 = d["file_life"] > d["mark_life"] and (min(nfs, nms) < 10 or fs > ms)     # стоя судится, когда жизней ≥ 10 у обоих
    print(f"   ⑤ объектный файл живёт {d['file_life']:.0f} шагов (n={d['n_files']}) против метки осмотра "
          f"{d['mark_life']:.0f} (n={d['n_marks']}); стоя {fs:.0f} (n={nfs}) против {ms:.0f} (n={nms}) — {'PASS' if g5 else 'FAIL'}")
    g6, laps = True, d.get("laps") or []
    if len(laps) >= 2:
        later = [lp["dug"] for lp in laps[1:]]
        g6 = (d.get("multi") or 0) >= 4 and all(n <= laps[0]["dug"] / 3.0 for n in later)
        print(f"   ⑥ петля: кругов {len(laps)} · мест на ≥ 2 кругах {d.get('multi')} · ям за круг "
              + " · ".join(str(lp["dug"]) for lp in laps)
              + f" — {'PASS' if g6 else 'FAIL'} (≥ 4 мест; круг после первого роет ≤ трети ям первого)")
        for lp in laps:
            print(f"      круг {lp['k']}: мест {lp['wells']} · в местах прежних кругов {lp['old']:.0%} шагов · невязка возврата тела "
                  f"{lp['back']:.1f} м ({lp['back'] / max(lp['true'], 1e-9):.1%} круга) · путь круга к уровню "
                  f"{lp['body'] / max(lp['true'], 1e-9) / d['level']:.3f}")
    else:
        print(f"   ⑥ петля: полных кругов {len(laps)} — не судится")
    ah, g7 = d.get("ahead") or {}, True
    if ah.get("asked", 0) >= 5:
        g7 = ah["hit"] > max(0.3, 3.0 * ah["rnd"])
        print(f"   ⑦ что впереди: входов в ямы после первого круга {ah['asked']} · названа следующая {ah['hit']:.0%} "
              f"(молчал {ah['silent']}) · случай {ah['rnd']:.0%} — {'PASS' if g7 else 'FAIL'} (> 0.3 и > 3× случая)")
    else:
        print(f"   ⑦ что впереди: входов в ямы после первого круга {ah.get('asked', 0)} — не судится")
    return g0 and g1 and g2 and g3 and g4 and g5 and g6 and g7


def main():
    conds = [c.strip() for c in ONLY.split(",") if c.strip()] if ONLY else ["autopilot", "substrate", "standing"]
    # ⊙ CL_CHAIN=1 (09-13, роадмап 6): один рантайм на все условия — маршрут, выученный под автопилотом, остаётся
    #   субстрату за рулём; иначе каждое условие начинает с чистого субстрата (5: сам судья)
    shared = None
    if WARM:
        from house.runtime import Runtime
        shared = Runtime(data_path=WARM, auto_load=True)
        if shared._last_save_error:
            # отказ авто-загрузки молчалив: карта мест грузится раньше мозжечка, и при отказе на нём нога ехала бы холодным
            #   телом с тёплыми местами (09-23: связка без ключа `sides` — свой ход 0, деление на ноль в охвате пути)
            raise RuntimeError(f"CL_WARM: связка {WARM} не загрузилась — {shared._last_save_error}")
        pf = shared.place._places
        if os.environ.get("CL_COLD_PLACES") != "1" and (pf is None or pf.n == 0):
            raise RuntimeError(f"CL_WARM: в связке {WARM} нет карты мест — не с чего пробовать руль")
        # прошлая жизнь тела — чем она его научила: порог набегания и смысл прочтённого (исход акта)
        from body.path import READINGS
        print(f"… связка {WARM}: мест {0 if pf is None else pf.n_wells} · видов {0 if pf is None else pf.n} · узлов ядра "
              f"{shared.substrate.belief_core.n_nodes} · "
              f"смысл края по чтениям {dict(zip(('1',) + READINGS, np.round(shared.path._meaning.weights(), 3).tolist()))}", flush=True)
    elif os.environ.get("CL_CHAIN"):
        from house.runtime import Runtime
        shared = Runtime(auto_load=False)
    rows = []
    for c in conds:
        print(f"… {c}: {SECONDS:.0f} с живой CARLA{' · тот же субстрат' if shared is not None else ''}", flush=True)
        if c == "substrate" and shared is not None and os.environ.get("CL_COLD_PLACES") == "1":
            # ступень 54: дорогу ведёт вид там, где тело не возили, — мест своя нога не помнит; прожитое тела (порог набегания,
            #   смысл края, мышцы) остаётся
            from memory.places import PlaceFloor
            shared.place = PlaceFloor(shared)
            print("… своя нога без памяти мест (CL_COLD_PLACES): ведёт вид дороги", flush=True)
        rows.append(live(c, rt=shared))
        if shared is not None:                                   # S2: чему акт научился этой ногой (руки — его ли акт)
            _a = shared.acts
            _A, _z = _a._danger._Az
            print(f"… акт после «{c}»: страх — прожитого {float(np.abs(_A).sum() + np.abs(_z).sum()):.3g} (0 — врождённый) · "
                  f"мышцы {sorted(_a._muscles) or '—'} · руль прожит {_a._gain('steer') is not None} · неприезд "
                  f"{_a._unarrived:.2f}", flush=True)
        if SAVE and c == "autopilot" and shared is not None:
            r = shared.save(SAVE)
            print(f"… связка после автопилота → {SAVE}: {r['ok']} {r.get('error') or ''}", flush=True)
        if os.environ.get("CL_SAVE_OWN") and c == "substrate" and shared is not None:
            r = shared.save(os.environ["CL_SAVE_OWN"])                   # связка после своей ноги — прожитое этой жизнью
            print(f"… связка после своей ноги → {os.environ['CL_SAVE_OWN']}: {r['ok']} {r.get('error') or ''}", flush=True)
    print("=" * 96)
    print("СУДЬЯ = ПРОЖИТОЕ — три способа прожить один и тот же мир")
    print(f"{'условие':<11}{'шагов':>8}{'удары/мин':>11}{'темп мира':>10}{'на ходу':>9}{'доля хода':>10}{'неожид.':>9}"
          f"{'объясн.':>9}{'темп тела':>10}{'невязка°':>10}{'|g_lat|':>9}")
    for r in rows:
        print(f"{r['condition']:<11}{r['thick']:>8}{r['hits_per_min']:>11.2f}{r['world_pace']:>10.3f}{r['surprise_move']:>9.4f}"
              f"{r['moving_share']:>10.2f}{r['surprise']:>9.4f}{r['explained']:>9.4f}{r['pace']:>10.3f}"
              f"{r['act_res_deg']:>10.3f}{r['g_lat']:>9.3f}")
    by = {r["condition"]: r for r in rows}
    for r in rows:                                   # ⊙ руль: почему не было цели (6) · где упало узнавание
        print(f"   {r['condition']}: цель руля по тикам — " + " · ".join(f"{k} {v}" for k, v in sorted(r['why'].items(), key=lambda kv: -kv[1]))
              + f" · мозжечок: усиление руля {r['turn_gain']} на лаге {r['turn_lag']} с")
        import pickle, tempfile
        _mp = os.path.join(tempfile.gettempdir(), f"baddle_lived_motor_{r['condition']}_{os.getpid()}.pkl")
        with open(_mp, "wb") as _f:
            pickle.dump(r["motor_trace"], _f)
        print(f"   след руля: {_mp}")
        bp = r["below"]
        if bp["n"]:
            eh_ok = abs(bp["eye_h"] / 1.55 - 1.0) <= 0.05
            kerb_ok = bp["kerbs"] == 0 or bp["caught"] >= 0.8 * bp["kerbs"]
            print(f"   P0c: высота глаза закона {bp['eye_h']:.3f} м [{'PASS' if eh_ok else 'FAIL'} ±5 % от 1.55] · бордюров судьи "
                  f"{bp['kerbs']}, вертикаль в свой вес поймала {bp['caught']} (пики, веса тела: {bp['peak_g'][:12]}) "
                  f"[{'PASS' if kerb_ok else 'FAIL'} ≥ 0.8] · ложных {bp['false_per_min']:.2f}/мин "
                  f"[{'PASS' if bp['false_per_min'] <= 1.0 else 'FAIL'} ≤ 1] · толчок p99 {bp['jolt_p99_g']:.2f} веса")
        tc = r["touch"]
        print(f"   чем коснулось, событий/мин мира: столкновение {tc['collision']:.2f} · бордюр {tc['kerb']:.2f} · "
              f"краска {tc['paint']:.2f} (краска — без бара: у неё нет телесного сигнала)")
        print_elementary(r["elementary"])
        sd = r["standing"]
        print(f"   СТОЯ: ход тела p90 {sd['p90']:.2f} м/с на {sd['n']} шагах мира стоя" if sd["n"] else "   СТОЯ: шагов стоя нет")
        tc_ = r["tact"]
        print(f"   ТАКТ: мира {r['world_s']:.0f} с за {r['wall_s']:.0f} с стенки · тонкий p90 {tc_['thin_p90']:.1f} мс · глаз p50 "
              f"{tc_['eye_p50']:.1f} мс · ночей на ходу {tc_['nights']} · мир кончился: {tc_['end']}")
        ha = r["hands"]
        print(f"   РУКИ: колесо держится {ha['held'] * 100:.0f}% тиков · трогается {ha['acts_per_min']:.1f} раз в минуту")
        for msg, resp, wdt, sdt, theme in r["talk"]:
            print(f"   РАЗГОВОР НА ХОДУ: «{msg}» → «{resp[:220]}» · {wdt:.0f} с стенки, мир прожил {sdt:.1f} с · тема: {theme or '—'}")
        if r["condition"] == "substrate" and r["story"]:
            print("   рассказ прогона, окнами по 10 с мира:")
            for w in r["story"]:
                who = " ".join(f"{k} {v * 100:.0f}%" for k, v in sorted(w["why"].items(), key=lambda kv: -kv[1]))
                off = (f" · от оси полосы {w['lane'][0]:.1f} м (макс {w['lane'][1]:.1f}; в {ON_ROAD_M} м "
                       f"{w['lane'][2] * 100:.0f}%)" if "lane" in w else "")
                hits = " ".join(f"{k} {v}" for k, v in w["hits"].items() if v)
                back = f" · пятится {w['back'] * 100:.0f}%" if w["back"] else ""
                print(f"      {w['t']:4.0f}…{w['t'] + 10:<4.0f} вёл: {who:32s} ход {w['v']:4.1f} м/с · педаль {w['pedal']:+.2f}"
                      f"{back} · место {w['place']}{off}{' · ' + hits if hits else ''}")
        if r["error_tb"]:
            print("   первая ошибка прогона (где):\n" + "\n".join("      " + l for l in str(r["error_tb"]).strip().splitlines()[-8:]))
    if {"autopilot", "substrate"} <= by.keys():
        a, s = by["autopilot"], by["substrate"]
        # ⊙ судья — БОЛЬ (факт мира) · ТЕМП ПО ПОЗЕ МИРА: по обоим автопилот не хуже субстрата. Собственные чтения субстрата
        #   (неожиданность на ходу, темп тела, объяснённое) — рядом, без бара: судья, кормящийся каналом подсудимого, не судья
        ok_pain = a["hits_per_min"] <= s["hits_per_min"]
        ok_pace = a["world_pace"] >= s["world_pace"]
        ok = ok_pain and ok_pace
        print(f"⇒ автопилот против субстрата: боль {a['hits_per_min']:.2f} против {s['hits_per_min']:.2f} удара/мин "
              f"[{'PASS' if ok_pain else 'FAIL'}] · темп мира {a['world_pace']:.3f} против {s['world_pace']:.3f} "
              f"[{'PASS' if ok_pace else 'FAIL'}] (неожиданность на ходу {a['surprise_move']:.4f} против "
              f"{s['surprise_move']:.4f}, без бара) — "
              f"{'СУДЬЯ РАЗЛИЧАЕТ' if ok else '⊗ судья не различает прожитое'}")
        print(f"   чтения органа (без бара): темп тела {a['pace']:.3f} против {s['pace']:.3f} · объяснено {a['explained']:.3f} "
              f"против {s['explained']:.3f}")
    if "standing" in by:
        st = by["standing"]
        print(f"⇒ тёмная комната: неожиданность {st['surprise']:.4f} при темпе {st['pace']:.3f} — "
              f"одной неожиданностью судить нельзя, судья есть ПАРА")
    print("=" * 96)
    verdict = 0
    if "d" in by.get("autopilot", {}):
        verdict = 0 if report_d(by["autopilot"]["d"]) else 1
        print("=" * 96)
    return verdict


if __name__ == "__main__":
    sys.exit(main())
