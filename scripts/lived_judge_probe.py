"""lived_judge_probe — ② СУДЬЯ ВОЖДЕНИЯ ЕСТЬ ПРОЖИТОЕ, и он обязан различать три способа прожить.

⊗ Вычисленный курс на точку впереди построен и снесён 08-31 как чужая математика (`planning/rejected.md`): зелёный по всем чтениям — и не вопрос субстрата. Здесь судья собран ТОЛЬКО из того,
что субстрат прожил сам, и ни одна величина не берётся у геометрии мира:

  неожиданность   `InnerEye.step` — чего поле, перенесённое ходом мира, НЕ объяснило в прямом взгляде
                  кадра — с КАЖДОГО шага мира (обёртка `Vision.see`: живьём шаг делает выбор взгляда
                  парво, а скан идёт не на каждом тике); ⊗ по фиксациям — нет: там тонкое необъяснено
                  по построению, и 09-02 это дало ≈ 1 у всех троих
  невязка акта    |объявленный поворот − ход, прочитанный из биения| (рад) — «ждал X, мир сдвинулся Y»;
                  пока тело поворот не объявляет — пусто, и это честно
  темп            ход тела (поток земли, `Body.flow`) в доле проектного
  вестибуляр      |g_lon| · |g_lat| · |yaw_rate| — закон источника, датчик, не арифметика
  боль            касания (виды — лог позы хоста) в минуту

⚠ ПРЕ-РЕГИСТРАЦИЯ (09-13, после первого прогона трёх условий по 300 с): неожиданность по ВСЕМ кадрам судьёй быть
  не может — субстрат-блуждание бьётся 21 раз в минуту и стоит у стены (темп 0.163), а стоящему миру удивляться нечему:
  0.1535 против 0.1724 у автопилота, «судья не различает». Прибор мерил не ту величину, чем живёт вождение: судья есть
  ТРОЙКА (неожиданность НА ХОДУ · темп · удары в минуту) — автопилот обязан быть не хуже субстрата по всем трём, и руль
  (6) судится тем же: с прайором маршрута темп выше и ударов меньше, чем у блуждания, при неожиданности на ходу не выше.
  `CL_ONLY` принимает список через запятую (`autopilot,substrate`), `CL_CHAIN=1` держит один субстрат на все условия.
⚠ ПРЕ-РЕГИСТРАЦИЯ (09-13, вечер, после цепочки автопилот → субстрат на одном субстрате): и тройка не различила —
  свои чтения субстрата ВРУТ под ударами: таран стены читается потоком как наплыв («ход» — темп 1.115 у субстрата против
  0.424 у автопилота), объяснённое у стены высоко (мир стал больше — и это предсказуемо). Различила только боль: 0.40 против
  21.8 ударов в минуту. ⇒ судья пере-собран: БОЛЬ — ПЕРВЫЙ КАНАЛ (факт мира от хоста); ТЕМП МИРА — по логу позы хоста
  (ход кузова, дар судьи, — не чтение субстрата); НЕОЖИДАННОСТЬ НА ХОДУ — на шагах, где ХОД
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
работу субстрата, а не синхронизацию времени). Мир судьи ЖДЁТ глаз (`FreeRun(waits=True)`: следующий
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
⚠ ПЕРЕ-РЕГ. 10-15, клетки места (ям мест больше нет — `memory/places`): пороги ⑥ ⑦ те же, величины — клеток.
  ⑥ «место» — клетка, где тело на виде (`where()[0]`); мест на ≥ 2 кругах — клеток, где тело было на видах двух кругов ·
     каждый круг после первого рождает не больше трети клеток первого (рождённые — номера клеток по шагам). Без бара: клеток
     за круг, доля видов, узнанных клетками прежних кругов, невязка возврата и путь круга.
  ⑦ на КАЖДОМ узнанном виде после первого круга (и в хвосте за последней отметкой круга) орган называет клетку, что ждётся
     следом (`PlaceFloor.ahead`); попадание — она же узнана на следующем виде; молчание — промах; случай — одна из клеток,
     которые орган держит. Меньше 5 узнанных видов — не судится.

⚠ ПРЕ-РЕГИСТРАЦИЯ (10-14). Телеметрия судьи — лог позы хоста у КАЖДОГО условия (ход, тангаж и крен кузова, виды касаний,
  применённые руль, педаль и передача, час публикации пары); кольцо тела несёт только чувства и счёт касаний. ЭЛЕМЕНТАРНО
  печатает «подвешен миром» порознь от стоянки: эпизод покоя в 1 см, где газ ≥ ½ прожит ≥ 1 с и вперёд, и назад (B: 125.9 с,
  стоянка 129.6 → 3.7 с; A: 0). ТАКТ ГЛАЗА делит стенку глаза на ожидания замков (ядро · тело/путь) и свою работу; рендер
  мира — от «глаз взял» кадра до публикации следующей пары; правило — в `tact`. Сырьё ноги: лог позы · `_steps.pkl` ·
  `_tact.pkl` (строка «сырьё ноги»).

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
#: проектный ход — единица темпа судьи (≈ 30 км/ч); телу не дан
V_DESIGN_MS = 8.3
TURN_DEG_S = 5.0        # «тело повернуло»: истинная скорость курса на интервале шага (объявлено до прогона 1)
TRUTH_AGREE_DEG = 0.5   # поза и гироскоп мира согласны на интервале шага (чисто: 0.03°, p90 0.11°); дальше — авария


def lived_step(m) -> tuple:
    """ПРОЖИТОЕ ШАГА ПОЛЯ — прибор снаружи, по выходам поля снимка мига `m` (`InnerEye`): поворот мира в системе головы —
    ход держимого без стабилизатора (`held_shift` − `slip`); объяснено — 1 − необъяснённое × телесный угол видимых клеток
    (как ④). Шаг саккады не судил — (nan, nan)."""
    if m["saccade"]:
        return np.full(2, np.nan), float("nan")
    fld = m["field"]
    a = fld._area[:, None] * np.asarray(m["sight"].seen, dtype=bool)
    tot = float(a.sum())
    ex = 1.0 - float((np.asarray(fld.unexplained, dtype=float) * a).sum()) / tot if tot > 0.0 else 0.0
    return np.asarray(fld.held_shift() - fld.slip, dtype=float), ex


def record_steps(rt, sim) -> list:
    """СЫРЬЁ ЖИВОГО ТРАКТА НА КАЖДЫЙ ШАГ МИРА — обёртки мига глаза, один прибор на живой мир и на запись (09-12, `record_judge
    lived`): чтение тела шагом (`Head.feel`: поворот и время, съеденные шагом) → взгляд ⊕ шаг поля (`Vision.see`: свой ход
    головы, снимок мига) → память мига (`ThingFloor.moment`: тело шагнуло, файлы поехали, путь лёг) → метки взгляда
    (`Marks.carry`: до и после). `sim` — время кадра, который несёт шаг (живьём — время пары, на записи — время кадра
    записи). На шаг: время кадра · поворот, съеденный шагом у каналов тела · прочитанный поворот · шаг пути · объяснённое
    (`lived_step`) · следы объектных файлов · метки осмотра до и после · время, съеденное шагом · место (⑥) · остаток по
    кольцам · набегание · поток земли."""
    steps: list = []
    held: dict = {}                         # метки осмотра по id: ссылка держит id уникальным
    # вид места прошлого снимка (ссылка держит его тождество: сменилось — был вид, ⑥ ⑦) · шея прошлого шага · взятое тела,
    #   свой ход и снимок шага · строка шага
    last = {"view": None, "neck": None, "took": None, "own": None, "m": None, "row": None}
    _feel, _see, _moment, _carry = rt.head.feel, rt.vision.see, rt.thing.moment, rt.gaze.marks.carry

    def feel(took, law):
        last["took"] = took                                      # поворот и время, съеденные шагом (`Body.take`)
        return _feel(took, law)

    def see(*a, **kw):
        m = _see(*a, **kw)
        last["own"], last["m"] = a[5], m                         # свой ход головы (`Head.feel`) — шестой вход взгляда
        return m

    def moment(*a, **kw):
        own, m = last["own"], last["m"]
        took = last["took"]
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
        # ⊙ МЕСТО НА ЭТОМ ШАГЕ (09-12, ⑥; пере-рег. 10-15 — клетки места): снимок после последнего вида — номер следующей
        #   клетки (сколько рождено), клетка, где тело, узнана ли, где тело по своей одометрии, был ли вид с прошлого снимка
        #   (вид места сменил тождество), сколько клеток орган держит — пишет их узнавание, шаг мира лишь снимает
        pl = rt.place
        here, view = pl.where()[0], pl._prev
        viewed = view is not last["view"]
        last["view"] = view
        known = (wi := pl.where_am_i()) is not None and bool(wi[0])
        # ⊙ ЧТО ВПЕРЕДИ (09-13, роадмап 4, ⑦; пере-рег. 10-15): на каждом узнанном виде орган называет клетку, что ждётся
        #   следом, — тот же `ahead`, что ждёт взгляд; судится против клетки, узнанной на следующем виде.
        #   ⊗ `ahead_probe` на грубом захвате маршрута (5 к/с, 2 ямы на круг) не задавал ни одного вопроса — грань мест есть
        #   грань живого мира, и вопрос живёт у его судьи.
        ahead = pl.ahead() if viewed and known else None
        place = (int(pl._cells.next), here, known, float(body.x), float(body.y), float(body.heading), ahead, viewed,
                 int(pl._cells.n))
        # ⊙ ОСТАТОК ПО КОЛЬЦАМ (09-14, роадмап 2 — прибор без бара): объяснено по полосам самой сетчатки — фовея ·
        #   окрестность · периферия, долей телесного угла, как ④; куда уходит периферия, среднее по клеткам не говорит
        fld = m["field"]
        rings = None
        if fld.unexplained is not None and not m["saccade"]:   # магно молчало (саккада) — остатка не мерили
            from vision.eye import _BAND_EDGES as _BE
            _a = fld._area[:, None] * np.asarray(m["sight"].seen, dtype=bool)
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
        shift, ex = lived_step(m)
        last["row"] = [float(sim()), y0, -float(shift[0]) - dneck, _moved, ex, t.trace.copy(),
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
    rt.head.feel, rt.vision.see, rt.thing.moment, rt.gaze.marks.carry = feel, see, moment, carry
    return steps


def motor_read(rt) -> tuple:
    """Что прочли звенья тонкого такта — прибор снаружи, по выходам органов: (why — free: глаз читает · blind — нет; путь,
    как его прочли звенья: набегание 1/с, курс рад, газ, тормоз, открыто — или None)."""
    r = rt.path.reading

    def v(key, nd):
        return None if r is None or r[key] is None else round(float(r[key]), nd)
    pedal = rt.acts.pedal
    return ("blind" if v("loom", 3) is None else "free",
            None if r is None else (v("loom", 3), v("way", 4), round(max(0.0, pedal), 2), round(max(0.0, -pedal), 2),
                                    v("open", 2)))


class PlaceDiag(list):
    """Строки диагноза видов места ⊕ истина клеток; класс на уровне модуля — сырьё судьи пишется pickle."""
    true_pose: dict = {}


#: истина судьи «то же место»: клетка рождена не дальше `SAME_M` м от тела сейчас и курсом в `SAME_DEG`° (как у ям до 10-15)
SAME_M, SAME_DEG = 3.0, 30.0


def record_places(rt, truth, seed=None) -> list:
    """ДИАГНОЗ КАЖДОГО ВИДА МЕСТА (пере-рег. 10-15, клетки места; до того — старты ям 09-14). Вид — миг, на котором орган
    места взял вид (его вид сменил тождество: часы места свои, вид раз на высоту глаза хода); клетки, рождённые этим видом
    (номера [следующая до, следующая после)), получают ИСТИНУ судьи — позу мира сейчас (`truth()` → x, y, курс°, круг
    кадра, который читается; клетки помнят, где родились, — по позе судьи, не по одометрии). После вида снимается то, что
    орган отдаёт наружу: клетка, где тело (`where()[0]`), и узнана ли (`where_am_i()[0]`); рядом ли клетка ПРЕЖНЕГО круга
    (в `SAME_M` и `SAME_DEG` от позы сейчас; среди всех, что родились, и порознь — среди тех, что орган ещё держит) и где
    родилась клетка, где тело. Судит `report_places`. `seed` — истина клеток загруженной карты (номер клетки → поза),
    снятая тем же диагнозом на круге, где они родились: номера клеток переживают связку."""
    diag = PlaceDiag()
    true_pose: dict = dict(seed or {})       # номер клетки → (x, y, курс, круг) по истине судьи
    pl = rt.place
    _pm = pl.moment

    def off(tp, tx, ty, tyaw) -> float:
        """Сколько от позы `tp` до тела сейчас, м; курс дальше `SAME_DEG` — бесконечность."""
        return (float(np.hypot(tp[0] - tx, tp[1] - ty)) if abs((tp[2] - tyaw + 180.0) % 360.0 - 180.0) < SAME_DEG
                else float("inf"))

    def place_moment(f, walked, surprise, when):
        tx, ty, tyaw, lap = truth()
        view, n0, held = pl._prev, pl._cells.next, set(pl._cells.ids.tolist())
        out = _pm(f, walked, surprise, when)
        if pl._prev is view:                         # вида не было: клетка лишь держится
            return out
        for k in range(n0, pl._cells.next):
            true_pose[k] = (tx, ty, tyaw, int(lap))
        near = near_held = float("inf")              # ближайшая клетка прежнего круга: среди рождённых · среди держимых
        for k, tp in true_pose.items():
            if tp[3] < int(lap):
                dd = off(tp, tx, ty, tyaw)
                near = min(near, dd)
                if k in held:
                    near_held = min(near_held, dd)
        here = pl.where()[0]
        wi = pl.where_am_i()
        tp = true_pose[here] if here is not None and here in true_pose else None
        diag.append({"lap": int(lap), "here": here, "known": wi is not None and bool(wi[0]), "born": pl._cells.next - n0,
                     "near": near, "near_held": near_held, "here_lap": None if tp is None else int(tp[3]),
                     "here_d": None if tp is None else off(tp, tx, ty, tyaw)})
        return out
    pl.moment = place_moment
    diag.true_pose = true_pose                # истина клеток — сеять диагнозу загруженной карты
    return diag


def report_places(diag: list) -> dict:
    """Виды места по кругам против истины судьи. Судимый вид — рядом (`SAME_M`, `SAME_DEG`) родилась клетка ПРЕЖНЕГО круга;
    попадание — узнана клетка прежнего круга, рождённая рядом с телом сейчас · чужая — узнана клетка прежнего круга, а
    рождена дальше (или истины у неё нет) · новое — не узнано (вербована клетка), хотя прежняя рядом; узнанная клетка своего
    круга — печать. Печать — прибор: видов · узнано · родилось клеток;
    из судимых — у скольких рядом лишь клетки, ушедшие ночью. Отдаёт классы по кругам — судьи считают от них, а не вторым
    классификатором. → {круг: {hit, wrong, new, judged}}."""
    if not diag:
        print("   виды места: нет записей — диагноз не снят")
        return {}
    print(f"   виды места (истина — клетка прежних кругов в {SAME_M:.0f} м и {SAME_DEG:.0f}°): круг → видов · узнано · "
          "родилось клеток · судимых → попадание · чужая · новое")
    out = {}
    for lap in sorted({d["lap"] for d in diag}):
        rows = [d for d in diag if d["lap"] == lap]
        judged = [d for d in rows if d["near"] <= SAME_M]
        hit = sum(1 for d in judged if d["known"] and d["here_d"] is not None and d["here_d"] <= SAME_M
                  and d["here_lap"] is not None and d["here_lap"] < lap)          # узнана клетка ПРЕЖНЕГО круга
        own = sum(1 for d in judged if d["known"] and d["here_lap"] is not None and d["here_lap"] >= lap)   # своего круга
        wrong = sum(1 for d in judged if d["known"]) - hit - own
        new = sum(1 for d in judged if not d["known"])
        gone = sum(1 for d in judged if d["near_held"] > SAME_M)
        J = max(len(judged), 1)
        print(f"      круг {lap}: видов {len(rows)} · узнано {sum(1 for d in rows if d['known'])} · родилось клеток "
              f"{sum(d['born'] for d in rows)} · судимых {len(judged)} → попадание {hit} ({hit / J:.0%}) · чужая {wrong} "
              f"({wrong / J:.0%}) · новое {new} ({new / J:.0%}) · узнана клетка своего круга {own} · рядом лишь ушедшие "
              f"ночью {gone}")
        out[int(lap)] = {"hit": hit, "wrong": wrong, "new": new, "judged": len(judged)}
    return out


class _Dump:
    """ЧТО ПАРВО ВЗЯЛ ЖИВЬЁМ — записью вида записей media: frames · frames_right · poses (`POSE_COLS`; истина x·y·yaw, ход,
    тангаж, крен, применённые руль и педаль — из лога позы хоста по ближайшему времени мира кадра, круг — правилом возврата
    к старту; тело — из закона кадра) · times · optics (поле глаза · разворот глаз наружу — закон кадра) · body (полуширина).
    Пишется в память диска сразу (memmap), режется по числу взятых кадров в конце."""

    def __init__(self, name: str, seconds: float):
        import numpy as _np
        self.name, self.cap, self.k = str(name), int(seconds * 20.0) + 20, 0
        self.dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", self.name)
        self.tmp = os.path.join(self.dir, ".tmp")
        os.makedirs(self.tmp, exist_ok=True)
        self.frames = self.rights = None
        self.optics = None                                           # оптика пары (`optics.npy`)
        self.half = None                                             # полуширина кузова, м (`body.npy`)
        self.law = _np.zeros((self.cap, 6))                          # t · g_lat · g_lon · yaw_rate · eye_h · neck

    def take(self, frame, right, law: dict) -> None:
        """Кадр пары ⊕ закон кадра: то, что живьём вошло в глаз; истину мира судье даёт лог позы хоста."""
        import numpy as _np
        if self.k >= self.cap:
            return
        # запись — светом дома (RGB), как у записей media: кольцо везёт кадр движка как есть (`law["planes"]`)
        rgb = [law["planes"].index(c) for c in "RGB"]
        f, right = _np.asarray(frame)[..., rgb], _np.asarray(right)[..., rgb]
        if self.frames is None:
            shape = (self.cap,) + tuple(f.shape)
            self.frames = _np.lib.format.open_memmap(os.path.join(self.tmp, "frames.npy"), mode="w+", dtype=_np.uint8, shape=shape)
            self.rights = _np.lib.format.open_memmap(os.path.join(self.tmp, "frames_right.npy"), mode="w+", dtype=_np.uint8, shape=shape)
            # оптика пары — закон записи ⊕ сдвиг чувств к кадру: хост кладёт к кадру чувства его тика — 0
            self.optics = (float(law["fov_deg"]), float(law["toe"]), 0.0)
            self.half = float(law["half"])
        self.frames[self.k] = f.astype(_np.uint8)
        self.rights[self.k] = _np.asarray(right).astype(_np.uint8)
        self.law[self.k] = (float(law["t"]), float(law["g_lat"]), float(law["g_lon"]), float(law["yaw_rate"]),
                            float(law["eye_h"]), float(law["neck"]))
        self.k += 1

    def finish(self, P) -> None:
        """`P` — лог позы хоста, по времени (`pose_rows`)."""
        import math
        import shutil
        import numpy as _np
        from world.record import POSE_COLS, POSE_N
        k = self.k
        if k == 0 or self.frames is None or len(P) < 2:
            print(f"   [dump {self.name}] нечего писать: кадров {k}, строк лога позы {len(P)}")
            return
        law = self.law[:k]
        pt = P[:, 1]
        j = _np.clip(_np.searchsorted(pt, law[:, 0]), 1, len(pt) - 1)
        j = _np.where(_np.abs(pt[j - 1] - law[:, 0]) < _np.abs(pt[j] - law[:, 0]), j - 1, j)
        miss = float(_np.abs(pt[j] - law[:, 0]).max())
        LAP_R, LAP_AWAY, LAP_MIN_M = 8.0, 50.0, 100.0                     # правило круга записей
        poses = _np.zeros((k, POSE_N + 1))
        lap, far, start, s_at, travelled, prev = 0, False, None, 0.0, 0.0, None
        for i in range(k):
            row = P[j[i]]
            x, y, yaw = float(row[2]), float(row[3]), float(row[4])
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
            # x · y · yaw · круг · ход · тангаж · крен · eye_h · руль · педаль · g_lat · g_lon · yaw_rate ⊕ шея
            poses[i] = (x, y, yaw, lap, row[11], row[12], row[13], law[i, 4], row[14], row[15],
                        law[i, 1], law[i, 2], law[i, 3], law[i, 5])
        assert tuple(POSE_COLS[-3:]) == ("g_lat", "g_lon", "yaw_rate"), POSE_COLS
        for name, arr in (("frames", self.frames), ("frames_right", self.rights)):
            dst = _np.lib.format.open_memmap(os.path.join(self.dir, name + ".npy"), mode="w+", dtype=arr.dtype,
                                             shape=(k,) + arr.shape[1:])
            for s in range(0, k, 64):
                dst[s:s + 64] = arr[s:min(s + 64, k)]
            dst.flush()
            del dst
        _np.save(os.path.join(self.dir, "optics.npy"), _np.asarray(self.optics, dtype=float))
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


class _Thread(threading.local):
    """Что несёт поток прибора: время и номер кадра, который он ведёт, и открытые записи ожиданий замков (None — закрыта)."""
    sim = float("nan")
    seq = -1
    core = None
    link = None


class _TimedLock:
    """Замок, что меряет ожидание захвата: ждал — в открытую запись зовущего потока (`tl.<key>`), если она открыта. Всякий
    пользователь берёт замок в час вызова (`with rt._core`, `Body._locked`, `with self._lock` пути) — подмена на ногу его
    ловит; после ноги на место ложится сам замок."""

    def __init__(self, lock, tl: _Thread, key: str):
        self._lock, self._tl, self._key = lock, tl, key

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        t0 = time.perf_counter()
        got = self._lock.acquire(blocking, timeout)
        waits = getattr(self._tl, self._key)
        if waits is not None:
            waits.append(time.perf_counter() - t0)
        return got

    def release(self) -> None:
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc) -> bool:
        self.release()
        return False


def pose_rows(pose_log: str):
    """Лог позы хоста (19 столбцов, `world/carla_host`) → строки по времени; пустой — ни одной строки."""
    if not os.path.exists(pose_log) or os.path.getsize(pose_log) == 0:
        return np.zeros((0, 19))
    P = np.loadtxt(pose_log, delimiter=",", ndmin=2)
    return P[np.argsort(P[:, 1], kind="stable")]


def at_rows(P, ts, col: int, tol: float = 0.025):
    """Столбец `col` лога позы в ближайшей по времени строке к каждому `ts`; дальше `tol` с — nan."""
    ts = np.asarray(ts, dtype=float)
    if len(P) < 2:
        return np.full(ts.shape, np.nan)
    t = P[:, 1]
    j = np.clip(np.searchsorted(t, ts), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - ts) < np.abs(t[j] - ts), j - 1, j)
    return np.where(np.abs(t[j] - ts) <= tol, P[j, col], np.nan)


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
    import pickle
    import tempfile
    from collections import Counter
    _wait_carla(PORT)
    from house.runtime import Runtime
    from world.carla_host import HIT_TOUCH
    from world.drive_ring import S_SIM_TIME
    from world.sources import FreeRun
    # ⊙ лог позы хоста — у каждого условия: истина судьи (поза, ход, тангаж и крен кузова, виды касаний, применённый акт,
    #   час публикации пары); тело его не видит
    pose_log = os.path.join(tempfile.gettempdir(), f"baddle_lived_pose_{os.getpid()}_{condition}.csv")
    os.environ["BADDLE_POSE_LOG"] = pose_log
    if condition == "autopilot":
        os.environ["BADDLE_AUTOPILOT"] = "1"
    else:
        os.environ.pop("BADDLE_AUTOPILOT", None)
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
    _unwrapped = (rt.thin, rt.see, rt.live, rt.head.feel, rt.vision.see, rt.thing.moment, rt.gaze.marks.carry, rt.sleep)
    _locks = (rt._core, rt.body._lock, rt.path._lock)

    def unwrap() -> None:
        """Обёртки и замки этого условия — на место (замки — сами, по тождеству)."""
        (rt.thin, rt.see, rt.live, rt.head.feel, rt.vision.see, rt.thing.moment, rt.gaze.marks.carry,
         rt.sleep) = _unwrapped
        rt._core, rt.body._lock, rt.path._lock = _locks
    # ⊙ 09-15: часы субстрата держит мир — тонкий путь отдаёт полю веры время мира каждого кадра (`FreeRun._loop` → `live`);
    #   ⊗ прежде рядом с часами мира судьи, который ждёт глаз, шёл поток такта стенки
    rec = {"surprise": [], "explained": [], "act_res": [], "g_lon": [], "g_lat": [], "step_pace": [], "step_t": [],
           "yaw": [], "ticks": 0, "thick": 0, "t0": None, "steps": [], "why": Counter(), "motor_trace": [],
           "story": [], "nights": 0, "g_vert": [], "eye_h": [],
           # ⊙ ТАКТ (роадмап III · 6; M1 10-14): тонкий такт, миг глаза с ожиданиями замков, шаг среды, час «глаз взял»
           "thin": [], "eye": [], "live": [], "taken": {}}
    _sleep = rt.sleep

    def _counted_night():
        rec["nights"] += 1
        return _sleep()
    rt.sleep = _counted_night
    dumps = {"autopilot": DUMP, "substrate": f"{DUMP}_own"} if DUMP else {}
    dump = _Dump(dumps[condition], SECONDS) if condition in dumps else None   # что взял парво — записью (3); стоя — нет
    tl = _Thread()                          # время и номер кадра, который несёт этот поток; открытые записи ожиданий
    rt._core = _TimedLock(_locks[0], tl, "core")
    rt.body._lock, rt.path._lock = _TimedLock(_locks[1], tl, "link"), _TimedLock(_locks[2], tl, "link")
    rec["steps"] = record_steps(rt, lambda: tl.sim)

    _vsee = rt.vision.see

    def vsee(*a, **kw):
        m = _vsee(*a, **kw)
        own = a[5]                                                          # свой ход головы (`Head.feel`)
        at, body, sac = own["when"], rt.body, bool(m["saccade"])
        shift, ex = lived_step(m)
        # шаг, где магно молчало (саккада), неожиданности не мерил
        rec["surprise"].append(float("nan") if sac else float(m["surprise"]))
        # чтение органа — темп тела: поток земли в доле проектного хода (метры и проектный ход знает прибор)
        rec["step_pace"].append(float(body.flow) * float(rt.law["eye_h"]) / V_DESIGN_MS
                                if body.flow == body.flow else float("nan"))
        rec["step_t"].append(float(at))                                     # ход мира шага — по логу позы после ноги
        rec["explained"].append(ex)
        # сколько лестница поля дочитала сверх объявленного телом поворота головы — прибор судьи, не чтение органа
        _turn = own["turn"]
        if not sac:
            rec["act_res"].append(float(np.hypot(shift[0] + _turn[0], shift[1] + _turn[1])))
        rec["thick"] += 1
        return m
    rt.vision.see = vsee

    _thin, _see, _live = rt.thin, rt.see, rt.live

    def thin(law, touch, dt):
        t0 = time.perf_counter()
        m = _thin(law, touch, dt)
        rec["thin"].append((tl.seq, t0, time.perf_counter() - t0))
        if rec["t0"] is None:
            rec["t0"] = time.time()
        rec["ticks"] += 1
        rec["g_lon"].append(abs(float(law["g_lon"])))
        rec["g_lat"].append(abs(float(law["g_lat"])))
        rec["yaw"].append(abs(float(law["yaw_rate"])))
        rec["g_vert"].append((tl.sim, float(law["g_vert"]), float(law["gravity"])))     # P0c: вертикаль отолита
        rec["eye_h"].append(float(law["eye_h"]))
        why, field = motor_read(rt)                                                      # ⊙ руль: читал ли глаз (6)
        rec["why"][why] += 1
        # место рассказа — клетка, которой тело себя узнало (не узнано — нет): положение на маршруте порядком клеток
        _wi = rt.place.where_am_i()
        rec["story"].append((tl.sim, why, float(m["throttle"]),
                             rt.place.where()[0] if _wi is not None and _wi[0] else None, bool(rt.head.back)))
        _b = rt.body
        rec["motor_trace"].append((tl.sim, m["steer"], m["throttle"], why,
                                   # путь, как его прочли звенья: набегание стоящего (1/с), куда тело идёт (рад),
                                   #   газ, тормоз, открыто
                                   field,
                                   # поза тела (высот глаза) и его поток земли (1/с)
                                   (float(_b.x), float(_b.y), float(_b.heading), float(_b.flow)),
                                   float(law["g_lat"]), bool(touch),
                                   # цепь «глаз → шея → руки» порознь: где голова, куда смотрит глаз (в голове), тяга шеи
                                   (float(law["neck"]), rt.gaze.hold["dir"], m["neck"],
                                    # продольный бросок тика и прожитые усиления рук и ног — когда звено себя узнало
                                    float(law["g_lon"]), rt.acts._gain("steer")),
                                   # наклон тела: канал тангажа (рад/с) и свой интеграл каналов (рад); поза кузова — лог позы
                                   (float(law["pitch_rate"]), float(_b.pitch_sum))))
        if condition == "standing":
            # зажим ЗАМЕРА: тело стоит (колесо и педаль держит мир), глаз и голова живут — шея и наклон тянут свои тяги
            return {**m, "steer": 0.0, "throttle": 0.0}   # долгий тормоз на месте мир обратил бы в задний ход
        return m

    def see(frame, frame_right, law, dt):
        if dump is not None and frame_right is not None:
            dump.take(frame, frame_right, law)
        tl.core, tl.link = [], []
        t0 = time.perf_counter()
        try:
            return _see(frame, frame_right, law, dt)
        finally:
            rec["eye"].append((tl.seq, t0, time.perf_counter() - t0, sum(tl.core), sum(tl.link)))
            tl.core = tl.link = None

    def live_(dt):
        tl.core = []
        t0 = time.perf_counter()
        try:
            return _live(dt)
        finally:
            rec["live"].append((t0, time.perf_counter() - t0, sum(tl.core)))
            tl.core = None
    rt.thin, rt.see, rt.live = thin, see, live_

    # ⊙ МИР СУДЬИ ЖДЁТ ГЛАЗ (09-11): прожитое не зависит от того, как быстр компьютер; длительность — секунды мира
    run = FreeRun(rt, duration_s=SECONDS, fps=20.0, waits=True, spawn=SPAWN, carla_port=PORT)
    _lat, _latr, _taken = run.ring.latest, run.ring.latest_right, run.ring.mark_taken

    def latest(after):
        s = _lat(after)
        if s is not None:
            tl.sim, tl.seq = float(s["meta"][S_SIM_TIME]), int(s["seq"])
        return s

    def latest_right(after, copy):
        p = _latr(after, copy)
        if p is not None:
            tl.sim = float(p["sim_time"])
        return p

    def mark_taken(seq):
        rec["taken"][int(seq)] = time.perf_counter()       # глаз взял кадр — мир рендерит следующий
        _taken(seq)
    run.ring.latest, run.ring.latest_right, run.ring.mark_taken = latest, latest_right, mark_taken
    run.start()
    talk = []
    if os.environ.get("CL_TALK") and condition == "substrate" and rt.llm_gateway.active():
        def _talk():
            """Рот говорит, пока тело едет: ход за ходом, пока мир живёт."""
            while run.is_alive() and run.frames <= 3:
                time.sleep(0.5)
            for msg in TALK:
                if not run.is_alive():
                    break
                s0, w0 = float(run.sim_time), time.time()
                resp, _rid, _ln = rt.chat(msg)
                talk.append((msg, (resp or "").strip(), time.time() - w0, float(run.sim_time) - s0,
                             " ".join(str(x) for x in (rt.theme() or []))))
                if rt.voice_thread is not None:
                    rt.voice_thread.join(timeout=60)
        threading.Thread(target=_talk, name="talk", daemon=True).start()
    t0 = time.time()
    while time.time() - t0 < 90 and not (run.is_alive() and run.frames > 3):
        if run.error:
            break
        time.sleep(0.5)
    if run.error:
        run.stop()
        unwrap()
        raise RuntimeError(f"[{condition}] мир не поднялся: {run.error}")
    t1 = time.time()
    while time.time() - t1 < WALL_CAP_S and run.is_alive():      # прогон сам кончается на `duration_s` мира
        time.sleep(0.5)
    run.stop()
    unwrap()
    wall = max(1e-6, (time.time() - rec["t0"]) if rec["t0"] else 1e-6)
    world_s = max(1e-6, float(run.sim_time))
    # ⊙ ТЕМП МИРА — по логу позы хоста (10-14; до того — ход ×2.6 в мете кольца тела): ход шага — строка лога, ближайшая
    #   по времени кадра шага; касания — строки с видами
    P = pose_rows(pose_log)
    rec["step_world_pace"] = at_rows(P, rec["step_t"], 11) / V_DESIGN_MS
    K = P[P[:, 17] != 0][:, [1, 17]]                                       # (время, виды касаний)
    hits = int(np.count_nonzero(K[:, 1].astype(int) & HIT_TOUCH))
    _wp = rec["step_world_pace"]
    _su = np.asarray(rec["surprise"], dtype=float)
    _mv = _wp > 0.1                                                          # ход — по позе мира, не по чтению органа
    if dump is not None:
        dump.finish(P)
    steps_pkl, tact_pkl = pose_log[:-4] + "_steps.pkl", pose_log[:-4] + "_tact.pkl"
    with open(steps_pkl, "wb") as f:                        # сырьё: переигровка судьи офлайн — секунды
        pickle.dump(rec["steps"], f)
    with open(tact_pkl, "wb") as f:                         # сырьё такта: стенки, ожидания замков, «глаз взял»
        pickle.dump({k: rec[k] for k in ("thin", "eye", "live", "taken")}, f)
    print(f"   сырьё ноги: {pose_log} · {steps_pkl} · {tact_pkl}", flush=True)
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
           "world_pace": float(np.mean(P[:, 11])) / V_DESIGN_MS if len(P) else float("nan"),
           "g_lon": float(np.mean(rec["g_lon"])) if rec["g_lon"] else float("nan"),
           "g_lat": float(np.mean(rec["g_lat"])) if rec["g_lat"] else float("nan"),
           "yaw": float(np.mean(rec["yaw"])) if rec["yaw"] else float("nan"),
           "hits_per_min": 60.0 * hits / world_s, "wall_s": wall, "world_s": world_s,
           "why": dict(rec["why"]), "error_tb": run.error_tb,
           "turn_gain": (None if rt.acts._gain("steer") is None else round(rt.acts._gain("steer"), 4)),
           "turn_lag": (round(rt.acts._muscles["steer"].lag, 2) if "steer" in rt.acts._muscles else None),
           "talk": list(talk),
           "motor_trace": rec["motor_trace"],
           "touch": touches(K, world_s), "story": story(rec, P, K),
           "elementary": elementary(P),
           "standing": standing(rec),
           "hands": hands_acts(rec, world_s),
           "tact": tact(rec, run, world_s, P),
           "below": below_premise(rec, K, world_s)}
    out["d"] = judge_d(rec["steps"], P)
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


#: ПОДВЕШЕН МИРОМ (P4, 10-14 после ноги B) — физика, не правило водителя: свободная машина под газом ≥ ½ за секунду проходит
#:   ≥ ~1 м; стена держит одну передачу, геометрия под кузовом — обе (тяге нужна нагрузка на колесо). Эпизод покоя — строки в
#:   `HUNG_M` от своей первой; мир держит кузов, когда газ ≥ `HUNG_GAS` прожит ≥ `HUNG_PUSH_S` (суммой по эпизоду) и вперёд, и
#:   назад. Ни крена, ни разового газа: крен 5° даёт и колесо на бордюре под нагрузкой, разовый газ прощал любую стоянку
HUNG_M, HUNG_GAS, HUNG_PUSH_S = 0.01, 0.5, 1.0


def held_by_world(P) -> np.ndarray:
    """Строки лога позы, где кузов держит мир (`HUNG_*`): применённая педаль — столбец 15, задний ход — 16."""
    t, x, y, pedal, back = P[:, 1], P[:, 2], P[:, 3], P[:, 15], P[:, 16] > 0.5
    dt = np.diff(t, prepend=t[0])
    held = np.zeros(len(P), dtype=bool)
    i0 = 0
    for i in range(1, len(P) + 1):
        if i < len(P) and np.hypot(x[i] - x[i0], y[i] - y[i0]) <= HUNG_M:
            continue
        push = pedal[i0:i] >= HUNG_GAS
        fwd = float(dt[i0:i][push & ~back[i0:i]].sum())
        rev = float(dt[i0:i][push & back[i0:i]].sum())
        held[i0:i] = fwd >= HUNG_PUSH_S and rev >= HUNG_PUSH_S
        i0 = i
    return held


def elementary(P) -> dict:
    """СУДЬЯ ЭЛЕМЕНТАРНЫХ РЕАКЦИЙ (Игорь 09-23: «оно либо едет, и не важно, по полосам или нет, — главное, чтобы не
    сталкивалось с другими и поворачивало») по логу позы хоста (`pose_rows`): чем тело ударилось — другие (машины, люди) ·
    стоящее (дома, столбы) · бордюр (край дороги, событий); ехало ли — доля строк с ходом больше 1 м/с после первого хода и
    самая долгая стоянка после него (не тронулось — вся нога), с, — порознь от стоянок, где кузов держал мир (`held_by_world`: «подвешен миром», с);
    осталось ли на дороге — доля строк в `ON_ROAD_M` от оси ближайшей полосы; путь, м, и сколько повернуло, град. Без полос и
    без метров от учителя (⊗ до 09-23: изгиб судился выходом в 1.5 м от пути учителя и курсом в 15° от его курса — судья мерил
    подражание, а не езду). Рядом, истиной карты мира (в орган не идёт): по своей стороне — доля строк на дороге, где курс тела
    согласен с направлением ближайшей полосы (встречная — полоса против курса), вне перекрёстков (там полосы лежат
    крест-накрест); перекрёстки — каждый проход: когда вошло, с каким ходом, осталось ли на дороге в нём и `JUNC_AFTER_S` после,
    куда повернуло, на своей ли стороне вышло."""
    from world.carla_host import HIT_KERB, HIT_STATIC, HIT_VEHICLE, HIT_WALKER
    kinds = P[:, 17].astype(int)
    out = {"others": int(np.count_nonzero(kinds & (HIT_VEHICLE | HIT_WALKER))),
           "static": int(np.count_nonzero(kinds & HIT_STATIC)), "kerb": int(np.count_nonzero(kinds & HIT_KERB))}
    if len(P) < 3:
        return out
    t, x, y, v = P[:, 1], P[:, 2], P[:, 3], P[:, 11]
    held = held_by_world(P)
    go = np.flatnonzero(v > 1.0)
    stop, longest = 0.0, 0.0
    for k in range(int(go[0]) + 1 if go.size else 1, len(t)):     # после первого хода; не тронулось — вся нога
        stop = stop + (t[k] - t[k - 1]) if v[k] <= 1.0 and not held[k] else 0.0    # мир держал — не стоянка
        longest = max(longest, stop)
    out["moving"] = float((v[int(go[0]):] > 1.0).mean()) if go.size else 0.0
    out["stop_s"] = float(longest)
    out["hung_s"] = float(np.diff(t, prepend=t[0])[held].sum())
    out["on_road"] = float((P[:, 7] <= ON_ROAD_M).mean())
    out["path_m"] = float(np.hypot(np.diff(x), np.diff(y)).sum())
    out["turned_deg"] = float(np.degrees(np.abs(np.diff(np.unwrap(np.radians(P[:, 4])))).sum()))
    out["world_s"] = float(t[-1] - t[0])
    road = P[:, 7] <= ON_ROAD_M
    own = np.abs((P[:, 4] - P[:, 9] + 180.0) % 360.0 - 180.0) < 90.0
    axis = np.where(own, P[:, 9], P[:, 9] + 180.0)         # ось дороги по ходу тела: встречная полоса, развёрнутая к курсу
    junc = P[:, 10] > 0.5
    out["own_side"] = float(own[road & ~junc].mean()) if (road & ~junc).any() else float("nan")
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
    """Строки судьи элементарного: ЭЛЕМЕНТАРНО и ПЕРЕКРЁСТКИ — сводка и строка на каждый проход. Строк лога позы меньше
    трёх — ни одной."""
    if "moving" not in el:
        return
    print(f"   ЭЛЕМЕНТАРНО: другие {el['others']} · стоящее {el['static']} · бордюр {el['kerb']} · ехало "
          f"{el['moving'] * 100:.0f}% (самая долгая стоянка {el['stop_s']:.1f} с · подвешен миром {el['hung_s']:.1f} с) · "
          f"на дороге {el['on_road'] * 100:.0f}% · путь {el['path_m']:.0f} м · повернуло {el['turned_deg']:.0f}° · "
          f"мира {el['world_s']:.0f} с · по своей стороне {el['own_side'] * 100:.0f}%")
    js = el["junctions"]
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


def _pct(a, q: float) -> float:
    a = np.asarray(a, dtype=float)
    return float(np.percentile(a, q)) if a.size else float("nan")


def tact(rec: dict, run, world_s: float, P) -> dict:
    """Такт ноги, мс стенки: тонкий тик (тело и руль, `thin`) и миг глаза (кадр пары, `see`) — ТАКТ; ночей на ходу; почему мир кончился —
    ошибкой, сроком мира или страховкой стенки (`WALL_CAP_S`). ТАКТ ГЛАЗА (M1, 10-14): стенка глаза делится на ожидания замка
    ядра (`rt._core`), замков тела и пути (`Body`, `Cone`) и свою работу; рендер мира — от «глаз взял» кадра k до публикации
    пары k+1 хостом (`perf_counter` — одни часы QPC у хоста и сервера); стенка на тик — тонкие такты по стенке; шаг среды
    (`rt.live`) с его ожиданием ядра. Правило решения (пре-рег. 10-14): стадия «мир», если рендер p50 ≥ стенки глаза p50, иначе
    «глаз»; в глазу — «замок ядра», если его ожидание p50 ≥ ½ стенки p50, «замок тела/пути» — то же, «своя работа» — то же,
    иначе «не решено». Интервал публикации и разброс печатаются без бара: в мире, что ждёт глаз, он равен циклу глаза."""
    thin = np.asarray([w for _s, _t0, w in rec["thin"]], dtype=float) * 1000.0
    E = np.asarray(rec["eye"], dtype=float).reshape(-1, 5) * np.array([1.0, 1.0, 1000.0, 1000.0, 1000.0])
    wall, core, link = E[:, 2], E[:, 3], E[:, 4]
    L = np.asarray(rec["live"], dtype=float).reshape(-1, 3) * np.array([1.0, 1000.0, 1000.0])
    pub = dict(zip(P[:, 0].astype(int).tolist(), P[:, 18].tolist()))
    render = np.asarray([(pub[k + 1] - tk) * 1000.0 for k, tk in rec["taken"].items()
                         if k + 1 in pub and np.isfinite(pub[k + 1])], dtype=float)
    t0s = np.asarray([t0 for _s, t0, _w in rec["thin"]], dtype=float)
    per_tick = float((t0s[-1] - t0s[0]) / (len(t0s) - 1) * 1000.0) if len(t0s) > 1 else float("nan")
    pubs = P[:, 18][np.isfinite(P[:, 18])]
    eye = {"wall": (_pct(wall, 10), _pct(wall, 50), _pct(wall, 90)), "core": _pct(core, 50), "link": _pct(link, 50),
           "own": _pct(wall - core - link, 50), "render": _pct(render, 50), "per_tick": per_tick,
           "live": (_pct(L[:, 1], 50), _pct(L[:, 1], 90)), "live_core_p90": _pct(L[:, 2], 90),
           "publish": _pct(np.diff(np.sort(pubs)) * 1000.0, 50)}
    w50 = eye["wall"][1]
    eye["stage"] = ("мир" if eye["render"] >= w50 else "глаз" if eye["render"] < w50
                    else "не решено")                              # рендера нет — прибор не видел публикаций
    eye["inside"] = ("замок ядра" if eye["core"] >= 0.5 * w50 else "замок тела/пути" if eye["link"] >= 0.5 * w50
                     else "своя работа" if eye["own"] >= 0.5 * w50 else "не решено")
    return {"thin_p90": _pct(thin, 90), "eye_p50": w50, "nights": int(rec["nights"]),
            "end": str(run.error) if run.error else ("сроком" if world_s >= SECONDS - 1.0 else "страховкой стенки"),
            "eye": eye}


def print_tact(r: dict) -> None:
    """ТАКТ (строка судьи жизней, `lives_judge`) и ТАКТ ГЛАЗА с правилом решения."""
    tc = r["tact"]
    print(f"   ТАКТ: мира {r['world_s']:.0f} с за {r['wall_s']:.0f} с стенки · тонкий p90 {tc['thin_p90']:.1f} мс · глаз p50 "
          f"{tc['eye_p50']:.1f} мс · ночей на ходу {tc['nights']} · мир кончился: {tc['end']}")
    e = tc["eye"]
    print(f"   ТАКТ ГЛАЗА: стенка p10 {e['wall'][0]:.0f} · p50 {e['wall'][1]:.0f} · p90 {e['wall'][2]:.0f} мс · ждал ядро p50 "
          f"{e['core']:.0f} · ждал тело/путь p50 {e['link']:.0f} · своя работа p50 {e['own']:.0f} · рендер мира p50 "
          f"{e['render']:.0f} · стенка на тик {e['per_tick']:.0f} · live p50 {e['live'][0]:.0f} · p90 {e['live'][1]:.0f} "
          f"(ждал ядро p90 {e['live_core_p90']:.0f}) · публикация p50 {e['publish']:.0f} мс → стадия {e['stage']}; в глазу "
          f"{e['inside']}   (правило: мир, если рендер ≥ стенки глаза; в глазу — доля ≥ ½ стенки; публикация — без бара)")


def standing(rec: dict) -> dict:
    """Ход СТОЯЩЕГО тела (62): чтение тела на шагах мира, где поза мира стоит (ход мира < 0.05 м/с), м/с — девятый дециль и
    сколько таких шагов. Стоящее тело хода не читает (⊗ до 09-24: 0.5…0.8 м/с за фургоном — отолиты несли наклон дороги)."""
    p, w = np.asarray(rec["step_pace"], dtype=float), np.asarray(rec["step_world_pace"], dtype=float)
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


def below_premise(rec, K, world_s: float) -> dict:
    """P0c (пре-рег. 10-13): толчок снизу в свой вес (|g_vert − g| ≥ g) ловит ≥ 0.8 бордюров судьи (±0.3 с), ложных — вдали от
    бордюра и касания, сериями за 0.5 с — ≤ 1 в минуту мира; высота глаза закона — в ±5 % от 1.55 м. Бордюр легче веса тела —
    факт мира (Q8), не повод для бара. `K` — касания лога позы (время, виды)."""
    from world.carla_host import HIT_KERB, HIT_TOUCH
    gv = rec["g_vert"]
    over = [t for t, v, g in gv if abs(v - g) >= g]
    kerbs = [float(t) for t, k in K if int(k) & HIT_KERB]
    near = kerbs + [float(t) for t, k in K if int(k) & HIT_TOUCH]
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


def touches(K, world_s: float) -> dict:
    """Чем тело коснулось мира, событий в минуту мира, порознь: столкновение · бордюр · краска (без бара); `K` — касания
    лога позы (время, виды)."""
    from world.carla_host import HIT_KERB, HIT_PAINT, HIT_STATIC, HIT_VEHICLE, HIT_WALKER
    per = 60.0 / max(world_s, 1e-6)
    k = K[:, 1].astype(int)
    return {"collision": int(np.count_nonzero(k & (HIT_STATIC | HIT_VEHICLE | HIT_WALKER))) * per,
            "kerb": int(np.count_nonzero(k & HIT_KERB)) * per,
            "paint": int(np.count_nonzero(k & HIT_PAINT)) * per}


def story(rec: dict, P, K) -> list:
    """Рассказ прогона десятисекундными окнами мира: кто вёл · ход (лог позы) · педаль · место (узнанные клетки окна, первая и
    последняя) · сколько от оси полосы · чем коснулось. Уход с пути на десятой секунде виден строкой, а не разбором сырья на
    другой день."""
    from collections import Counter
    from world.carla_host import HIT_KERB, HIT_PAINT, HIT_STATIC, HIT_VEHICLE, HIT_WALKER
    st = rec["story"]
    if not st:
        return []
    t = np.array([r[0] for r in st], dtype=float)
    out = []
    for lo in np.arange(0.0, float(np.nanmax(t)) + 1e-6, 10.0):
        m = np.flatnonzero((t >= lo) & (t < lo + 10.0))
        if not m.size:
            continue
        why = Counter(st[i][1] for i in m)
        places = [st[i][3] for i in m if st[i][3] is not None]
        inw = (P[:, 1] >= lo) & (P[:, 1] < lo + 10.0)
        row = {"t": float(lo), "why": {k: v / m.size for k, v in why.items()},
               "pedal": float(np.mean([st[i][2] for i in m])),
               "back": float(np.mean([st[i][4] for i in m])),
               "place": (int(places[0]), int(places[-1])) if places else None,
               "v": float(np.mean(P[inw, 11])) if inw.any() else float("nan"),
               "hits": {k: sum(1 for tt, kk in K if lo <= tt < lo + 10.0 and int(kk) & b) for k, b in
                        (("столкн", HIT_STATIC | HIT_VEHICLE | HIT_WALKER), ("бордюр", HIT_KERB), ("краска", HIT_PAINT))}}
        if inw.any():
            w = P[inw, 7]
            row["lane"] = (float(np.nanmedian(w)), float(np.nanmax(w)), float((w <= ON_ROAD_M).mean()))
        out.append(row)
    return out


def judge_d(steps, P) -> dict:
    """Живой тракт — зрение без руля против позы CARLA (`P` — лог позы хоста по времени, `pose_rows`). Интервал поля — от
    кадра прошлого шага мира до кадра этого; ход — столбец хода лога позы."""
    from vision.eye import default_eye
    from house.laws import HALF_SATURATED
    if len(P) < 2:
        return {"n": 0}
    t, x, y, gz = P[:, 1], P[:, 2], P[:, 3], P[:, 6]
    yaw = np.unwrap(np.radians(P[:, 4]))
    cg = np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(t))])
    seg = np.hypot(np.diff(x), np.diff(y))
    vgt = P[:, 11]                                          # ход мира, м/с
    S = [s for s in steps if np.isfinite(s[0])]
    rows = []
    for p, s in zip(S[:-1], S[1:]):
        dt = s[0] - p[0]
        if dt <= 1e-6:
            continue
        m = (t[1:] > p[0]) & (t[1:] <= s[0])
        d_true = float(np.interp(s[0], t, yaw) - np.interp(p[0], t, yaw))
        canal = float(np.interp(s[0], t, cg) - np.interp(p[0], t, cg))
        rg = s[10] if s[10] is not None else (float("nan"),) * 3          # магно молчало — остатка по кольцам нет
        rows.append((s[0], dt, d_true, s[1], s[2], s[3], s[4], float(np.interp(s[0], t, vgt)),
                     float(seg[m].sum()), float(abs(np.degrees(canal - d_true)) <= TRUTH_AGREE_DEG),
                     float(s[8]), *rg, float(s[11]), float(s[12])))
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
    def speed_at(ts) -> float:
        return float(vgt[min(int(np.searchsorted(t, ts)), len(vgt) - 1)])
    #   рождение — номер не меньше прежнего размера хранилища (номера уникальны до сна); хранилище стало меньше — сон
    #   погасил указатели: открытые жизни срезаны, не кончились (цензура), счёт номеров заново; жизнь кончается на следе ≤ ½
    alive, f_life, prev_n = {}, [], 0
    for s in S:
        tr = s[5]
        if tr.size < prev_n:
            alive, prev_n = {}, 0
        for k in range(prev_n, tr.size):
            alive[k] = [0, speed_at(s[0])]
        for k in list(alive):
            alive[k][0] += 1
            if tr[k] <= HALF_SATURATED:
                f_life.append(tuple(alive.pop(k)))
        prev_n = tr.size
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
    """⑥ ПЕТЛЯ (09-12; пере-рег. 10-15 — клетки места): круги считает поза — возврат к старту ближе 8 м при курсе в 30°,
    пройдя ≥ 100 м и отойдя от него на 50 м; клетка, её узнанность, был ли вид и положение тела — прожитое самого тела
    (`s[9]`: снимок шага после последнего вида, пишет его поток узнавания)."""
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
    pl = [(s[0], s[9]) for s in S if s[9] is not None]
    if len(marks) < 2 or not pl:
        return out
    ps = np.array([p[0] for p in pl])
    # круг каждого снимка по отметкам позы: до первой отметки — первый, после последней — хвост следующего
    lap_at = np.clip(np.searchsorted(np.asarray(marks), ps, side="left") - 1, 0, None)
    per = [(k, np.flatnonzero((ps > marks[k]) & (ps <= marks[k + 1]))) for k in range(len(marks) - 1)]
    # круг рождения клетки: номера между снимками родил вид шага прежнего снимка; рождённые до ноги — круг −1
    born = {c: -1 for c in range(int(pl[0][1][0]))}
    for j in range(1, len(pl)):
        for c in range(int(pl[j - 1][1][0]), int(pl[j][1][0])):
            born[c] = int(lap_at[j - 1])
    views = [j for j in range(len(pl)) if pl[j][1][7]]
    seen: dict = {}                                   # клетка → круги, на видах которых тело в ней было
    for k, idx in per:
        for j in idx:
            if pl[j][1][7] and pl[j][1][1] is not None:
                seen.setdefault(int(pl[j][1][1]), set()).add(k)
    for k, idx in per:
        if idx.size == 0:
            continue
        vs = [pl[j][1] for j in idx if pl[j][1][7]]
        b0, b1 = pl[idx[0]][1], pl[idx[-1]][1]
        mk = ok & (sim > marks[k]) & (sim <= marks[k + 1])
        # ⊙ доля «в прежних» — видов круга, узнанных клеткой, рождённой на прежнем круге (или до ноги)
        out["laps"].append({"k": k, "dug": sum(1 for v in born.values() if v == k or (k == 0 and v < 0)),
                            "cells": len({int(v[1]) for v in vs if v[1] is not None}),
                            "old": (float(np.mean([bool(v[2]) and v[1] is not None and born.get(int(v[1]), -1) < k
                                                   for v in vs])) if vs else float("nan")),
                            "back": float(np.hypot(b1[3] - b0[3], b1[4] - b0[4])),
                            "true": float(path[mk].sum()), "body": float(moved[mk].sum())})
    out["multi"] = int(sum(1 for v in seen.values() if len(v) >= 2))
    # ⑦ ЧТО ВПЕРЕДИ: узнанный вид после первого круга — вопрос (`ahead` спрошен на его снимке), ответ против клетки,
    #   узнанной на следующем виде; молчание органа — промах; случай — одна из клеток, которые орган держит
    asked = hit = silent = 0
    rnd = 0.0
    for a, b in zip(views[:-1], views[1:]):
        pa, pb = pl[a][1], pl[b][1]
        if not pa[2] or lap_at[a] < 1:
            continue
        guess = pa[6]
        asked += 1
        silent += int(guess is None)
        hit += int(guess is not None and bool(pb[2]) and guess == pb[1])
        rnd += 1.0 / max(1, int(pa[8]))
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
        g6 = (d.get("multi") or 0) >= laps[0]["dug"] / 4.0 and all(n <= laps[0]["dug"] / 3.0 for n in later)
        print(f"   ⑥ петля: кругов {len(laps)} · клеток на ≥ 2 кругах {d.get('multi')} · клеток рождено за круг "
              + " · ".join(str(lp["dug"]) for lp in laps)
              + f" — {'PASS' if g6 else 'FAIL'} (пере-рег. 10-15: на ≥ 2 кругах ≥ ¼ клеток первого; круг после первого "
              "рождает ≤ трети клеток первого)")
        for lp in laps:
            print(f"      круг {lp['k']}: клеток {lp['cells']} · узнано клетками прежних кругов {lp['old']:.0%} видов · невязка "
                  f"возврата тела {lp['back']:.1f} м ({lp['back'] / max(lp['true'], 1e-9):.1%} круга) · путь круга к уровню "
                  f"{lp['body'] / max(lp['true'], 1e-9) / d['level']:.3f}")
    else:
        print(f"   ⑥ петля: полных кругов {len(laps)} — не судится")
    ah, g7 = d.get("ahead") or {}, True
    if ah.get("asked", 0) >= 5:
        g7 = ah["hit"] > max(0.3, 3.0 * ah["rnd"])
        print(f"   ⑦ что впереди: узнанных видов после первого круга {ah['asked']} · названа клетка следующего вида "
              f"{ah['hit']:.0%} (молчал {ah['silent']}) · случай {ah['rnd']:.1%} — {'PASS' if g7 else 'FAIL'} "
              "(> 0.3 и > 3× случая)")
    else:
        print(f"   ⑦ что впереди: узнанных видов после первого круга {ah.get('asked', 0)} — не судится")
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
        cells = shared.place._cells
        if os.environ.get("CL_COLD_PLACES") != "1" and cells.n == 0:
            raise RuntimeError(f"CL_WARM: в связке {WARM} нет клеток места — не с чего пробовать руль")
        # прошлая жизнь тела — чем она его научила: порог набегания и смысл прочтённого (исход акта)
        from body.path import READINGS
        print(f"… связка {WARM}: клеток места {cells.n} (рождено {cells.next}) · узлов среды "
              f"{int(shared.substrate.belief_core.live.sum())} · "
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
            print(f"… связка после автопилота → {SAVE}: {r['ok']} {'' if r['ok'] else r['error']}", flush=True)
        if os.environ.get("CL_SAVE_OWN") and c == "substrate" and shared is not None:
            r = shared.save(os.environ["CL_SAVE_OWN"])                   # связка после своей ноги — прожитое этой жизнью
            print(f"… связка после своей ноги → {os.environ['CL_SAVE_OWN']}: {r['ok']} {'' if r['ok'] else r['error']}",
                  flush=True)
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
        print_tact(r)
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
