"""body_bench — звенья тела и их семь операций на известном теле: держит ли закон звена то, что обещает (секунды, без мира).

Стенд — не судья органа на мире: он спрашивает, делают ли закон мышцы (`process/muscle`) и законы звеньев руля
(`process/wheel`: `posture` · `release` · `_posture` · `_trial` · `_try` · `_feel_joint` · `_posture_lessons` · `_load_ctx` ·
`_feel_feet` · `live_frame` · `_motor_emit`) то, что обещают, на теле, чьи числа известны. Голова — та же физика, что у живого
хоста (`process/carla_host.Head`: поворот, наклон, кивок); ноги — простая продольная модель (разгон K·газ·(1 − v/V) минус
качение); кузов — кинематика (кривизна колёс идёт за рулём `G_TRUE` на единицу руля с запаздыванием `TAU_CAR`). Звенья —
настоящие (`Cerebellum`, `Wheel` на заглушке дома: у заглушки есть тело, ход, путь и мир глаза). Бары названы ДО прогона:

  ⓐ физика: расслабленная шея (тяг нет), боковой бросок 1.9 м/с² → через 2 с голова наклонена наружу на −NECK_LOAD·1.9
     (≈ −4.0°) ±10%; торможение −4 м/с² → через 2 с кивок вперёд +NECK_LOAD·4 (≈ +8.5°) ±10%; прочие оси не тронуты.
  ⓑ ⑦ проба головы: свежие шея, наклон, кивок, тело стоит, никто не везёт → ответ каждого прожит (`gain()`) не позже 10 с
     мира от начала своей пробы; усиление шеи 0.75…1.1 × NECK_RATE, наклона и кивка 0.3…1.1 × NECK_RATE (упругость шеи
     тянет их к оси), лаги ≤ 0.3 с; через 2 с после проб шея в 5° от оси туловища («+ − − +» возвращает голову).
     ⓑ′ голова своя и тогда, когда тело везут чужие руки (закон `foreign`, ход 8 м/с, газ учителя): свежая шея прожита
     пробой ≤ 10 с.
  ⓒ ⑥ ③ держит: пять изгибов (бросок 0 → 1.9 → 0 м/с², ~6 с; дуга рук ведёт бросок на 0.3 с) → на пятом наклон во всём
     изгибе ≤ половины пассивного, через 1 с после выхода ≤ 0.5°; пять торможений (бросок 0 → −4 → 0 м/с², ~4 с; педаль
     ведёт бросок на 0.3 с) → на пятом кивок ≤ половины пассивного, через 1 с после отпуска ≤ 0.5°.
  ⓓ ④ упор шеи: покой поворота за упором (1.5 рад при упоре 1.2) → голова в упоре, тяга в упор гаснет до ≤ 0.1 не позже
     2 с упора; покой повернул на −0.5 рад → голова приходит к −0.5 ±0.05 рад не позже пяти петель звена (5·e²·лаг шеи).
  ⓔ ⑦ проба ног: свежие ноги, впереди свободно → ответ газу прожит не позже 10 с; усиление 0.6…1.2 × K; тело прокатилось
     не дальше 15 м.
  ⓕ ② своя тяга: тело везёт учитель (`foreign`) 20 с — руль качается ±0.2, газ 0.3 → ответ рук и ног НЕ прожит, долгов нет.
  ⓥ РУКИ — СТУПЕНЬКИ, КОТОРЫЕ ДЕРЖАТСЯ (09-24, `Wheel._act`, Markkula и др. 2018): тело идёт 5 м/с, ошибка, которую держит
     хорошая езда стенда, — 0.02 рад; 10 с спроса-шума (дуга пути N(0, 0.004) 1/м каждый тик) → колесо прямо (ровно ноль) ≥ 80%
     тиков, актов ≤ 1 за 2 с; изгиб 0.02 1/м → первый акт не позже 1 с, дуга за 4…8 с в ±15% изгиба; изгиб кончился → колесо в
     осторожном шаге звена от прямой (|руль| ≤ 0.02) не позже трёх горизонтов рук. Живьём 09-24 (свой ход тела 8 м/с):
     молодые руки на 2 м/с, отворот −3.3 1/м ОДИН тик → за 2 с колесо не дальше 0.05 от прямой, курс не ушёл больше 1° (⊗ цель
     «дорога» +1.4 рад из всплеска — докручивали до упора не в ту сторону); ползком 0.4 м/с за стоящим (отворот −0.2 1/м
     держится), порог акта живой — 0.07 рад → первый акт не позже 1 с, колесо влево до −0.3 за 3 с, курс влево ≥ 10° за 8 с
     (⊗ накопитель, забывающий по времени, до порога не дотягивал — стоянки 22 и 29 с).
  ⓗ ④ долг рук — акт у предела броска на ходу: боковой предел прожит (~1.8 м/с²), 5 м/с, путь просит 0.3 1/м → акт держит у
     предела, долг перерастает двойную меру ≤ 3 с, газ ног отпущен (≤ 0.05); тот же спрос на 2 м/с — акт в упоре колеса (бросок
     ниже предела): долга нет, газ не погашен (⊗ 09-24 живьём: долг в упоре у фургона — газ ноль, 98 с стоя); посильный изгиб
     0.05 1/м — долг меры не перерастает (ногам долг отдаётся только сверх меры; акт по размеру цели на миг касается предела
     на входе — бар в единице потребителя, 09-24).
  ⓘ ④ ноги: стена (тело стоит, газ полный, толчка нет) → тело пятится ≤ 5 с; ход учителя, что держит ход без толчка
     (8.2 м/с, газ 0.18, толчок +0.03 м/с²), 60 с → не пятится, долг ≤ 1 м/с; ⓘ′ стена, у которой педаль мерцает тормозом
     (тик тормоза на пять тиков газа — дрожь хода глаза при нулевой дальности, живьём 09-23) → тело пятится ≤ 5 с.
  ⓔ′ ② ответ — прямая с порогом: ноги с порогом газа 0.15 (у кузова CARLA ~0.15, мерено на записях учителя), старт своим
     газом 0.3…1.0 → наклон ответа в ±25% от K, порог −b/g в 0.15 ± 0.1.
  ⓚ ④ долг позы отпускает газ (ступень 59): бросок 30 м/с² (шея держит до ~20) 2 с → долг наклона перерастает двойную меру,
     газ ног ≤ 0.05; то же у кивка при торможении −30 м/с².
  ⓛ ① ③ боковой предел — бросок, которым тело живёт, когда он есть (ступень 53): прожито 70% прямой (0.1 м/с²) и 30% изгибов
     (2.2 м/с²) → предел 2.0 ±0.1; дуга впереди 0.026 1/м (угол кольца) на 9.4 м/с → газ ≤ 0.05 ДО изгиба, на 8.2 м/с → газ
     ≤ 0.5, на прямой (дуга 0.002) на 9.4 м/с → газ ≥ 0.9.
  ⓜ ТЕЛО — ВЕКТОРЫ (`process/vectors`): одна таблица, один закон «намерение ⊕ Σ возбуждений − сильнейшее торможение» в 0…1 —
     открытая дорога (набегание 0.3, бросок 0.1, поток 0.2 предела) → газ 0.7, тормоз 0; набегание 1.5 → газ 0, тормоз 0.5;
     бросок 1.2 → газ 0, тормоз 0.2; толчок 1.4 → газ 0.6; долг рук 2 меры → газ 0; ничего не прожито → газ 1 (своё намерение
     ног), тормоз 0; руки: отворот 0.3 ⊕ бок 0.2 ⊕ изгиб 0.1 вправо → вправо 0.6; отворот 2 → вправо 1 (ход кончился).
  ⓝ ЦЕНТРОВКА между линиями дороги: руки — актами (ⓥ), дорога ±3.5 м, её кромки — линии глаза стенда (точки кромок в
     ближней полосе 2…5 высот глаза вперёд, весом `1/вбок²`, с курсом); старт в 1.2 м правее середины на 8 м/с, путь молчит →
     первая просьба рук — влево; 20 с без выезда за кромку (|y| ≤ 3.5 − 0.9); в конце |y| ≤ 0.6 м и курс в 3°.
  ⓞ отворот и путь — одним спросом рук: стоящее слева в полосе (тяга правой руки) → спрос вправо; путь 0.02 1/м вправо →
     спрос вправо 0.02 ±10%; полоса глаза (`kappa_src`) гнётся по пути ⊕ центровке, отворот в неё не входит.
  ⓟ за машиной, стоящей в полосе (09-23 живьём): ноги с прожитым порогом газа хотят 0.2 полного толчка → педаль за порогом
     (порог + 0.2·(1 − порог) ±0.02), не под ним; машина посреди полосы тянет обе руки поровну, правый бок ближе левого → руль
     берёт ЛЕВАЯ рука.
  ⓡ НОРМЫ — МИРА (09-24): тело, чьи руки прожиты, само идёт дугой 0.06 1/м на 8 м/с (бросок ~3.8 м/с²) 8 с — боковой предел
     не сдвинулся ни на йоту; та же дуга 8 с, когда тело везёт мир (`foreign`), — сдвинулся.
  ⓢ ПОСУЛ УЧИТСЯ ОШИБКОЙ (09-24, `Vision._expect_bend` на заглушке глаза): кольцо «прямая 40 м ⊕ изгиб 60 м с κ 0.02», вид —
     доля изгиба на горизонте рук впереди, центровка — PD по сносу и курсу от дороги; круги (посул учится на петле вокруг
     петли актов — 80 кругов) → посул на виде изгиба 0.02
     ±30%, на виде прямой |посул| ≤ 0.004; средняя |поправка| центровки в изгибе последнего круга ≤ 30% первого; круг, где
     руки заняты ситуацией, и круг под учителем посула не правят (веса те же).
  ⓣ ЦЕНТРОВКА С УСТАВКОЙ (09-24): дорога ±3 м, тело живёт в 0.8 м правее середины (линии прожиты там); на своей близости
     линий центровка молчит (баланс просил бы влево); со старта в 1 м левее середины за 20 с — к своему месту (|y − 0.8| ≤
     0.4 м, без выезда за кромку); далеко за левой кромкой (3.8 м за ней) первая просьба рук — к дороге, вправо (баланс
     гнал бы влево).
  ⓩ АКТЫ НА РУЛЕ, ЧЬЕЙ ФОРМЫ ТЕЛО НЕ ЗНАЕТ (09-24): у кузова стенда малый руль почти не отвечает, большой — сверх меры
     (кривизна растёт быстрее руля), ход 5 м/с; спрос пути — дальняя точка дороги: её кривизна ⊕ ошибка курса на охвате (2·ошибка/
     охват, как `Gaze.way`) → изгиб 0.04 за 4…8 с в ±15%; десять «поворотов дороги ~17° — прямо» → курс тела через 4 с после
     поворота в ±20% поворота дороги в последних трёх; свежие руки (ответ не прожит) на 1.5 м/с, поворот дороги ~4° → за первые
     0.5 с после первого акта руль ≤ 0.3, пик руля ≤ 0.5, курс не уходит дальше 1.3 поворота дороги и за 15 с в ±30% его.
  ⓠ НЕПОДВИЖНОЕ СИДЕНЬЕ (`Stream._intake`, 62): прожитый продольный толчок 0.93 м/с²; тело встало на уклоне 0.9° (сила на
     отолитах 0.156 м/с² тик в тик та же) с чтением 0.8 м/с → через 1 с ход 0 (старый закон — 0.96, уклон нёсся); катящееся
     (сила дрожит тик от тика, в среднем +0.5 м/с²) → за 1 с ход +0.5 ±2%; одиночный тик тишины на 8 м/с стоит ≤ толчок·тик;
     ХОД СО ЗНАКОМ: пятящееся (сила −1.0 м/с², дрожит) → за 1 с ход −1.0 ±2%; стоящее после пячения — к нулю снизу.
  ⓙ ② держимое звено пар не живёт (09-23 живьём): тело стоит, колесо застыло в упоре, голова начала пробу, ноги просят газ,
     глаз читает ложный ход 0.3…0.9 м/с → голова пробует все три звена подряд (≤ 15 с), и всё это время ответ рук НЕ прожит;
     через 2 с после проб головы (глаз 0…0.3 м/с) проба рук не будится (толчок пробы не укладывается в ход колеса).

Код выхода — вердикт.
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/body_bench_probe.py
"""
import math
import os
import sys
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.carla_host import NECK_LOAD, NECK_MAX_RAD, NECK_RATE_RAD_S, Head  # noqa: E402
from process import vectors  # noqa: E402
from process.cerebellum import Cerebellum  # noqa: E402
from process.muscle import Muscle  # noqa: E402
from process.wheel import POSTURE, Wheel  # noqa: E402

DT = 0.05                  # тик мира живого судьи, с
V_BODY = 8.0               # ход тела в изгибах стенда, м/с — ход учителя на кольце
LEAD_S = 0.3               # насколько команда соседа (дуга рук, педаль) опережает бросок, что тело почувствует
K_FEET, V_FEET, ROLL = 3.0, 20.0, 0.15    # ноги стенда: разгон на единицу газа, м/с²; предел хода, м/с; качение, м/с²
G_TRUE, TAU_CAR = 0.12, 0.15              # кузов стенда: кривизна на единицу руля, 1/м (мерено на записи); запаздывание колёс, с
QUAD = 0.32                               # руль стенда, которого тело не знает: кривизна = QUAD·руль·|руль|, 1/м
RANGE = 0.26               # привычный диапазон глаза живого тела, рад (~15°)
ASK_ORD = 0.02             # ошибка рук, которую держит хорошая езда стенда, рад (~1°) — порог акта (`ask_limit`)

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def house(going=None, cb=None, v=V_BODY):
    """Заглушка дома: мозжечок и руль настоящие; у дома есть тело (ход), путь (что сулит, куда смотреть), мир глаза
    (впереди свободно) и вестибуляр без органа. `cb` — прожитый мозжечок того же тела (одни часы); без него — свежий, с
    прожитым привычным диапазоном глаза и прожитой нормой набегания (ноги просят газ на открытой дороге)."""
    fresh = cb is None
    way = {"k": 0.0}
    rt = SimpleNamespace(_cerebellum=Cerebellum() if fresh else cb,
                         _video_stream=SimpleNamespace(body=SimpleNamespace(v=float(v), pace=float(v) / 8.3), _depth_law=None),
                         gaze=SimpleNamespace(_going=going if going is not None else (lambda: None),
                                              way=lambda: (way["k"], 8.0, 1.0, 0.0)),
                         place=SimpleNamespace(route_kappa=lambda reach=None: None),
                         vision=SimpleNamespace(world={"free": float("inf"), "flanks": (0.0, 0.0), "lines": (0.0, 0.0),
                                                       "pull": (0.0, 0.0),
                                                       "flow": float("nan"), "bend_far": None}),
                         vestibular=SimpleNamespace(_feel_load=lambda a, b: None),
                         _gaze_hold={"dir": None}, _crashed_now=False, _appraise_and_apply=lambda x: None)
    if fresh:
        for _ in range(40):
            rt._cerebellum.feel_eye(RANGE, False)              # у живого тела привычный диапазон глаза прожит (~15°)
            rt._cerebellum.feel_loom(0.1, False)               # …и норма набегания: на открытой дороге ноги просят газ
            rt._cerebellum.feel_ask(ASK_ORD, False)            # …и ошибка рук хорошей езды — порог акта
            if v > 0.0:
                rt._cerebellum.feel_pace(float(v), 0.3, False)   # …и свой ход — тот, каким тело здесь едет
    return rt, Wheel(rt), way


def feet_of(wheel):
    """Педаль ног стенда тем же путём, что живьём: чувства → таблица векторов → пара антагонистов."""
    senses = {s: None for s in vectors.SENSES}
    senses.update(wheel._senses())
    return wheel._feet(vectors.settle(senses))


def flanks(car, half):
    """Бока глаза стенда в коридоре ±`half` м: сильнейший угловой поток стоящего на единицу хода `|y|/(x² + y²)` у левой и
    правой стены — по точкам стены в ±45° от курса (поле пары острой камеры), в системе тела; вправо — плюс."""
    out = []
    xs = car.x + np.arange(0.5, 60.0, 0.5)
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    for wall in (-half, half):
        dx, dy = xs - car.x, wall - car.y
        fwd, lat = dx * c + dy * s, -dx * s + dy * c
        seen = (fwd > 0.0) & (np.abs(np.arctan2(lat, fwd)) <= math.radians(45.0))
        out.append(float((np.abs(lat[seen]) / (fwd[seen] ** 2 + lat[seen] ** 2)).max()) if seen.any() else 0.0)
    return out[0], out[1]


def road_lines(car, half, eye_h=1.5):
    """Линии дороги глаза стенда в коридоре ±`half` м: кромки коридора — прямые линии вдоль него; точки кромок в ближней
    полосе (2…5 высот глаза вперёд, 0.2…3 вбок, в системе тела — с курсом), каждая весом близости `1/вбок²`, по сторонам."""
    xs = car.x + np.arange(0.25, 30.0, 0.25)
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    out = []
    for edge in (-half, half):
        dx, dy = xs - car.x, edge - car.y
        fwd, lat = dx * c + dy * s, -dx * s + dy * c
        near = (fwd >= 2.0 * eye_h) & (fwd <= 5.0 * eye_h) & (np.abs(lat) >= 0.2 * eye_h) & (np.abs(lat) <= 3.0 * eye_h)
        out.append(lat[near])
    lat = np.concatenate(out)
    w = 1.0 / (lat * lat) if lat.size else lat
    return float(w[lat < 0.0].sum()) if lat.size else 0.0, float(w[lat > 0.0].sum()) if lat.size else 0.0


def law_of(head, **kw):
    return {"neck": head.yaw, "tilt": head.tilt, "nod": head.nod, "neck_rate": NECK_RATE_RAD_S,
            "tilt_rate": NECK_RATE_RAD_S, "nod_rate": NECK_RATE_RAD_S, "eye_h": 1.5, "nose": 1.0, **kw}


def tick(rt, wheel, head, a_lat, a_ahead, a_lon=0.0, pedal=0.0, gas_asked=0.0, foreign=False):
    """Один тонкий тик головы порядком живого: тело прожило кадр (пары и долг звеньев позы, уроки нагрузки) → акт звеньев
    позы (`_posture`: копия дуги рук — `a_ahead`, копия педали — `pedal`) и чья проба → голова сделала шаг мира."""
    cb = rt._cerebellum
    cb.tick(DT)
    wheel._dt = DT
    for name, _axis in POSTURE:
        p = wheel._pose[name]
        p["was"] = wheel._feel_joint(getattr(cb, name), float(getattr(head, "yaw" if name == "neck" else name)), p["was"],
                                     p["pull"], p["intent"], False, DT)
    wheel._posture_lessons(cb, DT)
    law = law_of(head, g_lat=float(a_lat), g_lon=float(a_lon), foreign=bool(foreign))
    wheel._motor_throttle = float(pedal)
    wheel._head(law, float(a_ahead) / (V_BODY * V_BODY))
    wheel._try(wheel._trial(law, gas_asked), 0.0, gas_asked, 0.0)
    head.step(wheel._pose["neck"]["pull"], wheel._pose["tilt"]["pull"], wheel._pose["nod"]["pull"], a_lat, a_lon, DT)


def hump(t0, t, top, ramp, hold):
    """Бросок одного изгиба или торможения стенда: подъём за `ramp` с, `hold` с держится, спуск за `ramp` с."""
    u = t - t0
    span = 2.0 * ramp + hold
    if u < 0.0 or u > span:
        return 0.0
    return top * min(1.0, u / ramp, max(0.0, (span - u) / ramp))


class Car:
    """Кузов стенда: колесо в упоре ±1, кривизна колёс идёт за ним с запаздыванием, ход держит мир стенда; `quad` — руль
    хоста: кривизна — квадрат команды."""

    def __init__(self, v: float, quad: bool = False):
        self.v, self.wheel, self.turn, self.yaw, self.x, self.y = float(v), 0.0, 0.0, 0.0, 0.0, 0.0
        self.quad = bool(quad)

    def step(self, cmd: float) -> float:
        self.wheel = float(np.clip(cmd, -1.0, 1.0))
        aim = QUAD * self.wheel * abs(self.wheel) if self.quad else G_TRUE * self.wheel
        self.turn += (aim - self.turn) * (1.0 - math.exp(-DT / TAU_CAR))
        w = self.turn * self.v
        self.yaw += w * DT
        self.x += self.v * math.cos(self.yaw) * DT
        self.y += self.v * math.sin(self.yaw) * DT
        return w


def far_point(way, car, road, k_road, reach=8.0):
    """Дальняя точка дороги стенда — спрос пути, как его говорит вид (`Gaze.way`): кривизна дороги ⊕ ошибка курса тела против
    курса дороги на охвате `reach` (дуга, что за охват приводит курс к дороге: 2·ошибка/охват)."""
    road["psi"] += k_road * car.v * DT
    way["k"] = k_road + 2.0 * (road["psi"] - car.yaw) / reach


def drive(rt, wheel, car, foreign=False, teacher_steer=0.0, teacher_gas=0.0, head=None, eye_v=None):
    """Один тик руля и кузова порядком живого: мир применил прошлую команду (свою или учителя) → тело прожило кадр
    (`live_frame`: пары и долг рук) → руки и ноги дали команду (`_motor_emit`). `head` — голова хоста (её оси входят в закон и
    шагают тягами звеньев позы); `eye_v` — ход, который читает глаз, если он врёт (иначе — ход кузова)."""
    cmd = teacher_steer if foreign else wheel._motor_steer
    w = car.step(cmd)
    law = {"eye_h": 1.5, "nose": 1.0, "g_lat": car.v * w, "g_lon": 0.0, "yaw_rate": w, "steer": car.wheel,
           "throttle": teacher_gas if foreign else 0.0, "foreign": bool(foreign), "driven": bool(foreign)}
    if head is not None:
        law = law_of(head, **law)
    rt._video_stream._depth_law = law
    rt._video_stream.body.v = car.v if eye_v is None else float(eye_v)
    wheel.live_frame(False, 0.0, law, DT, parvo=False)
    tr = {}
    wheel._motor_emit(tr)
    if head is not None:
        head.step(wheel._pose["neck"]["pull"], wheel._pose["tilt"]["pull"], wheel._pose["nod"]["pull"], car.v * w, 0.0, DT)
    return tr["motor"]


def main() -> int:
    print("ⓐ физика головы — расслабленная шея под броском")
    h = Head()
    for _ in range(int(2.0 / DT)):
        h.step(0.0, 0.0, 0.0, 1.9, 0.0, DT)
    want = -NECK_LOAD * 1.9
    check("наклон наружу через 2 с = −NECK_LOAD·1.9 ±10%", abs(h.tilt - want) <= 0.1 * abs(want),
          f"{math.degrees(h.tilt):+.2f}° при {math.degrees(want):+.2f}°")
    h2 = Head()
    for _ in range(int(2.0 / DT)):
        h2.step(0.0, 0.0, 0.0, 0.0, -4.0, DT)
    want = NECK_LOAD * 4.0
    check("кивок вперёд через 2 с = +NECK_LOAD·4 ±10%", abs(h2.nod - want) <= 0.1 * abs(want),
          f"{math.degrees(h2.nod):+.2f}° при {math.degrees(want):+.2f}°")
    check("прочие оси не тронуты", h.yaw == 0.0 and h.nod == 0.0 and h2.yaw == 0.0 and h2.tilt == 0.0,
          f"{h.yaw:+.4f} · {h.nod:+.4f} · {h2.yaw:+.4f} · {h2.tilt:+.4f}")

    print("ⓑ ⑦ проба головы — стоя, никто не везёт")
    rt, wheel, _way = house(v=0.0)
    head = Head()
    cb = rt._cerebellum
    began, lived = {}, {}
    t = 0.0
    while t < 40.0 and len(lived) < 3:
        tick(rt, wheel, head, 0.0, 0.0)
        t += DT
        if wheel._trying is not None and wheel._trying not in began:
            began[wheel._trying] = t
        for name, _axis in POSTURE:
            if name not in lived and getattr(cb, name).gain() is not None:
                lived[name] = t
    for name, _axis in POSTURE:
        took = (lived[name] - began[name]) if name in lived and name in began else None
        check(f"{name}: ответ прожит пробой ≤ 10 с", took is not None and took <= 10.0, f"за {took} с (начало {began.get(name)})")
    g = {name: getattr(cb, name).gain() for name, _axis in POSTURE}
    check("усиление шеи 0.75…1.1 × NECK_RATE", g["neck"] is not None and 0.75 <= g["neck"] / NECK_RATE_RAD_S <= 1.1,
          f"{g['neck']} (лаг {cb.neck.lag:.2f} с)")
    for name in ("tilt", "nod"):
        check(f"усиление {name} 0.3…1.1 × NECK_RATE", g[name] is not None and 0.3 <= g[name] / NECK_RATE_RAD_S <= 1.1,
              f"{g[name]} (лаг {getattr(cb, name).lag:.2f} с)")
    check("лаги ≤ 0.3 с", all(getattr(cb, n).lag <= 0.3 for n, _a in POSTURE),
          " · ".join(f"{n} {getattr(cb, n).lag:.2f}" for n, _a in POSTURE))
    for _ in range(int(2.0 / DT)):
        tick(rt, wheel, head, 0.0, 0.0)
        t += DT
    check("через 2 с после проб шея в 5° от оси туловища", abs(math.degrees(head.yaw)) <= 5.0,
          f"{math.degrees(head.yaw):+.1f}° (наклон {math.degrees(head.tilt):+.1f}°, кивок {math.degrees(head.nod):+.1f}°)")

    print("ⓑ′ ⑦ голова своя и под чужими руками — тело везут, ход 8 м/с, газ учителя")
    rtf, wheelf, _w = house(v=V_BODY)
    headf = Head()
    tf, lived_f = 0.0, None
    while tf < 20.0 and lived_f is None:
        tick(rtf, wheelf, headf, 0.0, 0.0, gas_asked=0.3, foreign=True)
        tf += DT
        if rtf._cerebellum.neck.gain() is not None:
            lived_f = tf
    check("шея прожита пробой под чужими руками ≤ 10 с", lived_f is not None and lived_f <= 10.0, f"за {lived_f} с")

    print("ⓒ ⑥ ③ держит голову — пять изгибов и пять торможений подряд")
    rt._video_stream.body.v = V_BODY                                   # тело едет: копия дуги рук — κ·v²
    peaks, after = [], []
    for b in range(5):
        t0 = t + 1.0
        seen, rel = 0.0, None
        while t < t0 + 8.0:
            tick(rt, wheel, head, hump(t0, t, 1.9, 1.0, 4.0), hump(t0, t + LEAD_S, 1.9, 1.0, 4.0), gas_asked=1.0)
            t += DT
            if t0 <= t <= t0 + 6.0:
                seen = max(seen, abs(head.tilt))
            if rel is None and t >= t0 + 7.0:
                rel = abs(head.tilt)
        peaks.append(math.degrees(seen))
        after.append(math.degrees(rel))
        print(f"   изгиб {b + 1}: наклон в изгибе до {peaks[-1]:.2f}°, через 1 с после выхода {after[-1]:.2f}° "
              f"(ждёт нагрузку: {cb.tilt.brace.expect(np.array([1.9, 1.9]))})")
    passive = abs(math.degrees(NECK_LOAD * 1.9))
    check("на пятом изгибе наклон ≤ половины пассивного", peaks[-1] <= 0.5 * passive,
          f"{peaks[-1]:.2f}° при пассивном {passive:.2f}°")
    check("через 1 с после выхода голова в 0.5° от оси", after[-1] <= 0.5, f"{after[-1]:.2f}°")
    peaks, after = [], []
    for b in range(5):
        t0 = t + 1.0
        seen, rel = 0.0, None
        while t < t0 + 6.0:
            tick(rt, wheel, head, 0.0, 0.0, a_lon=hump(t0, t, -4.0, 0.5, 3.0),
                 pedal=hump(t0, t + LEAD_S, -1.0, 0.5, 3.0), gas_asked=1.0)
            t += DT
            if t0 <= t <= t0 + 4.0:
                seen = max(seen, abs(head.nod))
            if rel is None and t >= t0 + 5.0:
                rel = abs(head.nod)
        peaks.append(math.degrees(seen))
        after.append(math.degrees(rel))
        print(f"   торможение {b + 1}: кивок до {peaks[-1]:.2f}°, через 1 с после отпуска {after[-1]:.2f}° "
              f"(ждёт нагрузку: {cb.nod.brace.expect(np.array([-1.0, -4.0]))})")
    passive = abs(math.degrees(NECK_LOAD * 4.0))
    check("на пятом торможении кивок ≤ половины пассивного", peaks[-1] <= 0.5 * passive,
          f"{peaks[-1]:.2f}° при пассивном {passive:.2f}°")
    check("через 1 с после отпуска голова в 0.5° от оси", after[-1] <= 0.5, f"{after[-1]:.2f}°")

    print("ⓓ ④ упор шеи — долг отпускает тягу в упор, в другую сторону шея тянет свободно")
    target = {"body": 1.5}
    rt2, wheel2, _w = house(going=lambda: (target["body"] - head2.yaw, -0.1, 1.0), cb=cb)   # то же тело, прожитые звенья
    head2 = Head()
    cb2 = rt2._cerebellum
    t2, at_stop, released = 0.0, None, None
    while t2 < 12.0:
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        t2 += DT
        if at_stop is None and abs(head2.yaw) >= NECK_MAX_RAD:
            at_stop = t2
        if at_stop is not None and released is None and abs(wheel2._pose["neck"]["pull"]) <= 0.1:
            released = t2 - at_stop
        if released is not None and t2 - at_stop > released + 1.0:
            break
    check("голова дошла до упора", at_stop is not None, f"за {at_stop} с")
    check("тяга в упор гаснет ≤ 2 с упора", released is not None and released <= 2.0,
          f"за {released} с, долг {cb2.neck.debt:.2f} рад")
    target["body"] = -0.5
    back = None
    for i in range(int(6.0 / DT)):
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        if back is None and abs(head2.yaw + 0.5) <= 0.05:
            back = (i + 1) * DT
    loops = 5.0 * math.e * math.e * max(cb2.neck.lag, DT)
    check("путь повернул — голова пришла к −0.5 рад не позже пяти петель звена", back is not None and back <= loops,
          f"за {back} с при {loops:.1f} с, голова {head2.yaw:+.3f}")

    print("ⓔ ⑦ проба ног — толчки газа из покоя, впереди свободно")
    rt3, wheel3, _w = house(v=0.0)
    cb3 = rt3._cerebellum
    cb3._loom = Cerebellum()._loom                                    # тело, которого не возили: ноги никуда не просят
    v = x = 0.0
    pedal, lived_f, t3 = 0.0, None, 0.0
    while t3 < 20.0 and lived_f is None:
        a = K_FEET * max(0.0, pedal) * (1.0 - v / V_FEET) - (ROLL if v > 0.0 else 0.0) + (8.0 * min(0.0, pedal) if v > 0.0 else 0.0)
        cb3.tick(DT)
        rt3._video_stream.body.v = v
        wheel3._feel_feet(cb3, {"throttle": pedal, "g_lon": a}, DT, False, False)
        wheel3._try(wheel3._trial({"eye_h": 1.5, "nose": 1.0}, 0.0), 0.0, 0.0, 0.0)
        pedal = wheel3._motor_throttle
        v = max(0.0, v + a * DT)
        x += v * DT
        t3 += DT
        if cb3.feet.gain() is not None:
            lived_f = t3
    g_f = cb3.feet.gain()
    check("ноги прожили ответ газу пробой ≤ 10 с", lived_f is not None and lived_f <= 10.0, f"за {lived_f} с")
    check("усиление ног 0.6…1.2 × K", g_f is not None and 0.6 <= g_f / K_FEET <= 1.2, f"{g_f} (лаг {cb3.feet.lag:.2f} с)")
    check("тело прокатилось ≤ 15 м", x <= 15.0, f"{x:.1f} м, ход {v:.1f} м/с")

    print("ⓕ ② свою тягу мышца живёт только от своих рук — тело везёт учитель 20 с")
    rt4, wheel4, way4 = house(v=V_BODY)
    cb4 = rt4._cerebellum
    car = Car(V_BODY)
    for i in range(int(20.0 / DT)):
        drive(rt4, wheel4, car, foreign=True, teacher_steer=0.2 * math.sin(2.0 * math.pi * 0.3 * i * DT), teacher_gas=0.3)
    check("ответ рук и ног не прожит учителем", cb4.hands.gain() is None and cb4.feet.gain() is None,
          f"руки {cb4.hands.gain()} · ноги {cb4.feet.gain()} (пар рук {cb4.hands._w:.0f})")
    check("долгов у рук и ног нет", cb4.hands.debt == 0.0 and cb4.feet.debt == 0.0,
          f"руки {cb4.hands.debt:.3f} · ноги {cb4.feet.debt:.3f}")

    print("ⓥ руки — прямо ⊕ акты: шум спроса колесо не качает, спрос из ряда вон — акт, изгиб — один акт, потом снова прямо")
    rt5, wheel5, way5 = house(v=5.0)
    cb5 = rt5._cerebellum
    car = Car(5.0)
    rng_v = np.random.default_rng(1)
    n_v, still, acts0 = int(10.0 / DT), 0, wheel5._acts
    for i in range(n_v):
        way5["k"] = float(rng_v.normal(0.0, 0.004))
        drive(rt5, wheel5, car)
        still += wheel5._motor_steer == 0.0
    acts = wheel5._acts - acts0
    check("шум спроса: колесо прямо ≥ 80% тиков, актов ≤ 1 за 2 с", still >= 0.8 * n_v and acts <= n_v * DT / 2.0,
          f"прямо {still / n_v:.0%} · актов {acts} за {n_v * DT:.0f} с")
    way5["k"], started, turns, acts0 = 0.02, None, [], wheel5._acts
    for i in range(int(8.0 / DT)):
        drive(rt5, wheel5, car)
        if started is None and wheel5._acts > acts0:
            started = (i + 1) * DT
        if i * DT >= 4.0:
            turns.append(car.turn)
    check("изгиб 0.02: первый акт не позже 1 с, дуга за 4…8 с в ±15%",
          started is not None and started <= 1.0 and abs(float(np.mean(turns)) / 0.02 - 1.0) <= 0.15,
          f"акт с {started} с · дуга {float(np.mean(turns)):.4f} · руль {car.wheel:+.3f}")
    way5["k"], straight = 0.0, None
    loops = 3.0 * math.e * math.e * max(float(cb5.hands.lag), DT)
    for i in range(int((loops + 2.0) / DT)):
        drive(rt5, wheel5, car)
        if straight is None and abs(wheel5._motor_steer) <= 0.02:
            straight = (i + 1) * DT
    check("изгиб кончился — колесо у прямой (|руль| ≤ 0.02) не позже трёх горизонтов рук", straight is not None and straight <= loops,
          f"за {straight} с при {loops:.1f} с (лаг рук {cb5.hands.lag:.2f} с, руль {wheel5._motor_steer:+.3f})")

    # живьём 09-24: свой ход тела прожит 8 м/с, ход ниже; отворот — спросом рук этого тика (глаз стенда не нужен)
    rt6, wheel6, _w6 = house(v=V_BODY)
    avoid6 = {"k": 0.0}
    wheel6._hands = lambda: avoid6["k"]
    car = Car(2.0)
    rt6._video_stream.body.v = 2.0
    for i in range(int(1.0 / DT)):
        drive(rt6, wheel6, car)
    yaw0, worst6 = car.yaw, 0.0
    for i in range(int(2.0 / DT)):
        avoid6["k"] = -3.3 if i == 0 else 0.0
        drive(rt6, wheel6, car)
        worst6 = max(worst6, abs(wheel6._motor_steer))
    check("молодые руки, отворот −3.3 1/м один тик на 2 м/с: колесо ≤ 0.05 от прямой за 2 с, курс ≤ 1°",
          worst6 <= 0.05 and abs(math.degrees(car.yaw - yaw0)) <= 1.0,
          f"руль до {worst6:.3f} · курс {math.degrees(car.yaw - yaw0):+.2f}° · ответ рук {rt6._cerebellum.hands.gain()}")
    rt6, wheel6, _w6 = house(v=V_BODY)
    for _ in range(400):
        rt6._cerebellum.feel_ask(0.07, False)                          # порог акта — живой (связка учителя 09-24)
    avoid6 = {"k": -0.2}
    wheel6._hands = lambda: avoid6["k"]
    car = Car(0.4)
    rt6._video_stream.body.v = 0.4
    first6, left6 = None, None
    for i in range(int(8.0 / DT)):
        drive(rt6, wheel6, car)
        if first6 is None and wheel6._acts > 0:
            first6 = (i + 1) * DT
        if left6 is None and wheel6._motor_steer <= -0.3:
            left6 = (i + 1) * DT
    check("ползком 0.4 м/с за стоящим, порог 0.07 рад: акт ≤ 1 с, колесо до −0.3 за 3 с, курс влево ≥ 10° за 8 с",
          first6 is not None and first6 <= 1.0 and left6 is not None and left6 <= 3.0 and math.degrees(car.yaw) <= -10.0,
          f"акт с {first6} с · руль −0.3 с {left6} с · курс {math.degrees(car.yaw):+.1f}° · порог {rt6._cerebellum.ask_limit():.3f}")

    print("ⓗ ④ долг рук — у предела броска на ходу: растёт и отпускает газ; в упоре колеса и на посильном изгибе — долга нет")
    for i in range(600):
        cb5.tick(DT)
        cb5.feel_load(2.0 if i % 10 < 3 else 0.1, 0.0, False)          # боковой предел прожит (~1.8 м/с²)
    wheel5._acting, wheel5._ask, wheel5._motor_steer = False, 0.0, 0.0
    car = Car(5.0)
    way5["k"], over = 0.3, None
    for i in range(int(3.0 / DT)):
        drive(rt5, wheel5, car)
        if over is None and wheel5._act_debt >= 2.0 * cb5.eye_range():
            over = (i + 1) * DT
    gas_h = feet_of(wheel5)[1]
    check("у предела броска долг перерос двойную меру ≤ 3 с, газ отпущен", over is not None and over <= 3.0 and gas_h <= 0.05,
          f"за {over} с (руль {car.wheel:+.2f}, бросок {abs(car.turn) * car.v * car.v:.2f} при пределе {cb5.lateral_limit():.2f}, "
          f"долг {wheel5._act_debt:.2f} рад, газ {gas_h:.2f})")
    wheel5._acting, wheel5._ask, wheel5._motor_steer = False, 0.0, 0.0
    car = Car(2.0)
    rt5._video_stream.body.v = 2.0
    worst_s = 0.0
    for i in range(int(3.0 / DT)):
        drive(rt5, wheel5, car)
        worst_s = max(worst_s, wheel5._act_debt)
    gas_s = feet_of(wheel5)[1]
    check("в упоре колеса (бросок ниже предела) долга нет, газ не погашен", worst_s == 0.0 and gas_s > 0.05,
          f"руль {car.wheel:+.2f} · бросок {abs(car.turn) * car.v * car.v:.2f} · долг {worst_s:.3f} · газ {gas_s:.2f}")
    wheel5._acting, wheel5._ask, wheel5._motor_steer = False, 0.0, 0.0
    car = Car(5.0)
    way5["k"], worst = 0.05, 0.0
    for i in range(int(6.0 / DT)):
        drive(rt5, wheel5, car)
        worst = max(worst, wheel5._act_debt)
    check("посильный изгиб — долг меры не перерос (газ ног цел)", worst < cb5.eye_range(),
          f"долг до {worst:.3f} рад при мере {cb5.eye_range():.2f} · руль {car.wheel:+.2f}")

    print("ⓘ ④ ноги — стена и ход учителя")
    rt7, wheel7, _w = house(v=0.0, cb=cb3)                           # ноги прожиты пробой (ⓔ)
    cb7 = rt7._cerebellum
    for _ in range(40):
        cb7.feel_pace(8.2, 0.3, False)                                # обычный ход тела прожит
        cb7.feel_loom(0.1, False)
    backed, t7 = None, 0.0
    for i in range(int(8.0 / DT)):
        cb7.tick(DT)
        rt7._video_stream.body.v = 0.0
        wheel7._feel_feet(cb7, {"throttle": 1.0, "g_lon": 0.0}, DT, False, False)
        t7 += DT
        if backed is None and wheel7._backing > 0.0:
            backed = t7
    check("у стены тело пятится ≤ 5 с", backed is not None and backed <= 5.0,
          f"за {backed} с (обычный ход {cb7.pace_typical():.1f} м/с)")
    wheel7._backing = 0.0
    cb7.feet.forgive()
    worst, backed = 0.0, None
    for i in range(int(60.0 / DT)):
        cb7.tick(DT)
        rt7._video_stream.body.v = 8.2
        wheel7._feel_feet(cb7, {"throttle": 0.18, "g_lon": 0.03}, DT, False, False)
        worst = max(worst, cb7.feet.debt)
        if backed is None and wheel7._backing > 0.0:
            backed = i * DT
    check("на ходу учителя 60 с — не пятится, долг ≤ 1 м/с", backed is None and worst <= 1.0,
          f"долг до {worst:.3f} м/с, пятился {backed}")
    wheel7._backing = 0.0
    cb7.feet.forgive()
    backed, t7 = None, 0.0
    for i in range(int(8.0 / DT)):
        cb7.tick(DT)
        rt7._video_stream.body.v = 0.0
        wheel7._feel_feet(cb7, {"throttle": -1.0 if i % 6 == 5 else 1.0, "g_lon": 0.0}, DT, False, False)
        t7 += DT
        if backed is None and wheel7._backing > 0.0:
            backed = t7
    check("у стены с мерцающим тормозом тело пятится ≤ 5 с", backed is not None and backed <= 5.0, f"за {backed} с")

    print("ⓙ ② держимое звено пар не живёт — колесо в упоре, голова пробует, глаз читает ложный ход стоящего тела")
    rt8, wheel8, _w = house(v=0.0)
    cb8 = rt8._cerebellum
    car, head8 = Car(0.0), Head()
    car.wheel = wheel8._motor_steer = 1.0                            # колесо застыло в упоре после толчка
    wheel8._trying = "neck"                                          # голова начала пробу, пока ход тела не был прочитан
    rng = np.random.default_rng(0)
    tries, t8 = [], 0.0
    head_done = False
    while t8 < 15.0 and not head_done:                               # первая фаза — пока голова пробует
        m = drive(rt8, wheel8, car, head=head8, eye_v=0.3 + 0.6 * float(rng.random()))
        t8 += DT
        tries.append(m["trial"])
        head_done = all(getattr(cb8, n).gain() is not None for n, _a in POSTURE)
    check("голова пробует все три звена подряд ≤ 15 с, ответ рук не прожит",
          head_done and cb8.hands.gain() is None and "hands" not in tries,
          f"за {t8:.1f} с · звенья {[n for n in dict.fromkeys(tries)]} · руки {cb8.hands.gain()} "
          f"(пар {cb8.hands._w:.0f}, тянущих {cb8.hands._wa:.0f})")
    for _ in range(int(2.0 / DT)):
        m = drive(rt8, wheel8, car, head=head8, eye_v=0.3 * float(rng.random()))
        tries.append(m["trial"])
    check("через 2 с после проб головы проба рук не будится", "hands" not in tries and cb8.hands.gain() is None,
          f"звенья {[n for n in dict.fromkeys(tries)]} · руки {cb8.hands.gain()}")

    print("ⓔ′ ② ответ — прямая с порогом: ноги с порогом газа 0.15, старт своим газом 0.3…1.0")
    from process.muscle import Muscle
    feet = Muscle(1)
    rng9 = np.random.default_rng(1)
    v9, t9, g9 = 0.0, 0.0, 0.0
    for i in range(int(12.0 / DT)):
        if i % 10 == 0:
            g9 = float(rng9.choice([0.3, 0.45, 0.6, 0.8, 1.0]))     # газ старта то выше, то ниже — серво ног
        a9 = K_FEET * max(0.0, g9 - 0.15) - (ROLL if v9 > 0.0 else 0.0)
        t9 += DT
        feet.feel(g9, a9, t9, False)
        v9 = max(0.0, v9 + a9 * DT)
    gf = feet.gain()
    thr9 = (-feet.bias / gf) if gf else None
    check("наклон ответа ног в ±25% от K, порог газа 0.15 ± 0.1",
          gf is not None and abs(gf / K_FEET - 1.0) <= 0.25 and thr9 is not None and abs(thr9 - 0.15) <= 0.1,
          f"наклон {gf} при K {K_FEET} · порог {thr9}")

    print("ⓚ ④ долг позы отпускает газ — бросок, которого шея не держит")
    for name, a_lat, a_lon in (("tilt", 30.0, 0.0), ("nod", 0.0, -30.0)):
        rtk, wheelk, _w = house(v=V_BODY, cb=cb)
        rtk._video_stream._depth_law = {"nose": 1.0, "eye_h": 1.5}
        headk = Head()
        getattr(cb, name).forgive()
        for _ in range(int(2.0 / DT)):
            tick(rtk, wheelk, headk, a_lat, a_lat, a_lon=a_lon, pedal=-1.0 if a_lon < 0 else 0.0, gas_asked=1.0)
        gas_k = feet_of(wheelk)[1]
        m = getattr(cb, name)
        check(f"{name}: долг перерос двойную меру, газ ног ≤ 0.05", m.debt >= 2.0 * cb.eye_range() and gas_k <= 0.05,
              f"долг {m.debt:.2f} рад при мере {cb.eye_range():.2f} · газ {gas_k:.2f} · угол {math.degrees(getattr(headk, name)):+.1f}°")
        m.forgive()

    print("ⓛ ① ③ боковой предел — бросок, которым тело живёт, когда он есть; газ уходит ДО изгиба")
    rtl, wheell, _w = house(v=9.4)
    cbl = rtl._cerebellum
    for i in range(600):
        cbl.tick(DT)
        cbl.feel_load(0.1 if i % 10 < 7 else 2.2, 0.0, False)          # 70% прямой, 30% изгибов
    lim_l = cbl.lateral_limit()
    check("предел 2.0 ± 0.1 м/с²", lim_l is not None and abs(lim_l - 2.0) <= 0.1, f"{lim_l}")
    rtl._video_stream._depth_law = {"nose": 1.0, "eye_h": 1.5}
    out = {}
    for lab, v_l, far in (("вход 9.4 м/с", 9.4, 0.026), ("учитель 8.2 м/с", 8.2, 0.026), ("прямая 9.4 м/с", 9.4, 0.002)):
        rtl._video_stream.body.v = v_l
        rtl.vision.world["bend_far"] = far
        out[lab] = feet_of(wheell)[1]
    check("газ ≤ 0.05 до изгиба на 9.4 м/с, ≤ 0.5 на 8.2 м/с, ≥ 0.9 на прямой",
          out["вход 9.4 м/с"] <= 0.05 and out["учитель 8.2 м/с"] <= 0.5 and out["прямая 9.4 м/с"] >= 0.9,
          " · ".join(f"{k}: {x:.2f}" for k, x in out.items()))

    print("ⓜ тело — векторы: одна таблица связей, один закон")

    def st(**kw):
        d = {s: None for s in vectors.SENSES}
        d.update(kw)
        return vectors.settle(d)
    cases = (("открытая дорога", st(loom=0.3, throw=0.1, flow=0.2), {"gas": 0.7, "brake": 0.0}),
             ("стена впереди", st(loom=1.5), {"gas": 0.0, "brake": 0.5}),
             ("бросок сверх", st(loom=0.2, throw=1.2), {"gas": 0.0, "brake": 0.2}),
             ("толчок сверх", st(loom=0.2, push=1.4), {"gas": 0.6}),
             ("долг рук", st(debt_hands=2.0), {"gas": 0.0}),
             ("ничего не прожито", st(), {"gas": 1.0, "brake": 0.0}))
    for lab, got, want in cases:
        check(lab, all(abs(got[k] - v) <= 1e-9 for k, v in want.items()),
              " · ".join(f"{k} {got[k]:.2f}" for k in want))

    print("ⓝ центровка между линиями дороги: более близкие линии толкают руку другой стороны")
    rtn, wheeln, wayn = house(v=V_BODY, cb=cb5)
    cbn = rtn._cerebellum
    mid = road_lines(Car(V_BODY), 3.5)                                   # линии посреди дороги — там тело везёт мир
    for i in range(600):
        cbn.tick(DT)
        cbn.feel_load(0.1 if i % 10 < 7 else 2.2, 0.0, False)          # боковой предел прожит (~2 м/с²)
        cbn.feel_pace(V_BODY, 0.3, False)
        cbn.feel_lines(mid[0], mid[1], False)                           # уставка центровки
    carn = Car(V_BODY)
    carn.y = 1.2
    half, touched, first = 3.5, False, None
    for k in range(int(20.0 / DT)):
        rtn.vision.world["flanks"] = flanks(carn, half)
        rtn.vision.world["lines"] = road_lines(carn, half)
        m = drive(rtn, wheeln, carn)
        if first is None and abs(wheeln._arc) > 0.0:
            first = wheeln._arc
        touched = touched or abs(carn.y) > half - 0.9
    check("первая просьба рук — к середине (влево)", first is not None and first < 0.0, f"дуга {first}")
    check("20 с без выезда за кромку", not touched, f"|y| в конце {abs(carn.y):.2f} м")
    check("в конце |y| ≤ 0.6 м и курс в 3°", abs(carn.y) <= 0.6 and abs(math.degrees(carn.yaw)) <= 3.0,
          f"y {carn.y:+.2f} м · курс {math.degrees(carn.yaw):+.2f}°")

    print("ⓞ отворот и путь — одним спросом рук; полоса глаза гнётся по пути, отворот в неё не входит")
    rto, wheelo, wayo = house(v=V_BODY, cb=cb5)
    rto.vision.world["flanks"] = (1.0, 1.0)
    rto.vision.world["pull"] = (0.0, 0.3)                           # стоящее слева в полосе — тянет правую руку
    caro = Car(V_BODY)
    drive(rto, wheelo, caro)
    arc_avoid, src_avoid = wheelo._arc, wheelo.kappa_src
    check("стоящее слева → спрос рук вправо, полоса глаза без отворота", arc_avoid > 0.0 and abs(src_avoid) < 1e-9,
          f"дуга {arc_avoid:+.4f} · полоса глаза {src_avoid:+.4f}")
    rto.vision.world["pull"] = (0.0, 0.0)
    wayo["k"] = 0.02
    wheelo._hand, wheelo._grip = 0, 0.0
    drive(rto, wheelo, caro)
    check("путь 0.02 вправо → спрос вправо 0.02 ±10%", abs(wheelo._arc / 0.02 - 1.0) <= 0.1,
          f"дуга {wheelo._arc:+.4f} · полоса глаза {wheelo.kappa_src:+.4f}")

    print("ⓟ за машиной, стоящей в полосе: педаль за порогом, объезд в просторную сторону")
    rtp, wheelp, _w = house(v=V_BODY)
    rtp._cerebellum.feet = feet                                        # ноги, прожитые с порогом газа (ⓔ′)
    rtp._video_stream._depth_law = {"nose": 1.0, "eye_h": 1.5}
    base = {k: 0.0 for k in ("gas", "brake")}
    thr_p = -feet.bias / feet.gain()
    ped = wheelp._feet({**base, "gas": 0.2})[1]
    check("ноги хотят 0.2 толчка → педаль за порогом", abs(ped - (thr_p + 0.2 * (1.0 - thr_p))) <= 0.02 and ped > thr_p,
          f"педаль {ped:.3f} при пороге {thr_p:.3f}")
    rtr, wheelr, _w = house(v=3.0)
    rtr.vision.world["pull"] = (0.12, 0.12)                           # машина посреди полосы
    rtr.vision.world["flanks"] = (0.02, 0.10)                         # правый бок ближе
    arc_r = wheelr._hands()
    check("посреди полосы, правый бок ближе → руль берёт левая рука", wheelr._hand == -1 and arc_r < 0.0,
          f"рука {wheelr._hand} · отворот {arc_r:+.3f}")

    print("ⓠ неподвижное сиденье: стоящее тело на уклоне хода не читает, катящееся несёт ход отолитами")
    from process.stream import Stream
    cbs = Cerebellum()
    for _ in range(40):
        cbs.feel_load(0.0, 0.93, False)                                # прожитый продольный толчок — 0.93 м/с² (связка учителя)

    def seat(v0, forces, prev=None):
        body = SimpleNamespace(v=float(v0), yaw=0.0, baseline=0.12, feel=lambda **kw: None)
        me = SimpleNamespace(body=body, rt=SimpleNamespace(_cerebellum=cbs), _g_prev=prev, _seat_pitch_prev=None,
                             _depth_law=None, _frame_wide=None)
        for g in forces:
            Stream._intake(me, {"g_lon": g[0], "g_lat": g[1], "yaw_rate": 0.0}, DT, None, False)
        return body.v
    n1 = int(round(1.0 / DT))
    stood = seat(0.8, [(0.156, 0.0)] * n1)
    check("встало на уклоне 0.9° с чтением 0.8 м/с → через 1 с ход 0", stood == 0.0,
          f"ход {stood:.3f} м/с (старый закон: {0.8 + 0.156 * n1 * DT:.2f})")
    rolled = seat(0.8, [(0.5 + (0.01 if k % 2 else -0.01), 0.0) for k in range(n1)])
    check("катящееся несёт ход отолитами: +0.5 м/с за 1 с ±2%", abs((rolled - 0.8) / 0.5 - 1.0) <= 0.02,
          f"ход {rolled:.3f} м/с")
    once = seat(8.0, [(0.2, 0.01)], prev=(0.2, 0.01))
    check("одиночный тик тишины на 8 м/с стоит ≤ толчок·тик", 0.0 < 8.0 - once <= 0.93 * DT + 1e-9, f"ход {once:.4f} м/с")
    backed = seat(0.0, [(-1.0 + (0.01 if k % 2 else -0.01), 0.0) for k in range(n1)])
    settled = seat(-0.4, [(0.02, 0.0)] * n1)
    check("пятящееся читает ход назад: −1.0 ±2% за 1 с; стоящее после пячения — к нулю снизу",
          abs(backed / -1.0 - 1.0) <= 0.02 and settled == 0.0, f"ход назад {backed:.3f} м/с · после {settled:.3f}")

    print("ⓡ нормы — мира: своя езда их не двигает, езда, которой везёт мир, — двигает")
    rtw, wheelw, wayw = house(v=V_BODY, cb=Cerebellum.from_dict(cb5.to_dict()))
    cbw = rtw._cerebellum
    carw = Car(V_BODY)
    lim0 = cbw.lateral_limit()
    wayw["k"], peak = 0.06, 0.0
    for i in range(int(8.0 / DT)):
        drive(rtw, wheelw, carw)
        peak = max(peak, abs(carw.turn) * carw.v * carw.v)
    lim1 = cbw.lateral_limit()
    wayw["k"] = 0.0
    for i in range(int(8.0 / DT)):
        drive(rtw, wheelw, carw, foreign=True, teacher_steer=0.5)
    lim2 = cbw.lateral_limit()
    check("своя дуга нормы не двигает", lim1 == lim0, f"боковой предел {lim0} → {lim1} (свой бросок до {peak:.2f} м/с²)")
    check("та же дуга, которой везёт мир, — двигает", lim2 is not None and lim2 != lim1, f"{lim1} → {lim2}")

    print("ⓢ посул рук учится ошибкой: поправкой центровки там, где путь вела дорога")
    from process.vision import Vision
    cbv = Cerebellum()
    for _ in range(40):
        cbv.feel_loom(0.1, False)
        cbv.feel_pace(V_BODY, 0.3, False)
    whv = SimpleNamespace(_dt=DT, _center=None, kappa_src=0.0, _situational=False)
    eyev = SimpleNamespace(rt=SimpleNamespace(_cerebellum=cbv, _crashed_now=False, wheel=whv,
                                              _video_stream=SimpleNamespace(_depth_law={"foreign": False})),
                           world={}, look_fine=lambda ctx: SimpleNamespace(apart=ctx), _path=0.0, _way=[], _fb=0.0,
                           _road=0.0, _sit=0.0, _aside=None)
    lap, straight, kr, ky, kpsi, ds = 100.0, 40.0, 0.02, 0.01, 0.2, V_BODY * DT
    hor_v = V_BODY * cbv.hands_horizon(DT)

    def bend_share(s):
        u = np.linspace(s, s + hor_v, 12) % lap
        return float((u >= straight).mean())

    st = {"s": 0.0, "y": 0.0, "psi": 0.0}

    def lap_run(situational=False, foreign=False, kick=0.0):
        whv._situational = bool(situational)
        eyev.rt._video_stream._depth_law = {"foreign": bool(foreign)}
        fbs = []
        for _ in range(int(lap / ds)):
            ctx = np.array([1.0, bend_share(st["s"])])
            Vision._expect_bend(eyev, ctx, SimpleNamespace(v=V_BODY, moved=ds))
            said = eyev.world["bend"]
            fb = -(ky * st["y"] + kpsi * st["psi"]) + kick
            whv._center, whv.kappa_src = fb, (0.0 if said is None else float(said)) + fb
            road = kr if (st["s"] % lap) >= straight else 0.0
            st["psi"] += ((0.0 if said is None else float(said)) + fb - road) * ds
            st["y"] += st["psi"] * ds
            st["s"] += ds
            if road > 0.0:
                fbs.append(abs(fb))
        return float(np.mean(fbs))

    first = lap_run()
    for _ in range(78):
        lap_run()
    last = lap_run()
    on_bend, on_straight = cbv.hands.promise.expect([1.0, 1.0]), cbv.hands.promise.expect([1.0, 0.0])
    check("посул на виде изгиба 0.02 ±30%", on_bend is not None and abs(on_bend / kr - 1.0) <= 0.3, f"{on_bend}")
    check("посул на виде прямой |·| ≤ 0.004", on_straight is not None and abs(on_straight) <= 0.004, f"{on_straight}")
    check("поправка центровки в изгибе ≤ 30% первого круга", last <= 0.3 * first, f"{first:.4f} → {last:.4f}")
    w0 = np.array(cbv.hands.promise.w)
    lap_run(situational=True, kick=0.03)
    w1 = np.array(cbv.hands.promise.w)
    lap_run(foreign=True, kick=0.03)
    w2 = np.array(cbv.hands.promise.w)
    check("круг ситуации и круг под учителем посула не правят", np.array_equal(w0, w1) and np.array_equal(w1, w2),
          f"веса {w0} → {w1} → {w2}")

    print("ⓣ центровка с уставкой: у своей близости линий — ноль; внутри дороги — к своему месту; далеко за кромкой — к дороге")
    cbt = Cerebellum()                                                  # свежие нормы мира; руки — прожитые в ⓖ
    cbt.hands = Muscle.from_dict(cb5.hands.to_dict())
    rtt, wheelt, wayt = house(v=V_BODY, cb=cbt)
    half_t, y_l = 3.0, 0.8
    lived_car = Car(V_BODY)
    lived_car.y = y_l
    lc = road_lines(lived_car, half_t)
    for i in range(600):
        cbt.tick(DT)
        cbt.feel_load(0.1 if i % 10 < 7 else 2.2, 0.0, False)
        cbt.feel_pace(V_BODY, 0.3, False)
        cbt.feel_lines(lc[0], lc[1], False)
        cbt.feel_ask(ASK_ORD, False)                                     # порог акта рук — ошибка хорошей езды
    rtt.vision.world["lines"] = lc
    rtt._video_stream._depth_law = {"eye_h": 1.5, "nose": 1.0}
    wheelt._senses()
    old = (lc[0] - lc[1]) / (lc[0] + lc[1])
    check("на своей близости линий центровка молчит (баланс просил бы влево)",
          wheelt._center is not None and abs(wheelt._center) <= 1e-9 and old < 0.0, f"поправка {wheelt._center} · баланс {old:+.2f}")
    cart = Car(V_BODY)
    cart.y = -1.0
    touched_t = False
    for k in range(int(20.0 / DT)):
        rtt.vision.world["lines"] = road_lines(cart, half_t)
        drive(rtt, wheelt, cart)
        touched_t = touched_t or abs(cart.y) > half_t - 0.9
    check("внутри дороги — к своему месту за 20 с без выезда", abs(cart.y - y_l) <= 0.4 and not touched_t,
          f"y {cart.y:+.2f} м (своё {y_l}) · курс {math.degrees(cart.yaw):+.2f}°")
    rtf, wheelf, wayf = house(v=V_BODY, cb=Cerebellum.from_dict(cbt.to_dict()))
    carf = Car(V_BODY)
    carf.y = -half_t - 3.8
    first_f = None
    for k in range(int(2.0 / DT)):
        rtf.vision.world["lines"] = road_lines(carf, half_t)
        drive(rtf, wheelf, carf)
        if first_f is None and abs(wheelf._arc) > 0.0:
            first_f = wheelf._arc
    lf = road_lines(SimpleNamespace(x=0.0, y=-half_t - 3.8, yaw=0.0), half_t)
    check("далеко за кромкой первая просьба — к дороге (вправо)", first_f is not None and first_f > 0.0,
          f"дуга {first_f} · линии слева {lf[0]:.3f} · справа {lf[1]:.3f}")

    print("ⓩ акты на руле, чьей формы тело не знает: спрос пути — дальняя точка дороги")
    rtu, wheelu, wayu = house(v=5.0)
    caru = Car(5.0, quad=True)
    roadu, turns_u = {"psi": 0.0}, []
    for i in range(int(8.0 / DT)):
        far_point(wayu, caru, roadu, 0.04)
        drive(rtu, wheelu, caru)
        if i * DT >= 4.0:
            turns_u.append(caru.turn)
    check("изгиб 0.04 за 4…8 с в ±15%", abs(float(np.mean(turns_u)) / 0.04 - 1.0) <= 0.15,
          f"дуга {float(np.mean(turns_u)):.4f} · руль {caru.wheel:+.3f}")
    miss = []
    for ep in range(10):
        for i in range(int(3.0 / DT)):
            far_point(wayu, caru, roadu, 0.0)
            drive(rtu, wheelu, caru)
        yaw0, road0 = caru.yaw, roadu["psi"]
        for i in range(int(1.0 / DT)):
            far_point(wayu, caru, roadu, 0.06)
            drive(rtu, wheelu, caru)
        for i in range(int(4.0 / DT)):
            far_point(wayu, caru, roadu, 0.0)
            drive(rtu, wheelu, caru)
        miss.append(abs((caru.yaw - yaw0) - (roadu["psi"] - road0)) / abs(roadu["psi"] - road0))
    check("курс через 4 с после поворота дороги ~17° в ±20% его — в последних трёх", float(np.mean(miss[-3:])) <= 0.2,
          f"промахи {[round(m, 2) for m in miss]} · лаг рук {rtu._cerebellum.hands.lag:.2f} с")
    rts, wheels, ways = house(v=1.5)
    cars = Car(1.5, quad=True)
    roads = {"psi": 0.0}
    for i in range(int(1.0 / DT)):
        far_point(ways, cars, roads, 0.0)
        drive(rts, wheels, cars)
    yaw_s, road_s, t_s, early, peak_s, over_s = cars.yaw, roads["psi"], None, 0.0, 0.0, 0.0
    acts0 = wheels._acts
    for i in range(int(15.0 / DT)):
        far_point(ways, cars, roads, 0.07 / 1.5 if i * DT < 1.0 else 0.0)   # ~4° поворота дороги за секунду хода
        drive(rts, wheels, cars)
        if t_s is None and wheels._acts > acts0:
            t_s = i * DT
        if t_s is not None and i * DT - t_s <= 0.5:
            early = max(early, abs(cars.wheel))
        peak_s = max(peak_s, abs(cars.wheel))
        turn_road = roads["psi"] - road_s
        if turn_road:
            over_s = max(over_s, (cars.yaw - yaw_s) / turn_road)
    turn_road = roads["psi"] - road_s
    land_s = abs((cars.yaw - yaw_s) - turn_road) / abs(turn_road)
    check("свежие руки, поворот дороги ~4° на 1.5 м/с: руль за 0.5 с ≤ 0.3, пик ≤ 0.5, курс ≤ 1.3 поворота, за 15 с в ±30%",
          t_s is not None and early <= 0.3 and peak_s <= 0.5 and over_s <= 1.3 and land_s <= 0.3,
          f"поворот дороги {turn_road:.3f} рад · первый акт {t_s} с · руль за 0.5 с {early:.2f} · пик {peak_s:.2f} · курс до "
          f"{over_s:.2f} поворота · промах {land_s:.2f}")

    ok = all(OK)
    print(f"\nВЕРДИКТ: {'PASS' if ok else 'FAIL'} ({sum(OK)}/{len(OK)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
