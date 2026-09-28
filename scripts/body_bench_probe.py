"""body_bench — звенья тела и их операции на известном теле: держит ли закон звена то, что обещает (секунды, без мира).

Стенд — не судья органа на мире: он спрашивает, делают ли закон мышцы (`process/muscle`), законы звеньев руля
(`process/wheel`: `posture` · `release` · `_posture` · `_trial` · `_try` · `_feel_joint` · `_posture_lessons` · `_load_ctx` ·
`_feel_feet` · `live_frame` · `_hands` · `_motor_emit`) и ПОЛЕ ДУГ теменной коры (`process/parietal.Parietal.field`) то, что
обещают, на теле, чьи числа известны. Голова — та же физика, что у живого хоста (`process/carla_host.Head`: поворот, наклон,
кивок); ноги — простая продольная модель (разгон K·газ·(1 − v/V) минус качение); кузов — кинематика (кривизна колёс идёт за
рулём `G_TRUE` на единицу руля с запаздыванием `TAU_CAR`). Звенья — настоящие (`Cerebellum`, `Wheel` на заглушке дома: у
заглушки есть тело, ход, мир глаза и НАСТОЯЩАЯ теменная кора, в которую глаз стенда кладёт то, что видел бы живой глаз, —
линии кромок дороги и землю со стоящим в ±45° от курса, `see`). Нормы мира тело проживает, пока его ведёт учитель стенда по
той же дороге (`teach`: чистое преследование оси — руль мира, не тела), потом едет само. Бары названы ДО прогона:

  ⓐ физика: расслабленная шея (тяг нет), боковой бросок 1.9 м/с² → через 2 с голова наклонена наружу на −NECK_LOAD·1.9
     (≈ −4.0°) ±10%; торможение −4 м/с² → через 2 с кивок вперёд +NECK_LOAD·4 (≈ +8.5°) ±10%; прочие оси не тронуты.
  ⓑ ⑦ проба головы: свежие шея, наклон, кивок, тело стоит, никто не везёт → ответ каждого прожит (`gain()`) не позже 10 с
     мира от начала своей пробы; усиление шеи 0.75…1.1 × NECK_RATE, наклона и кивка 0.3…1.1 × NECK_RATE (упругость шеи
     тянет их к оси), лаги ≤ 0.3 с; через 2 с после проб шея в 5° от оси туловища («+ − − +» возвращает голову).
     ⓑ′ голова своя и тогда, когда тело везут чужие руки (закон `foreign`, ход 8 м/с, газ учителя): свежая шея прожита
     пробой ≤ 10 с.
  ⓒ ⑥ держит: пять изгибов (бросок 0 → 1.9 → 0 м/с², ~6 с; дуга колеса ведёт бросок на 0.3 с) → на пятом наклон во всём
     изгибе ≤ половины пассивного, через 1 с после выхода ≤ 0.5°; пять торможений (бросок 0 → −4 → 0 м/с², ~4 с; педаль
     ведёт бросок на 0.3 с) → на пятом кивок ≤ половины пассивного, через 1 с после отпуска ≤ 0.5°.
  ⓓ ④ база головы и упор шеи (09-28: покой шеи — база, прямо; к цели голову ведёт глаз, ушедший за свой диапазон 15°, — база и
     глаз делят излишек, и голова встаёт на его середине; до упора её ведёт лишь точка далеко за плечом): голова в упоре (1.2),
     глаз держит точку мира за плечом (2.9 рад) → тяга в упор гаснет до ≤ 0.1 не позже 2 с; точка на
     −0.5 рад → голова поворачивается к ней и разгружает глаз не меньше чем на треть его излишка над своим диапазоном не позже
     пяти петель звена (5·e²·лаг шеи); взгляд вернулся в центр → голова у базы (≤ 0.05 рад) не позже пяти петель.
  ⓔ ⑦ проба ног: свежие ноги, впереди свободно → ответ газу прожит не позже 10 с; усиление 0.6…1.2 × K; тело прокатилось
     не дальше 15 м.
  ⓕ ② своя тяга: тело везёт учитель (`foreign`) 20 с — руль качается ±0.2, газ 0.3 → ответ рук и ног НЕ прожит, долгов нет.
  ⓥ ПОЛЕ ДУГ ВЕДЁТ РУКИ (09-28, «одно поле — чтения — звенья»): полоса ±1.75 м, учитель стенда прожил нормы на той же дороге,
     тело едет само, руки — мышца к спросу поля (`Wheel._hands`). ⓥ1 прямая, энергия линий каждой стороны × U(0.5, 1.5)
     каждый тик, 10 с на 5 м/с → |снос| ≤ 0.3 м и курс ≤ 1°; ⓥ2 блуждающие линии (разброс 0.15 в логарифме, ~7 тиков) 30 с на
     2.5 м/с → в своей полосе (|снос| ≤ 1.75 − 0.9); ⓥ3 прямая 20 м → правая дуга κ 0.02 на 40 м → прямая, 5 м/с → в своей
     полосе, в конце дуги курс в ±20% поворота дороги, через 3 с после дуги колесо в 0.05 от прямой и курс в 3°; ⓥ4 изгиб
     кольца κ 0.025 на 48 м, 8 м/с, руль хоста, чьей формы тело не знает (кривизна = QUAD·руль·|руль|) → в своей полосе, курс
     в конце изгиба в ±20% поворота; ⓥ5 пологий изгиб κ 0.01 на 240 м, 8 м/с → в своей полосе; ⓥ6 десять поворотов дороги
     ~17° (κ 0.06 на 5 м через 40 м), 5 м/с, руль-квадрат → курс через 4 с после поворота в ±20% его — в последних трёх; ⓥ7
     свежие руки (ответ не прожит), поворот дороги ~4° на 1.5 м/с → за первые 0.5 с после первого хода колеса руль ≤ 0.3, пик
     ≤ 0.5, курс не дальше 1.3 поворота и за 15 с в ±30% его.
  ⓝ ЦЕНТРОВКА — дорога ±3.5 м, учитель жил посередине; старт в 1.2 м правее середины на 8 м/с → первая просьба поля — влево;
     20 с без выезда (|y| ≤ 3.5 − 0.9); в конце |y| ≤ 0.6 м и курс в 3°. ⓝ′ ПУНКТИР: дорога в две полосы — линия между ними
     штрих 3 м на 12 м, кромки сплошные (своя полоса ±1.75 м, соседняя слева до −5.25 м), учитель жил на оси своей; старт в
     0.5 м левее оси на 8 м/с → первая просьба — вправо; 20 с в своей полосе, в конце |снос| ≤ 0.3 м и курс в 3°.
  ⓞ СТОЯЩЕЕ В ПОЛОСЕ (машина 4.5 × 1.9 м, центр в 1.4 м левее оси полосы, 50 м впереди), 8 м/с: тело, чьи руки прожиты
     своей ездой по изгибу, обходит её справа, не касаясь (кузов 1.9 м: зазор > 0), и остаётся на улице — дома в 2.5 м за
     кромками (|снос| ≤ 1.75 + 0.9); глаз стенда видит землю только до стоящего (что за ним — закрыто).
  ⓟ за машиной, стоящей в полосе (09-23 живьём): ноги с прожитым порогом газа хотят 0.2 полного толчка → педаль за порогом
     (порог + 0.2·(1 − порог) ±0.02), не под ним; машина посреди полосы, справа стена (дома у правой кромки), слева
     свободно до домов за встречной полосой → первая просьба поля — влево.
  ⓘ ④ ноги: стена (тело стоит, газ полный, толчка нет) → тело пятится ≤ 5 с; ход учителя, что держит ход без толчка
     (8.2 м/с, газ 0.18, толчок +0.03 м/с²), 60 с → не пятится, долг ≤ 1 м/с; ⓘ′ стена, у которой педаль мерцает тормозом
     (тик тормоза на пять тиков газа — дрожь хода глаза при нулевой дальности, живьём 09-23) → тело пятится ≤ 5 с.
  ⓔ′ ② ответ — прямая с порогом: ноги с порогом газа 0.15 (у кузова CARLA ~0.15, мерено на записях учителя), старт своим
     газом 0.3…1.0 → наклон ответа в ±25% от K, порог −b/g в 0.15 ± 0.1.
  ⓚ ④ долг позы отпускает газ (ступень 59): бросок 30 м/с² (шея держит до ~20) 2 с → долг наклона перерастает двойную меру,
     газ ног ≤ 0.05; то же у кивка при торможении −30 м/с².
  ⓛ НАДО ПОВЕРНУТЬ — ноги читают поле (Игорь 09-28: «тормози, если… надо повернуть»): набегание края своей земли по своей
     дуге (время до пересечения линии). Учитель стенда прожил кольцо (прямая, изгиб κ 0.025, прямая) на 8.2 м/с; тело идёт
     прямо в 10 м до входа в изгиб на 9.4 м/с → чувство ≥ 1 (газ уходит ДО изгиба, `ⓜ`), на 8.2 м/с ≥ 0.5; на прямой далеко от
     изгиба на 9.4 м/с ≤ 0.3.
  ⓜ ТЕЛО — ВЕКТОРЫ (`process/vectors`): одна таблица, один закон «намерение ⊕ Σ возбуждений − сильнейшее торможение» в 0…1 —
     открытая дорога (набегание 0.3, бросок 0.1, поток 0.2 предела) → газ 0.7, тормоз 0; набегание 1.5 → газ 0, тормоз 0.5;
     бросок 1.2 → газ 0, тормоз 0.2; толчок 1.4 → газ 0.6; край своей земли 1.4 → газ 0, тормоз 0.4; край 0.3 → газ 0.7;
     ничего не прожито → газ 1 (своё намерение ног), тормоз 0.
  ⓠ НЕПОДВИЖНОЕ СИДЕНЬЕ (`Stream._intake`, 62): прожитый продольный толчок 0.93 м/с²; тело встало на уклоне 0.9° (сила на
     отолитах 0.156 м/с² тик в тик та же) с чтением 0.8 м/с → через 1 с ход 0 (старый закон — 0.96, уклон нёсся); катящееся
     (сила дрожит тик от тика, в среднем +0.5 м/с²) → за 1 с ход +0.5 ±2%; одиночный тик тишины на 8 м/с стоит ≤ толчок·тик;
     ХОД СО ЗНАКОМ: пятящееся (сила −1.0 м/с², дрожит) → за 1 с ход −1.0 ±2%; стоящее после пячения — к нулю снизу.
  ⓡ НОРМЫ — МИРА (09-24): тело, чьи руки прожиты, само идёт дугой 0.06 1/м (спрос поля) на 8 м/с 8 с — боковой предел не
     сдвинулся ни на йоту; та же дуга 8 с, когда тело везёт мир (`foreign`), — сдвинулся.
  ⓙ ② держимое звено пар не живёт (09-23 живьём): тело стоит, колесо застыло в упоре, голова начала пробу, ноги просят газ,
     глаз читает ложный ход 0.3…0.9 м/с → голова пробует все три звена подряд (≤ 15 с), и всё это время ответ рук НЕ прожит;
     через 2 с после проб головы (глаз 0…0.3 м/с) проба рук не будится (толчок пробы не укладывается в ход колеса).
  Не судится (известное, 09-28): съехав за кромку, поле держит тело там, где оно есть, — край своей земли не знает, какая
  его сторона своя (одними линиями «в 1 м за кромкой» не отличить от «в полосе без правой линии»).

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
from process.parietal import Parietal, ask_of, reach_of  # noqa: E402
from process.wheel import POSTURE, Wheel  # noqa: E402

DT = 0.05                  # тик мира живого судьи, с
V_BODY = 8.0               # ход тела в изгибах стенда, м/с — ход учителя на кольце
LEAD_S = 0.3               # насколько команда соседа (дуга колеса, педаль) опережает бросок, что тело почувствует
K_FEET, V_FEET, ROLL = 3.0, 20.0, 0.15    # ноги стенда: разгон на единицу газа, м/с²; предел хода, м/с; качение, м/с²
G_TRUE, TAU_CAR = 0.12, 0.15              # кузов стенда: кривизна на единицу руля, 1/м (мерено на записи); запаздывание колёс, с
QUAD = 0.32                               # руль стенда, которого тело не знает: кривизна = QUAD·руль·|руль|, 1/м
EYE_H, NOSE, HALF_W = 1.5, 1.0, 0.95      # глаз стенда над дорогой, перёд тела впереди глаза, полуширина кузова, м
MOMENT_S = 0.2                            # миг — как у дома (`Runtime.MOMENT_S`)
VIEW = math.radians(45.0)                 # глаз стенда видит землю и стоящее в ±45° от курса (поле пары острой камеры)
from process.wheel import EYE_RANGE as RANGE  # noqa: E402  (свой диапазон глаза — анатомия, 15°)

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def house(going=None, cb=None, v=V_BODY):
    """Заглушка дома: мозжечок и руль настоящие; у дома есть тело (ход), куда смотреть, мир глаза с настоящей теменной корой
    (пустой, пока глаз стенда в неё не положил, `see`) и вестибуляр без органа. `cb` — прожитый мозжечок того же тела (одни
    часы); без него — свежий, с прожитой нормой набегания (ноги просят газ на открытой дороге) и своим ходом."""
    fresh = cb is None
    rt = SimpleNamespace(_cerebellum=Cerebellum() if fresh else cb,
                         _video_stream=SimpleNamespace(body=SimpleNamespace(v=float(v), pace=float(v) / 8.3), _depth_law=None),
                         gaze=SimpleNamespace(_going=going if going is not None else (lambda: None), way=lambda: None),
                         place=SimpleNamespace(route_kappa=lambda reach=None: None),
                         vision=SimpleNamespace(world={"free": float("inf"), "edge": float("inf"), "open": 0.0, "insist": 0.0,
                                                       "ask": None, "flow": float("nan")},
                                                parietal=Parietal()),
                         vestibular=SimpleNamespace(_feel_load=lambda a, b: None),
                         _gaze_hold={"dir": None}, _crashed_now=False, _appraise_and_apply=lambda x: None)
    if fresh:
        for _ in range(40):
            rt._cerebellum.feel_loom(0.1, False)               # …и норма набегания: на открытой дороге ноги просят газ
            if v > 0.0:
                rt._cerebellum.feel_pace(float(v), 0.3, False)   # …и свой ход — тот, каким тело здесь едет
    return rt, Wheel(rt)


def feet_of(wheel):
    """Педаль ног стенда тем же путём, что живьём: чувства → таблица векторов → пара антагонистов."""
    senses = {s: None for s in vectors.SENSES}
    senses.update(wheel._senses())
    return wheel._feet(vectors.settle(senses))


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


class Road:
    """Дорога стенда: ось — прямая вдоль x, на ней дуги `bends` = [(начало по оси, длина, кривизна), …], м и 1/м (вправо —
    плюс); кромки — ±`half` от оси; левая кромка — пунктир, если `dash` = (штрих, период), м. Точки кромок (`pts`, сторона
    каждой — `side`: −1 левая, +1 правая) — то, что глаз стенда кладёт в линии теменной коры."""

    def __init__(self, half, bends=(), dash=None, step=0.25, extra=()):
        s = np.arange(-40.0, 900.0, step)
        psi = np.zeros_like(s)
        for s0, arc, k in bends:
            psi += k * np.clip(s - s0, 0.0, arc)
        self.s, self.psi, self.half, self.step = s, psi, float(half), float(step)
        self.k = np.zeros_like(s)
        for s0, arc, k in bends:
            self.k += np.where((s >= s0) & (s < s0 + arc), k, 0.0)
        self.x = -40.0 + np.concatenate(([0.0], np.cumsum(np.cos(psi[:-1]) * step)))
        self.y = np.concatenate(([0.0], np.cumsum(np.sin(psi[:-1]) * step)))
        nx, ny = -np.sin(psi), np.cos(psi)                                        # нормаль вправо
        on = np.ones(s.size, dtype=bool) if dash is None else (np.mod(s, dash[1]) < dash[0])
        xs, ys = [(self.x - half * nx)[on], self.x + half * nx], [(self.y - half * ny)[on], self.y + half * ny]
        sides = [-np.ones(int(on.sum())), np.ones(s.size)]
        for off in extra:                                                         # ещё линия дороги (кромка соседней полосы)
            xs.append(self.x + off * nx)
            ys.append(self.y + off * ny)
            sides.append(np.full(s.size, np.sign(off)))
        self.pts = (np.concatenate(xs), np.concatenate(ys))
        self.side = np.concatenate(sides)

    def point(self, s_ax, off) -> tuple:
        """Точка мира на пути `s_ax` по оси (м) со сдвигом `off` вбок от оси (вправо — плюс)."""
        i = np.clip(np.round((np.asarray(s_ax, dtype=float) + 40.0) / self.step).astype(int), 0, self.s.size - 1)
        return self.x[i] - off * np.sin(self.psi[i]), self.y[i] + off * np.cos(self.psi[i])

    def at(self, car) -> tuple:
        """(снос тела от оси, м, вправо — плюс; курс тела от курса дороги, рад; путь по оси, м)."""
        i = int(np.argmin((self.x - car.x) ** 2 + (self.y - car.y) ** 2))
        off = (car.x - self.x[i]) * -math.sin(self.psi[i]) + (car.y - self.y[i]) * math.cos(self.psi[i])
        return float(off), float(car.yaw - self.psi[i]), float(self.s[i])


def body_frame(car, px, py) -> tuple:
    """Точки мира → система тела: (вперёд, вбок — вправо плюс), м."""
    c, s = math.cos(car.yaw), math.sin(car.yaw)
    dx, dy = np.asarray(px) - car.x, np.asarray(py) - car.y
    return dx * c + dy * s, -dx * s + dy * c


def box(s0, off, half_len, half_wid, road) -> tuple:
    """Стоящее на дороге — прямоугольник вдоль оси (центр на пути `s0` со сдвигом `off`), его контур точками мира через 0.25 м."""
    u = np.arange(-half_len, half_len + 1e-9, 0.25)
    w = np.arange(-half_wid, half_wid + 1e-9, 0.25)
    ss = np.concatenate((s0 + u, s0 + u, np.full(w.size, s0 - half_len), np.full(w.size, s0 + half_len)))
    oo = np.concatenate((np.full(u.size, off - half_wid), np.full(u.size, off + half_wid), off + w, off + w))
    return road.point(ss, oo)


def see(rt, car, road, things=(), noise=None):
    """ГЛАЗ СТЕНДА — в теменную кору стенда то, что видел бы живой глаз: пространство едет ходом тела (`carry`), кромки дороги
    ложатся в линии (энергия 1 на точку, `noise` — множители энергии левой и правой кромки этого тика), земля перед телом —
    в стоящее «не стоит», контур стоящего (`things` — точки мира) — «стоит»; всё в ±45° от курса. Наружу — поле дуг в мир
    глаза дома тем же законом, что живьём (`Vision._ground_step`: охват по прожитому времени до касания, спрос в мере
    прожитой настойчивости)."""
    par, cb, iw = rt.vision.parietal, rt._cerebellum, rt.vision.world
    par.carry(car.v * DT / EYE_H, car.turn * car.v * DT, DT, MOMENT_S, car.v / EYE_H if car.v > 0.0 else None, NOSE / EYE_H)
    fx, fy = body_frame(car, *road.pts)
    lx = Parietal.LINES
    near = ((fx >= EYE_H) & (fx <= lx[0][1] * EYE_H) & (np.abs(fy) <= lx[1][0] * EYE_H)
            & (np.abs(np.arctan2(fy, fx)) <= VIEW))
    e = np.ones(int(near.sum()))
    if noise is not None:
        nl, nr = noise
        e = np.where(road.side[near] < 0.0, nl, nr) * e
    par.lines.see(fx[near] / EYE_H, fy[near] / EYE_H, e, total=True)
    i0 = int(np.argmin((road.x - car.x) ** 2 + (road.y - car.y) ** 2))
    ss, oo = np.meshgrid(road.s[i0] + np.arange(1.0, 60.0, 1.0), np.arange(-road.half - 3.0, road.half + 3.01, 0.5))
    gx, gy = road.point(ss.ravel(), oo.ravel())
    px, py, st = [gx], [gy], [np.zeros(gx.size)]
    for tx, ty in things:
        px.append(tx)
        py.append(ty)
        st.append(np.ones(np.asarray(tx).size))
    bx, by = body_frame(car, np.concatenate(px), np.concatenate(py))
    stand = np.concatenate(st)
    vis = (bx > 0.0) & (np.abs(np.arctan2(by, bx)) <= VIEW)
    if len(things):
        # глаз видит стоящее — и не видит того, что за ним: точка дальше стоящего в том же направлении (±1°) закрыта
        ang, rng = np.arctan2(by, bx), np.hypot(bx, by)
        bins = np.round(np.degrees(ang)).astype(np.int64)
        wall = {}
        for b, r in zip(bins[stand > 0.5], rng[stand > 0.5]):
            wall[int(b)] = min(wall.get(int(b), np.inf), float(r))
        behind = np.array([r > wall.get(int(b), np.inf) + 0.3 for b, r in zip(bins, rng)])
        vis &= ~behind | (stand > 0.5)
    par.see_stands(bx[vis] / EYE_H, by[vis] / EYE_H, stand[vis], bx[vis] / EYE_H)
    own = cb.own_pace()
    pace = max(car.v, own if own is not None else 0.0)
    toward, insist, free, edge, close = par.field(reach_of(pace, cb.loom_limit()) / EYE_H, car.turn * EYE_H)
    iw.update({"open": toward / EYE_H, "insist": insist, "free": free * EYE_H if free == free else float("nan"),
               "edge": edge * EYE_H if edge == edge else float("nan"),
               "flow": car.v * close / EYE_H if close == close else float("nan")})
    iw["ask"] = ask_of(iw["open"], insist, cb.insist_limit())


def pursue(car, road, place=0.0, quad=False) -> float:
    """Руль УЧИТЕЛЯ стенда — чистое преследование оси (со сдвигом `place`) на упреждении в секунду хода (не меньше 4 м): руль
    мира, не тела."""
    s_ax = road.at(car)[2]
    look = max(4.0, car.v * 1.0)
    tx, ty = road.point(s_ax + look, place)
    fx, fy = body_frame(car, tx, ty)
    k = 2.0 * float(fy) / max(float(fx * fx + fy * fy), 1e-6)
    return float(np.clip(math.copysign(math.sqrt(abs(k) / QUAD), k) if quad else k / G_TRUE, -1.0, 1.0))


def teach(rt, wheel, road, v, secs, place=0.0, quad=False, things=(), noise=None):
    """УЧИТЕЛЬ ведёт тело по дороге `secs` секунд мира (`foreign`): глаз стенда кладёт увиденное в теменную кору, нормы мира
    (нагрузка, поворот, набегание, поток, настойчивость поля, ход) проживаются, как живьём."""
    car = Car(v, quad=quad)
    car.y = place
    for _ in range(int(secs / DT)):
        see(rt, car, road, things, None if noise is None else noise())
        drive(rt, wheel, car, foreign=True, teacher_steer=pursue(car, road, place, quad), teacher_gas=0.3)
        rt._cerebellum.feel_pace(car.v, 0.3, False)
    return car


def fresh_space(rt):
    """Тело перенесли на старт — пространство начинает с чистого листа (перенос ходом не знает телепорта)."""
    rt.vision.parietal = Parietal()


def ride(rt, wheel, car, road, things=(), noise=None, feet=False):
    """Тик на дороге стенда: глаз видит её (и стоящее), тело едет само."""
    see(rt, car, road, things, noise)
    return drive(rt, wheel, car, feet=feet)


def drive(rt, wheel, car, foreign=False, teacher_steer=0.0, teacher_gas=0.0, head=None, eye_v=None, feet=False):
    """Один тик руля и кузова порядком живого: мир применил прошлую команду (свою или учителя) → тело прожило кадр
    (`live_frame`: пары и долг рук) → руки и ноги дали команду (`_motor_emit`). `head` — голова хоста (её оси входят в закон и
    шагают тягами звеньев позы); `eye_v` — ход, который читает глаз, если он врёт (иначе — ход кузова); `feet` — педаль ног
    ведёт ход кузова (иначе ход стоит)."""
    cmd = teacher_steer if foreign else wheel._motor_steer
    w = car.step(cmd)
    g_lon = 0.0
    if feet and not foreign:
        pedal = wheel._motor_throttle
        g_lon = (K_FEET * max(0.0, pedal) * (1.0 - car.v / V_FEET) - (ROLL if car.v > 0.0 else 0.0)
                 + (8.0 * min(0.0, pedal) if car.v > 0.0 else 0.0))
        car.v = max(0.0, car.v + g_lon * DT)
    law = {"eye_h": EYE_H, "nose": NOSE, "g_lat": car.v * w, "g_lon": g_lon, "yaw_rate": w, "steer": car.wheel,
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


def clearance(car, road, s0, off, half_len, half_wid) -> float:
    """Зазор между кузовом тела (от 3 м за глазом до переда `NOSE`, ±`HALF_W` вбок — в системе тела) и контуром стоящего, м:
    касание — ноль."""
    tx, ty = box(s0, off, half_len, half_wid, road)
    fx, fy = body_frame(car, tx, ty)
    dx = np.maximum(np.maximum(fx - NOSE, -3.0 - fx), 0.0)
    dy = np.maximum(np.abs(fy) - HALF_W, 0.0)
    return float(np.hypot(dx, dy).min())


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
    rt, wheel = house(v=0.0)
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
    rtf, wheelf = house(v=V_BODY)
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

    print("ⓓ ④ база головы и упор шеи — глаз за своим диапазоном тянет голову, долг отпускает тягу в упор, без глаза — база")
    target = {"body": 2.9}
    rt2, wheel2 = house(cb=cb)                                   # то же тело, прожитые звенья; пути нет — голову ведёт глаз
    head2 = Head()
    head2.yaw = NECK_MAX_RAD                                     # голова уже в упоре — судится, как тяга в него гаснет
    cb2 = rt2._cerebellum

    def hold_eye():
        # глаз держит точку мира `target` (в системе тела): в голове она там, где её оставил поворот головы (VOR)
        rt2._gaze_hold["dir"] = None if target["body"] is None else (target["body"] - head2.yaw, 0.0)
    t2, at_stop, released = 0.0, None, None
    while t2 < 12.0:
        hold_eye()
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        t2 += DT
        if at_stop is None and abs(head2.yaw) >= NECK_MAX_RAD:
            at_stop = t2
        if at_stop is not None and released is None and abs(wheel2._pose["neck"]["pull"]) <= 0.1:
            released = t2 - at_stop
        if released is not None and t2 - at_stop > released + 1.0:
            break
    check("тяга в упор гаснет ≤ 2 с упора", released is not None and released <= 2.0,
          f"за {released} с, долг {cb2.neck.debt:.2f} рад")
    from process.wheel import EYE_RANGE
    loops = 5.0 * math.e * math.e * max(cb2.neck.lag, DT)
    target["body"] = -0.5
    turned = None
    for i in range(int(loops / DT) + 1):
        hold_eye()
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        if turned is None and head2.yaw <= -(0.5 - EYE_RANGE) / 3.0:
            turned = (i + 1) * DT
    check("глаз за своим диапазоном на −0.5 рад — голова разгружает его на треть излишка не позже пяти петель звена",
          turned is not None, f"за {turned} с при {loops:.1f} с, голова {head2.yaw:+.3f} рад, глаз в голове "
          f"{-0.5 - head2.yaw:+.3f} рад")
    target["body"] = None
    home = None
    for i in range(int(loops / DT) + 1):
        hold_eye()
        tick(rt2, wheel2, head2, 0.0, 0.0, gas_asked=1.0)
        if home is None and abs(head2.yaw) <= 0.05:
            home = (i + 1) * DT
    check("взгляд вернулся в центр — голова у базы не позже пяти петель звена", home is not None,
          f"за {home} с при {loops:.1f} с, голова {head2.yaw:+.3f} рад")

    print("ⓔ ⑦ проба ног — толчки газа из покоя, впереди свободно")
    rt3, wheel3 = house(v=0.0)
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
    rt4, wheel4 = house(v=V_BODY)
    cb4 = rt4._cerebellum
    car = Car(V_BODY)
    for i in range(int(20.0 / DT)):
        drive(rt4, wheel4, car, foreign=True, teacher_steer=0.2 * math.sin(2.0 * math.pi * 0.3 * i * DT), teacher_gas=0.3)
    check("ответ рук и ног не прожит учителем", cb4.hands.gain() is None and cb4.feet.gain() is None,
          f"руки {cb4.hands.gain()} · ноги {cb4.feet.gain()} (пар рук {cb4.hands._w:.0f})")
    check("долгов у рук и ног нет", cb4.hands.debt == 0.0 and cb4.feet.debt == 0.0,
          f"руки {cb4.hands.debt:.3f} · ноги {cb4.feet.debt:.3f}")

    print("ⓥ поле дуг ведёт руки: шум линий тело не качает, изгиб берёт поле, потом прямо")
    straight_road = Road(1.75)                                         # полоса: линии в ±1.75 м, как у живой полосы
    rng_v = np.random.default_rng(1)

    def jitter():
        return float(rng_v.uniform(0.5, 1.5)), float(rng_v.uniform(0.5, 1.5))
    rtq, wheelq = house(v=5.0)
    teach(rtq, wheelq, straight_road, 5.0, 20.0, noise=jitter)        # нормы — под миром с тем же шумом линий
    fresh_space(rtq)
    car = Car(5.0)
    worst_q, head_q, wheel_q = 0.0, 0.0, []
    for i in range(int(10.0 / DT)):
        ride(rtq, wheelq, car, straight_road, noise=jitter())
        off_q, err_q, _s = straight_road.at(car)
        worst_q, head_q = max(worst_q, abs(off_q)), max(head_q, abs(math.degrees(err_q)))
        wheel_q.append(wheelq._motor_steer)
    check("ⓥ1 шум линий: тело в 0.3 м от оси и курс в 1°", worst_q <= 0.3 and head_q <= 1.0,
          f"снос до {worst_q:.2f} м · курс до {head_q:.2f}° · |руль| p90 {float(np.percentile(np.abs(wheel_q), 90)):.3f} · "
          f"ответ рук {rtq._cerebellum.hands.gain()}")
    # живьём (prereg11 E1, 09-25): линии БЛУЖДАЛИ — логарифм показания гулял с разбросом ~0.15, жил ~7 тиков
    rng_b = np.random.default_rng(7)
    wander = np.zeros(2)

    def wandering():
        wander[:] = 0.85 * wander + math.sqrt(1.0 - 0.85 ** 2) * 0.15 * rng_b.standard_normal(2)
        return math.exp(wander[0]), math.exp(wander[1])
    rtb, wheelb = house(v=2.5)
    teach(rtb, wheelb, straight_road, 2.5, 20.0, noise=wandering)
    fresh_space(rtb)
    carb = Car(2.5)
    worst_b = 0.0
    for i in range(int(30.0 / DT)):
        ride(rtb, wheelb, carb, straight_road, noise=wandering())
        worst_b = max(worst_b, abs(straight_road.at(carb)[0]))
    check("ⓥ2 блуждающие линии 30 с на 2.5 м/с: в своей полосе", worst_b <= 1.75 - 0.9, f"снос до {worst_b:.2f} м")
    bend = Road(1.75, bends=[(20.0, 40.0, 0.02)])                      # прямая 20 м → дуга κ 0.02 на 40 м → прямая
    rt5, wheel5 = house(v=5.0)
    cb5 = rt5._cerebellum
    teach(rt5, wheel5, bend, 5.0, 30.0)
    for lap in range(2):                                               # второй круг: руки прожиты первым
        fresh_space(rt5)
        car = Car(5.0)
        worst_off, end_err, after = 0.0, None, None
        for i in range(int(20.0 / DT)):
            ride(rt5, wheel5, car, bend)
            off, err, s_ax = bend.at(car)
            worst_off = max(worst_off, abs(off))
            if end_err is None and s_ax >= 60.0:
                end_err = err
            if after is None and s_ax >= 60.0 + 3.0 * 5.0:
                after = (abs(wheel5._motor_steer), abs(math.degrees(err)))
    check("ⓥ3 изгиб 0.02 на 40 м: в своей полосе, в конце дуги курс в ±20% поворота, через 3 с колесо в 0.05 от прямой и курс в 3°",
          worst_off <= 1.75 - 0.9 and end_err is not None and abs(end_err) <= 0.2 * 0.8 and after is not None
          and after[0] <= 0.05 and after[1] <= 3.0,
          f"снос до {worst_off:.2f} м · курс в конце дуги {math.degrees(end_err) if end_err is not None else float('nan'):+.1f}° "
          f"при повороте {math.degrees(0.8):.0f}° · через 3 с руль {after[0] if after else float('nan'):.3f}, курс "
          f"{after[1] if after else float('nan'):.1f}° · лаг рук {cb5.hands.lag:.2f} с")
    ring = Road(1.75, bends=[(20.0, 48.0, 0.025)])
    rtu, wheelu = house(v=8.0)
    teach(rtu, wheelu, ring, 8.0, 12.0, quad=True)
    for lap in range(2):
        fresh_space(rtu)
        caru = Car(8.0, quad=True)
        worst_u, end_u = 0.0, None
        for i in range(int(14.0 / DT)):
            ride(rtu, wheelu, caru, ring)
            off, err, s_ax = ring.at(caru)
            worst_u = max(worst_u, abs(off))
            if end_u is None and s_ax >= 68.0:
                end_u = err
    check("ⓥ4 изгиб кольца 0.025 на 48 м, 8 м/с, руль-квадрат: в своей полосе, курс в конце в ±20% поворота дороги",
          worst_u <= 1.75 - 0.9 and end_u is not None and abs(end_u) <= 0.2 * 0.025 * 48.0,
          f"снос до {worst_u:.2f} м · курс в конце {math.degrees(end_u) if end_u is not None else float('nan'):+.1f}° при "
          f"повороте {math.degrees(0.025 * 48.0):.0f}° · руль {caru.wheel:+.3f}")
    gentle = Road(1.75, bends=[(20.0, 240.0, 0.01)])
    rty, wheely = house(v=8.0)
    teach(rty, wheely, gentle, 8.0, 20.0)
    fresh_space(rty)
    cary = Car(8.0)
    worst_y = 0.0
    for i in range(int(34.0 / DT)):
        ride(rty, wheely, cary, gentle)
        off, err, s_ax = gentle.at(cary)
        if 20.0 <= s_ax <= 260.0:
            worst_y = max(worst_y, abs(off))
    check("ⓥ5 пологий изгиб 0.01 на 240 м, 8 м/с: в своей полосе", worst_y <= 1.75 - 0.9, f"снос до {worst_y:.2f} м")
    turns = Road(1.75, bends=[(15.0 + 40.0 * j, 5.0, 0.06) for j in range(10)])
    rtz, wheelz = house(v=5.0)
    teach(rtz, wheelz, turns, 5.0, 40.0, quad=True)
    fresh_space(rtz)
    carz = Car(5.0, quad=True)
    miss, j = [], 0
    for i in range(int(120.0 / DT)):
        if j >= 10:
            break
        ride(rtz, wheelz, carz, turns)
        off, err, s_ax = turns.at(carz)
        if j < 10 and s_ax >= 15.0 + 40.0 * j + 5.0 + 20.0:
            miss.append(abs(err) / 0.3)
            j += 1
    check("ⓥ6 курс через 4 с после поворота дороги ~17° в ±20% его — в последних трёх",
          len(miss) == 10 and float(np.mean(miss[-3:])) <= 0.2,
          f"промахи {[round(m, 2) for m in miss]} · лаг рук {rtz._cerebellum.hands.lag:.2f} с")
    small = Road(1.75, bends=[(1.5, 1.5, 0.07 / 1.5)])
    rts, wheels = house(v=V_BODY)
    teach(rts, wheels, small, V_BODY, 10.0, quad=True)                 # свой ход прожит учителем (8), тело трогается
    fresh_space(rts)
    cars = Car(1.5, quad=True)
    t_s, early, peak_s, over_s = None, 0.0, 0.0, 0.0
    for i in range(int(16.0 / DT)):
        ride(rts, wheels, cars, small)
        if t_s is None and abs(cars.wheel) > 0.0:
            t_s = i * DT
        if t_s is not None and i * DT - t_s <= 0.5:
            early = max(early, abs(cars.wheel))
        peak_s = max(peak_s, abs(cars.wheel))
        over_s = max(over_s, cars.yaw / 0.07)
    land_s = abs(cars.yaw - 0.07) / 0.07
    check("ⓥ7 свежие руки, поворот дороги ~4° на 1.5 м/с: руль за 0.5 с ≤ 0.3, пик ≤ 0.5, курс ≤ 1.3 поворота, за 15 с в ±30%",
          t_s is not None and early <= 0.3 and peak_s <= 0.5 and over_s <= 1.3 and land_s <= 0.3,
          f"первый ход колеса {t_s} с · руль за 0.5 с {early:.2f} · пик {peak_s:.2f} · курс до {over_s:.2f} поворота · промах {land_s:.2f}")

    print("ⓝ центровка — поле держит середину дороги, где жило")
    wide = Road(3.5)
    rtn, wheeln = house(v=V_BODY)
    teach(rtn, wheeln, wide, V_BODY, 20.0)
    fresh_space(rtn)
    carn = Car(V_BODY)
    carn.y = 1.2
    touched, first = False, None
    for k in range(int(20.0 / DT)):
        ride(rtn, wheeln, carn, wide)
        ask = rtn.vision.world["ask"]
        if first is None and ask is not None and abs(ask) > 0.0:
            first = ask
        touched = touched or abs(carn.y) > 3.5 - 0.9
    check("первая просьба поля — к середине (влево)", first is not None and first < 0.0, f"спрос {first}")
    check("20 с без выезда за кромку", not touched, f"|y| в конце {abs(carn.y):.2f} м")
    check("в конце |y| ≤ 0.6 м и курс в 3°", abs(carn.y) <= 0.6 and abs(math.degrees(carn.yaw)) <= 3.0,
          f"y {carn.y:+.2f} м · курс {math.degrees(carn.yaw):+.2f}°")

    print("ⓝ′ пунктир: левая линия полосы — штрих 3 м на 12 м, правая сплошная; старт в 0.5 м левее оси полосы")
    dashed = Road(1.75, dash=(3.0, 12.0), extra=(-5.25,))
    rtd, wheeld = house(v=V_BODY)
    teach(rtd, wheeld, dashed, V_BODY, 20.0)
    fresh_space(rtd)
    card = Car(V_BODY)
    card.y = -0.5
    touched_d, first_d = False, None
    for k in range(int(20.0 / DT)):
        ride(rtd, wheeld, card, dashed)
        ask = rtd.vision.world["ask"]
        if first_d is None and ask is not None and abs(ask) > 0.0:
            first_d = ask
        touched_d = touched_d or abs(dashed.at(card)[0]) > 1.75 - 0.9
    off_d, err_d, _s = dashed.at(card)
    check("первая просьба поля — к оси (вправо)", first_d is not None and first_d > 0.0, f"спрос {first_d}")
    check("20 с в своей полосе, в конце |снос| ≤ 0.3 м и курс в 3°",
          not touched_d and abs(off_d) <= 0.3 and abs(math.degrees(err_d)) <= 3.0,
          f"выезд {touched_d} · снос {off_d:+.2f} м · курс {math.degrees(err_d):+.2f}°")

    print("ⓞ стоящее в полосе — поле закрывает его дуги, тело обходит в свободную сторону")
    lane = Road(1.75)
    parked = (50.0, -1.4, 2.25, 0.95)                                   # машина у левой кромки, наполовину в полосе
    rto, wheelo = house(v=V_BODY)
    curvy = Road(1.75, bends=[(20.0, 40.0, 0.02), (80.0, 40.0, -0.02)])
    teach(rto, wheelo, curvy, V_BODY, 20.0)                             # нормы прожиты учителем, руки — своей ездой по изгибам
    fresh_space(rto)
    caro = Car(V_BODY)
    for k in range(int(16.0 / DT)):
        ride(rto, wheelo, caro, curvy)
    fresh_space(rto)
    caro = Car(V_BODY)
    thing = box(*parked, lane)
    walls = tuple(lane.point(np.arange(0.0, 160.0, 0.5), np.full(320, side * (1.75 + 2.5))) for side in (-1.0, 1.0))
    gap, worst_o, first_o = float("inf"), 0.0, None
    for k in range(int(10.0 / DT)):
        ride(rto, wheelo, caro, lane, things=(thing,) + walls)
        ask = rto.vision.world["ask"]
        if first_o is None and ask is not None and abs(ask) > 1e-3:
            first_o = ask
        gap = min(gap, clearance(caro, lane, *parked))
        worst_o = max(worst_o, abs(lane.at(caro)[0]))
    passed = lane.at(caro)[2] > parked[0] + parked[2]
    check("обходит справа, не касаясь, и остаётся на дороге", passed and gap > 0.0 and worst_o <= 1.75 + 0.9
          and first_o is not None and first_o > 0.0,
          f"первый спрос {first_o} · зазор до {gap:.2f} м · снос до {worst_o:.2f} м · прошла {passed} · "
          f"ответ рук {rto._cerebellum.hands.gain()}")

    print("ⓘ ④ ноги — стена и ход учителя")
    rt7, wheel7 = house(v=0.0, cb=cb3)                           # ноги прожиты пробой (ⓔ)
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
    rt8, wheel8 = house(v=0.0)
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
        rtk, wheelk = house(v=V_BODY, cb=cb)
        rtk._video_stream._depth_law = {"nose": 1.0, "eye_h": 1.5}
        headk = Head()
        getattr(cb, name).forgive()
        for _ in range(int(2.0 / DT)):
            tick(rtk, wheelk, headk, a_lat, a_lat, a_lon=a_lon, pedal=-1.0 if a_lon < 0 else 0.0, gas_asked=1.0)
        gas_k = feet_of(wheelk)[1]
        m = getattr(cb, name)
        check(f"{name}: долг перерос двойную меру, газ ног ≤ 0.05", m.debt >= 2.0 * RANGE and gas_k <= 0.05,
              f"долг {m.debt:.2f} рад при мере {RANGE:.2f} · газ {gas_k:.2f} · угол {math.degrees(getattr(headk, name)):+.1f}°")
        m.forgive()

    print("ⓛ надо повернуть — ноги читают край своей земли по своей дуге: газ уходит ДО изгиба")
    ring_l = Road(1.75, bends=[(60.0, 48.0, 0.025)])
    rtl, wheell = house(v=8.2)
    cbl = rtl._cerebellum
    teach(rtl, wheell, ring_l, 8.2, 20.0)                              # учитель прожил кольцо: прямая, изгиб, прямая
    got = {}
    for lab, v_l, s_start in (("вход 9.4 м/с", 9.4, 50.0), ("учитель 8.2 м/с", 8.2, 50.0), ("прямая 9.4 м/с", 9.4, 0.0)):
        fresh_space(rtl)
        carl = Car(v_l)
        carl.x = float(ring_l.point(s_start - 20.0, 0.0)[0])          # подъезд: глаз успевает положить пространство
        for k in range(int(20.0 / v_l / DT)):
            see(rtl, carl, ring_l)
            carl.step(0.0)
        rtl._video_stream.body.v = v_l
        got[lab] = wheell._senses()["edge"]
    check("край своей земли: ≥ 1 в 10 м до изгиба на 9.4 м/с, ≥ 0.5 на 8.2 м/с, ≤ 0.3 на прямой на 9.4 м/с",
          all(x is not None for x in got.values()) and got["вход 9.4 м/с"] >= 1.0 and got["учитель 8.2 м/с"] >= 0.5
          and got["прямая 9.4 м/с"] <= 0.3,
          " · ".join(f"{k}: {x if x is None else round(x, 2)}" for k, x in got.items())
          + f" · предел края {cbl.edge_limit()} 1/с")

    print("ⓜ тело — векторы: одна таблица связей, один закон")

    def st(**kw):
        d = {s: None for s in vectors.SENSES}
        d.update(kw)
        return vectors.settle(d)
    cases = (("открытая дорога", st(loom=0.3, throw=0.1, flow=0.2), {"gas": 0.7, "brake": 0.0}),
             ("стена впереди", st(loom=1.5), {"gas": 0.0, "brake": 0.5}),
             ("бросок сверх", st(loom=0.2, throw=1.2), {"gas": 0.0, "brake": 0.2}),
             ("толчок сверх", st(loom=0.2, push=1.4), {"gas": 0.6}),
             ("край своей земли сверх предела", st(edge=1.4), {"gas": 0.0, "brake": 0.4}),
             ("край своей земли чуть", st(edge=0.3), {"gas": 0.7}),
             ("ничего не прожито", st(), {"gas": 1.0, "brake": 0.0}))
    for lab, got, want in cases:
        check(lab, all(abs(got[k] - v) <= 1e-9 for k, v in want.items()),
              " · ".join(f"{k} {got[k]:.2f}" for k in want))

    print("ⓟ за машиной, стоящей в полосе: педаль за порогом, объезд в просторную сторону")
    rtp, wheelp = house(v=V_BODY)
    rtp._cerebellum.feet = feet                                        # ноги, прожитые с порогом газа (ⓔ′)
    rtp._video_stream._depth_law = {"nose": 1.0, "eye_h": 1.5}
    base = {k: 0.0 for k in ("gas", "brake")}
    thr_p = -feet.bias / feet.gain()
    ped = wheelp._feet({**base, "gas": 0.2})[1]
    check("ноги хотят 0.2 толчка → педаль за порогом", abs(ped - (thr_p + 0.2 * (1.0 - thr_p))) <= 0.02 and ped > thr_p,
          f"педаль {ped:.3f} при пороге {thr_p:.3f}")
    print("ⓟ′ машина посреди полосы, справа стена — поле просит влево")
    lane_p = Road(1.75)
    rtr, wheelr = house(v=V_BODY)
    teach(rtr, wheelr, lane_p, V_BODY, 20.0)
    fresh_space(rtr)
    carr = Car(V_BODY)
    mid_car = box(45.0, 0.0, 2.25, 0.95, lane_p)
    wall = lane_p.point(np.arange(0.0, 120.0, 0.5), np.full(240, 2.6))  # дома у правой кромки
    far = lane_p.point(np.arange(0.0, 120.0, 0.5), np.full(240, -7.5))  # дома за встречной полосой
    first_p = None
    for k in range(int(3.0 / DT)):
        see(rtr, carr, lane_p, things=(mid_car, wall, far))
        drive(rtr, wheelr, carr)
        ask = rtr.vision.world["ask"]
        if first_p is None and ask is not None and abs(ask) > 1e-3:
            first_p = ask
    check("посреди полосы, справа стена → спрос влево", first_p is not None and first_p < 0.0, f"спрос {first_p}")

    print("ⓠ неподвижное сиденье: стоящее тело на уклоне хода не читает, катящееся несёт ход отолитами")
    from process.stream import Stream
    cbs = Cerebellum()
    for _ in range(40):
        cbs.feel_load(0.0, 0.93, False)                                # прожитый продольный толчок — 0.93 м/с² (связка учителя)

    def seat(v0, forces, prev=None):
        body = SimpleNamespace(v=float(v0), yaw=0.0, baseline=0.12, feel=lambda **kw: None)
        me = SimpleNamespace(body=body, rt=SimpleNamespace(_cerebellum=cbs), _g_prev=prev,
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
    rtw, wheelw = house(v=V_BODY, cb=Cerebellum.from_dict(cb5.to_dict()))
    cbw = rtw._cerebellum
    carw = Car(V_BODY)
    lim0 = cbw.lateral_limit()
    rtw.vision.world["ask"], peak = 0.06, 0.0                          # своя дуга: спрос поля держит колесо
    for i in range(int(8.0 / DT)):
        drive(rtw, wheelw, carw)
        peak = max(peak, abs(carw.turn) * carw.v * carw.v)
    lim1 = cbw.lateral_limit()
    rtw.vision.world["ask"] = None
    for i in range(int(8.0 / DT)):
        drive(rtw, wheelw, carw, foreign=True, teacher_steer=0.5)
    lim2 = cbw.lateral_limit()
    check("своя дуга нормы не двигает", lim1 == lim0, f"боковой предел {lim0} → {lim1} (свой бросок до {peak:.2f} м/с²)")
    check("та же дуга, которой везёт мир, — двигает", lim2 is not None and lim2 != lim1, f"{lim1} → {lim2}")

    ok = all(OK)
    print(f"\nВЕРДИКТ: {'PASS' if ok else 'FAIL'} ({sum(OK)}/{len(OK)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
