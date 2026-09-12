"""Запись → ровно то, что видит СУБСТРАТ. Одна функция, которую зовут пробы-гейты.

Капчур сохраняет глубину в МЕТРАХ (небо = 1000), а канал субстрата — это БЛИЗОСТЬ: живой мир
пропускает камеру через `carla_host.nearness` (`clip(1 − d/VIEW_M)·16`) ДО того, как глубина дойдёт
до органа, и сам `carla_host` предупреждает: «anything replaying them must pass through here».

⚠⚠ Предупреждение не сработало ДВАЖДЫ, и это молчаливый стык, а не небрежность: каждая проба грузила
`depths.npy` сама, поэтому ошибка была невидима — код не падает, числа выглядят правдоподобно.
07-26 так были испорчены шесть проб; 07-29 набор проб карты повторил то же самое с нуля. Мерено на
400 кадрах `carla_full`, ОДИН И ТОТ ЖЕ сегментатор:

    канал        масок  крупнейшая маска  НЕБА В НЕЙ  горизонт y0  масса>gate
    МЕТРЫ            2             18.4%         91%          29%        4.5%
    nearness         2             18.5%         29%          30%        6.2%

⊙⊙ И вот чем этот стык коварен: он НЕ МЕНЯЕТ, сколько вещей найдено — счёт масок, их размеры и даже
горизонт совпадают. Он меняет, ЧТО ЭТО ЗА ВЕЩИ: на метрах небо становится ближайшей к бамперу
поверхностью и забирает крупнейшую маску себе целиком (91% её пикселей — небо). Проба выглядит
здоровой и учит субстрат небу.
⚠ Мерить это надо ИМЕННО СОДЕРЖИМЫМ маски. Первая версия замера шла по горизонту `y0` и размеру
крупнейшей маски на 120 кадрах — там метры давали y0 = 50% («аварийный откат»), и это НЕ
воспроизвелось на 400: оба канала дают ~29%. Бар в абсолютном счёте перевернулся от объёма выборки,
как ему и свойственно.

⊙ Поэтому глубина отсюда выходит УЖЕ каналом субстрата, и трогать `depths.npy` руками пробе больше
незачем — ошибка становится невыразимой, а не запрещённой.
"""
import math
import os

import numpy as np
from utils.swallow import swallowed

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: ⊗⊗⊗⊗ СТОЛБЦЫ `poses.npy` — ОДНО ОБЪЯВЛЕНИЕ НА ЧЕТЫРЕ ЗАХВАТА И ОДНОГО ЧИТАТЕЛЯ.
#: До 08-25 одно имя файла несло ЧЕТЫРЕ РАЗНЫЕ РАСКЛАДКИ: `carla_drive_capture` писал 3 столбца
#: (x,y,yaw), `carla_route_capture` — 4 (…,lap), `carla_wander_capture` — тоже 4, но четвёртым
#: СКОРОСТЬ, `carla_drive_route_capture` — 5 (…,lap,speed). А `Recording.lap` читает столбец 3
#: ВСЕГДА ⇒ на записи «wander» он возвращал СКОРОСТЬ как номер круга, а на «drive» падал бы
#: индексом. Номер и величина в одном столбце — ровно тот класс, что «номер нельзя ни зажать, ни
#: сравнить»: обе стороны правдоподобны, и разойтись им негде.
#: ⊙ И ШЕСТЫМ-СЕДЬМЫМ ЗДЕСЬ ПОЯВЛЯЮТСЯ ТАНГАЖ И КРЕН, которых не было ни у одного захвата, хотя
#: `t.rotation` держался в руке целиком и `yaw` брался из него же. Без них горизонт записи
#: заморожен на 0.5, то есть правка 08-24 (посадка вместо детектора, −18 → −1.0 мрад) жива у
#: MetaDrive и отсутствует у всей `media`.
#: ⚠ Захваты живут на ДРУГОМ интерпретаторе (`.venv-carla10`, без torch) — этот модуль там
#: импортируется (проверено 08-25), поэтому раскладка им ПРОВОД, а не комментарий.
#: ⊗⊗⊗⊗ И ВОСЬМЫМ — ВЫСОТА ГЛАЗА, МЕРЕНАЯ У МИРА, А НЕ ОБЪЯВЛЕННАЯ КОНСТАНТОЙ. `EYE_H_M = 1.5`
#: держал всю `media`, и он ВРЁТ: корень машины CARLA сидит на 0.198 м НИЖЕ дороги (колёса ниже
#: корня), так что камера, привинченная на `z=1.5` от корня, стои́т над дорогой **1.302 м** —
#: промах **+15.2%**. Мерено 08-25 (`carla_body_sense_probe` ③), тот же класс, что у MetaDrive,
#: где такое же объявление врало на 36% ровно по той же причине.
#: ⊙ И ПОКАДРОВО, а не одним числом: подвеска дышит, и высота глаза дышит с ней — у MetaDrive это
#: давно так (`eye_height_m` читается живьём), у записей не было вовсе.
# ⊗⊗⊗⊗ КОМАНДЫ ЗДЕСЬ НЕ БЫЛО, И ЭТО ЗАПИРАЛО ВОЖДЕНИЕ ЦЕЛИКОМ. Судья вождения обязан спросить
# «что я сделал → что из этого вышло», а запись несла только ИСХОД (поза, скорость, тангаж) и ни
# слова о РУЛЕ и ПЕДАЛИ. Мерено 08-27 (`drive_born_probe`): прожитый акт тела, восстановленный из
# позы, не несёт о следующем виде НИЧЕГО (прибавка −0.002), и разделить «команда слаба» от «связи
# нет» было НЕЧЕМ. Два столбца стоят дёшево и снимают вопрос.
# ⊙ Старые записи (5 и 8 столбцов) читаются как раньше: `command_at` вернёт None, и это говорится
# вслух, а не подменяется нулями.
# ⊗⊗⊗⊗ И ТЕЛА В ЗАПИСИ ТОЖЕ НЕ БЫЛО (08-28, рамка Игоря «один нормальный прогон со всеми камерами
# и что ещё берётся из внутренних данных — положение тела, перегрузки»). Вестибуляр в ЖИВОМ тракте
# читается с ДАТЧИКА (`sensor.other.imu` на кузове: `ay` боковая удельная сила · `ax` продольная ·
# `gz` гироскоп), и это не арифметика: отолиты чувствуют УСКОРЕНИЕ, а не `(v − v_prev)/dt`. В записи
# же не было ни одной из трёх, и всякая проба, которой нужен вестибуляр, обязана была его ВЫДУМАТЬ
# из позы — то есть спросить у следствия то, чем живёт причина.
# ⊙ Единица и знак объявлены ТАМ ЖЕ, где живой тракт (`carla_host`), и одной строкой: у CARLA оси
# кузова x вперёд · y вправо.
POSE_COLS = ("x", "y", "yaw", "lap", "speed", "pitch", "roll", "eye_h", "steer", "throttle",
             "g_lat", "g_lon", "yaw_rate")
POSE_N = len(POSE_COLS)
_POSE_XY = (POSE_COLS.index("x"), POSE_COLS.index("y"))
_POSE_LAP = POSE_COLS.index("lap")
_POSE_PITCH = POSE_COLS.index("pitch")
_POSE_ROLL = POSE_COLS.index("roll")
_POSE_EYE_H = POSE_COLS.index("eye_h")
_POSE_STEER = POSE_COLS.index("steer")
_POSE_THROTTLE = POSE_COLS.index("throttle")
_POSE_SPEED = POSE_COLS.index("speed")
_POSE_YAW = POSE_COLS.index("yaw")
_POSE_G_LAT = POSE_COLS.index("g_lat")
_POSE_G_LON = POSE_COLS.index("g_lon")
_POSE_YAW_RATE = POSE_COLS.index("yaw_rate")
# ⊙ ШАГ ЗАХВАТА — ПО ЗАМЕРУ САМОЙ ЗАПИСИ, а не по декларации капчура. Здесь стояло 0.3 («вся media
#   снята одним капчуром: FPS 10, CAPTURE_EVERY 3»), а `carla_full` снята другим (`carla_drive_route_capture`):
#   медиана |Δпозы|/скорость по всем кадрам = 0.200 с (p10…p90 0.199…0.204) — мерено 09-09, когда
#   одометрия тела ушла от позы ровно в полтора раза. У кого две декларации — две правды, и это
#   была та самая вторая. Все производные тела (перегрузка, рыскание, проезд за кадр) идут отсюда.
FRAME_DT = 0.2


class Recording:
    """Кадры ⊕ глубина В КАНАЛЕ СУБСТРАТА ⊕ позы (эталон, судит ЗАПИСЬ, не узнавание)."""

    def __init__(self, name: str, n: "int | None" = None):
        self._bodies = None                              # тело на водителя — рождается первым звонком
        self.dir = os.path.join(_ROOT, "media", name)
        self.name = name
        self.frames = np.load(os.path.join(self.dir, "frames.npy"), mmap_mode="r")
        dp = os.path.join(self.dir, "depths.npy")
        self._depths = np.load(dp, mmap_mode="r") if os.path.exists(dp) else None
        rp = os.path.join(self.dir, "frames_right.npy")
        self._rights = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
        # ⭐ ПЕРИФЕРИЯ — ОТДЕЛЬНЫЙ ИСТОЧНИК СО СВОИМ ЗАКОНОМ, и закон лежит РЯДОМ С КАДРАМИ, а не
        # выводится из формы массива: угол и размер независимы. Записи до 08-28 её не несут, и это
        # говорится вслух (`has_wide`), а не подставляется молчанием.
        wp = os.path.join(self.dir, "frames_wide.npy")
        self._wides = np.load(wp, mmap_mode="r") if os.path.exists(wp) else None
        lp = os.path.join(self.dir, "wide.npy")
        self._wide = tuple(np.load(lp).tolist()) if os.path.exists(lp) else None
        pp = os.path.join(self.dir, "poses.npy")
        self.poses = np.load(pp) if os.path.exists(pp) else None
        # ⊙ ЗАПИСЬ ЖИВОГО МИРА ПО ТИКАМ (09-12, `scripts/carla_live_capture.py`) несёт ВРЕМЯ МИРА каждого кадра: её шаг
        #   берётся по нему, а каналы и отолиты — с датчика, как у живого тела (`body_at`, `drive`). Записи без него
        #   читаются как прежде, побитово: шаг `FRAME_DT`, каналы — приращение курса позы.
        tp = os.path.join(self.dir, "times.npy")
        self.t = np.load(tp) if os.path.exists(tp) else None
        lim = [len(self.frames)]
        if self._depths is not None:
            lim.append(len(self._depths))
        if self.poses is not None:
            lim.append(len(self.poses))
        if self.t is not None:
            lim.append(len(self.t))
        if n:
            lim.append(int(n))
        self.n = min(lim)
        self.dt = float(np.median(np.diff(self.t[:self.n]))) if self.t is not None and self.n > 1 else FRAME_DT
        # ⊗⊗ ЗДЕСЬ ЗАПИСЬ ОБЪЯВЛЯЛА СВОЮ ШИРИНУ СТАРОМУ БАНКУ (`set_retina`), чтобы его пиксельные
        # константы пересчитались с опорной сетчатки 256 на настоящую. Банк снесён 08-28, и вместе с
        # ним исчез сам вопрос: у глаза сетка размечена В УГЛАХ, и ширина источника ему не нужна —
        # он спрашивает у кадра только, в какой ПИКСЕЛЬ попадает направление клетки.

    @property
    def has_depth(self) -> bool:
        return self._depths is not None

    # ── ВТОРОЙ ГЛАЗ ─────────────────────────────────────────────────────────────────────────────
    # ⊗⊗⊗⊗ ДАРОВАЯ ГЛУБИНА ВЫЧИЩАЛАСЬ ДЕСЯТЬ РАЗ И КАЖДЫЙ РАЗ ОТРАСТАЛА, ПОТОМУ ЧТО ЕЁ ЛЕГЧЕ ВЗЯТЬ.
    # `depths.npy` есть у каждой записи, `frames_right.npy` — не у каждой, и «взять то, что лежит»
    # всегда короче, чем «спросить, есть ли пара». Отсюда и рецидив: правило было в голове, а не в
    # коде. ⇒ здесь заводится ОДНО место, где выбор делается ПРАВИЛЬНО САМ, и одно, где неверный
    # выбор ОБЪЯВЛЯЕТ СЕБЯ вслух (см. `depth`).
    # ⊙ Мерено 08-17, чего стоит подмена: на той же записи даровая даёт уверенность канала 0.983
    # против 0.757 у пары, и «найдено» 51.0% против 21.8% — то есть даровая делает орган ВДВОЕ
    # успешнее, чем он есть. Это не оптимистичная погрешность, это ДРУГОЙ ОРГАН.
    @property
    def has_right(self) -> bool:
        return self._rights is not None

    def right(self, i: int) -> "np.ndarray | None":
        """Кадр ВТОРОГО ГЛАЗА — то, из чего орган ЗАРАБАТЫВАЕТ глубину."""
        if self._rights is None:
            return None
        a = np.asarray(self._rights[i], dtype=float)
        a = self._coarsen(a, int(os.environ.get("RT_COARSE_FRAME", 1)))
        return self._resize(a, int(os.environ.get("RT_RESIZE_W", 0)))

    @property
    def law(self) -> dict:
        """ЗАКОН ИСТОЧНИКА, КОТОРЫМ СНЯТА ЗАПИСЬ — оптика капчура, а не догадка потребителя.

        ⊗⊗⊗⊗ БЕЗ ЗАКОНА ПАРА ГЛАЗ НИЧЕГО НЕ ДАЁТ. `figure` спрашивает ХОД пола, а ожидаемый ход есть
        ГЕОМЕТРИЯ КАМЕРЫ; не зная поля зрения, потребитель подставляет умолчание (60°) на записи,
        снятой в 90°, и профиль пола промахивается ВЕСЬ. Мерено 08-17: с честным шумом и чужим
        законом объектный этаж отдаёт НОЛЬ масок на всех 200 кадрах — прежде это скрывалось тем, что
        шум подставлялся `1e-3`, то есть орган делал вид, что у него нет ошибки измерения.
        ⊙ Величина не выдумывается: вся `media` снята одним капчуром (`carla_host`), и его оптика
        объявлена там же. У кого две декларации, у того две правды."""
        from process.carla_host import CARLA_BASELINE_M, EYE_H_M, v_design_h
        return {"fov_deg": 90.0, "horizon_frac": 0.5, "heading_frac": 0.5,
                "eye_h": float(EYE_H_M), "baseline": float(CARLA_BASELINE_M),
                "v_design": v_design_h(EYE_H_M), "declared": True}

    def seat_pitch(self, i: int) -> "float | None":
        """НАКЛОН ГЛАЗА ВНИЗ ОТ СВОЕЙ ДОРОГИ на кадре `i`, рад — из ТАНГАЖА КУЗОВА, записанного
        захватом. `None` ⇒ запись снята до 08-25 и позы не несёт.

        ⊙ Камера захвата привинчена без своего наклона (`Transform(Location(x=1.4, z=1.5))`,
        поворота нет) ⇒ наклон глаза от дороги есть РОВНО тангаж кузова, как и у живого хоста."""
        if self.poses is None or self.poses.shape[1] <= _POSE_PITCH:
            return None
        return math.radians(-float(self.poses[i, _POSE_PITCH]))

    def command_at(self, i: int) -> "dict | None":
        """КОМАНДА НА КАДРЕ `i` — руль ∈ [−1,1] и педаль ∈ [−1,1] (тормоз отрицателен).

        `None` ⇒ запись снята до 08-27 и команды не несёт. Это НАМЕРЕНИЕ, а не исход: прожитый акт
        живёт в `body_at` и берётся из позы. Их разность и есть невязка акта, ради которой команду
        и понадобилось записывать."""
        if self.poses is None or self.poses.shape[1] <= _POSE_THROTTLE:
            return None
        return {"steer": float(self.poses[i, _POSE_STEER]),
                "throttle": float(self.poses[i, _POSE_THROTTLE])}


    def body_at(self, i: int) -> dict:
        """ФАКТЫ ТЕЛА НА КАДРЕ `i` — посадка, крен и перегрузка, снятые с записанной позы."""
        if self.poses is None or self.poses.shape[1] <= _POSE_ROLL or self.n < 3:
            return {}
        if self.t is not None:
            # ⊙ ЗАПИСЬ ПО ТИКАМ (09-12): отолиты и каналы — показание ДАТЧИКА этого тика, ровно то, что живой хост
            #   отдаёт телу (`carla_host`: g_lat = ay · g_lon = ax · yaw_rate = gz), а не производная позы
            j = min(max(0, int(i)), self.n - 1)
            p = self.poses
            return {"seat_pitch": self.seat_pitch(j) or 0.0,
                    "roll": math.radians(float(p[j, _POSE_ROLL])),
                    "g_lon": float(p[j, _POSE_G_LON]),
                    "g_lat": float(p[j, _POSE_G_LAT]),
                    "yaw_rate": float(p[j, _POSE_YAW_RATE]),
                    "speed": float(p[j, _POSE_SPEED])}
        j = min(max(1, int(i)), self.n - 2)
        p = self.poses
        v0, v1 = float(p[j - 1, _POSE_SPEED]), float(p[j + 1, _POSE_SPEED])
        y0, y1 = math.radians(float(p[j - 1, _POSE_YAW])), math.radians(float(p[j + 1, _POSE_YAW]))
        dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi          # поворот берётся по КРУГУ
        turn = dy / (2.0 * FRAME_DT)
        return {"seat_pitch": self.seat_pitch(j) or 0.0,
                "roll": math.radians(float(p[j, _POSE_ROLL])),
                "g_lon": (v1 - v0) / (2.0 * FRAME_DT),
                "g_lat": float(p[j, _POSE_SPEED]) * turn,
                "yaw_rate": turn,
                "speed": float(p[j, _POSE_SPEED])}                  # спидометр — датчик тела

    def body(self):
        """ТЕЛО НА ЗАПИСИ — своя одометрия с нуля (`process.body.Body`): курс интегрирует каналы, путь —
        свою скорость, прочитанную полем (радиальный ход ⊕ дальность пары, `InnerEye.advance`), масштаб —
        разнос своих глаз из закона источника. ⊗ Здесь стоял `odometry()` — спидометр ⊕ компас позы,
        ДАРЫ СУДЬИ (Игорь 09-09: тело — человек, не машина; человек не считает обороты колёс и не носит
        компаса); сняты 09-10 вместе с детектором рывка курса: потеря есть разрыв мира, курс после неё
        правит узнанное место."""
        from process.body import Body
        b = Body()
        b.baseline = float(self.law["baseline"])
        return b

    def body_of(self, who, i: int):
        """ТЕЛО, КОТОРЫМ `who` (рантайм или заглушка судьи) ЕДЕТ ПО ЭТОЙ ЗАПИСИ, доведённое до кадра `i`:
        у каждого водителя своё тело (этаж места правит его по-своему), каналы кадра положены."""
        import weakref
        if self._bodies is None:
            self._bodies = weakref.WeakKeyDictionary()
        pool = self._bodies
        b = pool.get(who)
        if b is None:
            b = pool[who] = self.body()
        self.drive(b, i)
        return b

    def drive(self, body, i: int) -> None:
        """КАНАЛЫ НА КАДРЕ `i`: рыскание тела за кадр (i−1 → i] — приращение записанного курса — и шаг
        захвата ложатся в интегралы тела (`Body.feel`); шаг мира их прочтёт (`Body.take`). Это ОБЪЯВЛЕННЫЙ заместитель
        гироскопа, которого захват не нёс (как `yaw_rate` у `body_at`): у человека каналы есть, у записи
        — нет. Телепорт круга проходит здесь скачком курса — и тем же кадром рвёт мир (неожиданность ≥ 1):
        тело честно теряется, а не едет вкось (⊗ центральная разность размазывала скачок на два кадра)."""
        if self.poses is None or self.poses.shape[1] <= _POSE_YAW:
            return
        if self.t is not None:
            # ⊙ ЗАПИСЬ ПО ТИКАМ (09-12): каналы — гироскоп этого тика на шаг записи, тангаж — смена посадки; ровно
            #   арифметика живого тела (`Stream._intake`), приращение помечено временем мира своего кадра
            j = min(max(0, int(i)), self.n - 1)
            b = self.body_at(j)
            dp = -(float(b["seat_pitch"]) - float(self.seat_pitch(j - 1) or 0.0)) if j > 0 else 0.0
            body.feel(yaw=float(b["yaw_rate"]) * self.dt, pitch=dp, dt=self.dt, at=float(self.t[j]))
            return
        j = int(i)
        dyaw = 0.0
        if 0 < j < self.n:
            y0, y1 = math.radians(float(self.poses[j - 1, _POSE_YAW])), math.radians(float(self.poses[j, _POSE_YAW]))
            dyaw = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        body.feel(yaw=dyaw, dt=FRAME_DT)


    def law_at(self, i: int) -> dict:
        """ЗАКОН ИСТОЧНИКА НА КАДРЕ `i` — тот же контракт, но с ЖИВЫМ горизонтом, если запись его несёт.

        ⊗⊗⊗⊗ ГОРИЗОНТ БЫЛ ЗАМОРОЖЕН НА 0.5 У ВСЕЙ `media`, И ЭТО НЕ УМОЛЧАНИЕ, А ПОЛОВИНА
        ХОЗЯЙСТВА БЕЗ ПРАВКИ 08-24. У MetaDrive посадка ДЫШИТ (`seat_pitch` читает `getHpr()[1]`
        живьём: мерено 08-25 — тангаж идёт 0.0007° → −0.6451° → −0.3009° за 12 тиков, то есть
        **±11.3 мрад**, ровно того порядка, ради которого сносился детектор). У записей же
        горизонт стои́т числом, потому что захват брал из `t.rotation` ОДИН `yaw`.
        ⚠ Смещение горизонта едет ПРЯМО В ДАЛЬНОСТЬ: он задаёт нуль углов сетчатки, на нём строится
        приор пола (`_z_floor = 1/tan θ`), а фаза меряет ОСТАТОК ОТ ПРИОРА. Мерено 08-24 на
        MetaDrive: **9.2 пункта из 25** завышения дальности принадлежали этому смещению.

        ⊙⊙ И ЗАПИСЬ БЕЗ ПОЗЫ ОБЪЯВЛЯЕТ ЭТО ВСЛУХ (`horizon_live: False`) — тем же приёмом, что
        `gift_depth: False`: пусть проба печатает своё свидетельство, а не молчит о нём. Прежние
        записи от этого не меняются НИ НА БИТ (пять столбцов ⇒ `seat_pitch` вернёт `None`,
        горизонт останется 0.5), и это проверяется тождеством."""
        lw = dict(self.law)
        # ⊙ ВЫСОТА ГЛАЗА — МЕРЕНАЯ ЗАХВАТОМ, если запись её несёт. Иначе остаётся объявленная
        # константа, и это говорится вслух (`eye_h_live`), как и про горизонт.
        lw["eye_h_live"] = False
        if (self.poses is not None and self.poses.shape[1] > _POSE_EYE_H
                and not os.environ.get("RT_EYE_H_DECLARED")):
            # ⊙ ВТОРОЙ ЗАЖИМ РАЗВОДИТ ДВА РАЗНЫХ ПРИТЯЗАНИЯ: «число было неверным» и «число обязано
            # ДЫШАТЬ». Без него выигрыш мереной высоты нечем приписать — уровню или ходу.
            _eh = (float(np.median(self.poses[:self.n, _POSE_EYE_H]))
                   if os.environ.get("RT_EYE_H_MEDIAN")
                   else float(self.poses[i, _POSE_EYE_H]))
            if _eh > 0.1:
                lw["eye_h"] = _eh
                lw["eye_h_live"] = True
        # ⊙ ЗАЖИМ ЗАМЕРА, а не выключатель органа: отнять ЖИВОЕ временно, чтобы паре прогонов было
        # что сравнивать НА ТЕХ ЖЕ КАДРАХ. Иначе «что купила поза» пришлось бы спрашивать двумя
        # захватами, а два прогона живого мира суть две РАЗНЫЕ СЦЕНЫ, и разность там не читается.
        # ⊙⊙ ТЕЛО ЗАПИСИ — ИЗ ТОЙ ЖЕ ПОЗЫ, а не из рук зовущего. Захват писал только позу, но
        # перегрузка есть её ПРОИЗВОДНАЯ, и восстанавливается она без единого допущения: продольная
        # = dv/dt, боковая = v·dψ/dt — ровно то, что чувствует отолит в повороте. Шаг захвата
        # объявлен здесь же (`FRAME_DT`), как и оптика: вся media снята одним капчуром.
        lw.update(self.body_at(i))
        sp = None if os.environ.get("RT_HORIZON_FROZEN") else self.seat_pitch(i)
        if sp is None:
            lw["horizon_live"] = False
            return lw
        from process.carla_host import horizon_frac
        lw["horizon_frac"] = horizon_frac(sp, lw["fov_deg"],
                                          int(self.frames.shape[2]), int(self.frames.shape[1]))
        lw["horizon_live"] = True
        return lw

    @property
    def has_wide(self) -> bool:
        return self._wides is not None and self._wide is not None

    def wide(self, i: int) -> "np.ndarray | None":
        """КАДР ПЕРИФЕРИИ — свой размер, и загрублению `RT_RESIZE_W` он НЕ подлежит: та ручка
        спрашивает «что купило разрешение ОСТРОГО глаза», и потащив за собой второй источник, она
        мерила бы уже двоих сразу."""
        return None if self._wides is None else np.asarray(self._wides[int(i)])

    def wide_law_at(self, i: int) -> "dict | None":
        """ЗАКОН ПЕРИФЕРИИ НА КАДРЕ `i`. Глаз ТОТ ЖЕ, что у острой (камера привинчена туда же),
        поэтому высота и курс общие; свои у неё только УГОЛ, размер и — через них — горизонт:
        `horizon_frac` зависит от фокуса, а фокус от поля зрения."""
        if not self.has_wide:
            return None
        fov, ww, wh = float(self._wide[0]), int(self._wide[1]), int(self._wide[2])
        lw = dict(self.law_at(i))
        lw["fov_deg"] = fov
        if lw.get("horizon_live"):
            from process.carla_host import horizon_frac
            lw["horizon_frac"] = horizon_frac(self.seat_pitch(i), fov, ww, wh)
        return lw

    def feed_kwargs(self, i: int) -> dict:
        """ЧЕМ КОРМИТЬ СУБСТРАТ НА КАДРЕ `i` — выбор делается ЗДЕСЬ, а не у каждого вызывающего.

        ⊗⊗ ДАРОВОЙ ВЕТВИ БОЛЬШЕ НЕТ (08-18): у входа тракта параметра `depth` не существует, и
        подать карту мира органу нечем. Есть пара глаз ⇒ `frame_right`, пусть зарабатывает; пары
        нет ⇒ дальности у этой записи НЕТ ВОВСЕ, и `gift_depth: False` говорит это вслух, чтобы
        проба печатала своё свидетельство, а не молчала о нём."""
        kw = {"law": self.law_at(i), "gift_depth": False}
        if self._rights is not None:
            kw["frame_right"] = self.right(i)
        if self.has_wide:                    # ⊙ периферия идёт СО СВОИМ законом, а не под чужим
            kw["frame_wide"], kw["wide_law"] = self.wide(i), self.wide_law_at(i)
        return kw

    # ⊙⊙⊙ ЗАГРУБЛЕНИЕ — производная по разрешению, которую можно снять БЕЗ нового захвата.
    # Поднять разрешение нельзя (запись 256×144 и живой мир не запущен), а опустить — можно, и это
    # настоящая потеря отсчётов, а не выдуманная. Из наклона следует направление вверх.
    # ⊙⊙ И два фактора РАЗДЕЛЕНЫ САМОЙ КОНСТРУКЦИЕЙ, поэтому ручки две: `see_place(image)` глубины не
    # касается вовсе, `_depth_segments(depth)` не касается кадра ⇒ разрешение ГЛУБИНЫ правит только
    # границами предметов, разрешение КАДРА — только местом и узнаванием. Их можно крутить порознь.
    # ⚠ Усреднение по площади, как `carla_host._to_retina` («оптика камеры»), а не выброс пикселей.
    # ⚠ Кадр возвращается ПРЕЖНЕГО размера (загрубление, потом обратно): иначе поехал бы Gabor-банк,
    # чьи ядра заданы В ПИКСЕЛЯХ (21 px, sigma 3) — сжатие кадра молча подкрутило бы сетчатке зум, и
    # «место просело от разрешения» читалось бы там, где просел масштаб фильтров.
    @staticmethod
    def _coarsen(a: np.ndarray, k: int) -> np.ndarray:
        """Усреднить по площади ×k и вернуть ПЛАВНО обратно к исходной форме.
        ⚠⚠ Обратная развёртка обязана быть ГЛАДКОЙ. Первая версия делала `np.repeat` — блочный
        повтор, — и это давало ступеньку на каждой границе блока 2×2. Сегментатор режет ровно по
        разрывам глубины, поэтому «масок стало больше при худшем разрешении» (3 против 2) было
        МОИМ АРТЕФАКТОМ, а не свойством разрешения: настоящая грубая оптика даёт гладкое поле,
        а не решётку из ступенек. Форма сохраняется, потому что фасеты берут цвет и фактуру по
        маске с КАДРА — разные формы двух массивов уронили бы орган по другой причине."""
        if k <= 1:
            return a
        from scipy.ndimage import zoom
        h, w = a.shape[0] // k * k, a.shape[1] // k * k
        b = a[:h, :w]
        sh = (h // k, k, w // k, k) + a.shape[2:]
        small = b.reshape(sh).mean(axis=(1, 3))
        f = [a.shape[0] / small.shape[0], a.shape[1] / small.shape[1]] + [1.0] * (a.ndim - 2)
        return zoom(small, f, order=1)[:a.shape[0], :a.shape[1]]

    # ⊙⊙⊙ РЕСАЙЗ — не то же, что загрубление. Загрубление теряет отсчёты, СОХРАНЯЯ форму массива
    # (изолирует «сколько информации»); ресайз меняет САМ РАЗМЕР СЕТЧАТКИ, а значит и все пиксельные
    # константы фронт-энда, которые из неё выводятся (`phase_visual.RETINA_W`). Ими проверяется
    # УГЛОВАЯ ИНВАРИАНТНОСТЬ: одна сцена, поданная при 256 и при 512 с пересчитанными константами,
    # обязана дать органам одинаковое поведение в градусах — тоньше, но не иначе.
    @staticmethod
    def _resize(a: np.ndarray, w: int) -> np.ndarray:
        if w <= 0 or w == a.shape[1]:
            return a
        from scipy.ndimage import zoom
        f = [w / a.shape[1], w / a.shape[1]] + [1.0] * (a.ndim - 2)
        return zoom(a, f, order=1)

    def frame(self, i: int) -> np.ndarray:
        a = np.asarray(self.frames[i], dtype=float)
        a = self._coarsen(a, int(os.environ.get("RT_COARSE_FRAME", 1)))
        return self._resize(a, int(os.environ.get("RT_RESIZE_W", 0)))

    def depth(self, i: int) -> "np.ndarray | None":
        """Глубина КАК ЕЁ ВИДИТ ОРГАН — близость, а не метры капчура.

        ⚠⚠ ЭТО ДАРОВАЯ ГЛУБИНА, И ЕСЛИ У ЗАПИСИ ЕСТЬ ПАРА ГЛАЗ — ЕЁ БРАТЬ НЕЛЬЗЯ. Молчать об этом
        тоже нельзя: молчание и есть причина, по которой подмена отрастала десять раз. Поэтому здесь
        она ОБЪЯВЛЯЕТ СЕБЯ ОДИН РАЗ на запись, с именем вызывающего."""
        if self._depths is None:
            return None
        if self._rights is not None and not getattr(self, "_gift_said", False):
            self._gift_said = True
            import inspect as _i
            _who = "?"
            for _f in _i.stack()[1:6]:
                if "utils" + os.sep + "recording.py" not in _f.filename:
                    _who = f"{os.path.basename(_f.filename)}:{_f.lineno}"
                    break
            print(f"  ⚠ ДАРОВАЯ ГЛУБИНА У ЗАПИСИ СО ВТОРЫМ ГЛАЗОМ ({self.name}) — просит {_who}. "
                  f"Орган на ней ВДВОЕ успешнее, чем есть (мерено 08-17). Правильно: `feed_kwargs(i)`.")
        from process.carla_host import nearness
        d = nearness(np.asarray(self._depths[i], dtype=float))
        d = self._coarsen(d, int(os.environ.get("RT_COARSE_DEPTH", 1)))
        return self._resize(d, int(os.environ.get("RT_RESIZE_W", 0)))

    def metres(self, i: int) -> "np.ndarray | None":
        """Сырые метры — только для того, кто судит саму ЗАПИСЬ (эталон), не для органа."""
        return None if self._depths is None else np.asarray(self._depths[i], dtype=float)

    @property
    def lap(self) -> "np.ndarray | None":
        """НОМЕР КРУГА. ⚠ `None` и у записи, где столбца просто нет: прежде здесь стояло
        `poses[:, 3]` без вопроса, и на записях «wander» четвёртым столбцом лежит СКОРОСТЬ —
        номер круга читался из метров в секунду. Молча, потому что у номера нет единицы."""
        if self.poses is None or self.poses.shape[1] <= _POSE_LAP:
            return None
        return self.poses[:self.n, _POSE_LAP].astype(int)

    @property
    def xy(self) -> "np.ndarray | None":
        return None if self.poses is None else self.poses[:self.n, list(_POSE_XY)]


def open_set(name: "str | None" = None, n: "int | None" = None) -> "Recording | None":
    """`RT_SET`/`N_FRAMES` как у всех проб. None, если записи нет — печатать [SKIP] и выходить."""
    name = name or os.environ.get("RT_SET", "carla_full")
    if n is None:
        env = os.environ.get("N_FRAMES")
        n = int(env) if env else None
    try:
        return Recording(name, n)
    except FileNotFoundError:
        return None
