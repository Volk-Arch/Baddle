"""Запись → ровно то, что видит СУБСТРАТ: пара кадров как снята, закон источника кадра, тело — с позы и датчиков
записи. Одна функция, которую зовут пробы-гейты и прогон «по записи» (`drive_runner.ReplayRun`): `feed_kwargs`.

⊗ Даровая глубина записи (`depths.npy` → близость, `depth()`) снята 09-13: читателя у неё не осталось — глубину
зарабатывает пара. Мерено 08-17, чего она стоила: на той же записи даровая давала уверенность канала 0.983 против
0.757 у пары и «найдено» 51.0% против 21.8%, то есть ДРУГОЙ ОРГАН; а метры, поданные каналу без перевода, делали небо
ближайшей к бамперу поверхностью (91% крупнейшей маски — небо, 400 кадров `carla_full`). Судья, которому нужны метры
записи как истина мира, грузит `depths.npy` сам (`record_continuity_probe`) — на вход органа они не идут.
"""
import math
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: ⊙ СТОЛБЦЫ `poses.npy` — ОДНО ОБЪЯВЛЕНИЕ НА ВСЕ ЗАХВАТЫ И ЧИТАТЕЛЕЙ. Захваты живут на ДРУГОМ интерпретаторе
#:   (`.venv-carla10`, без torch) — этот модуль там импортируется, поэтому раскладка им ПРОВОД, а не комментарий.
#:   Истина мира — судье: x · y · yaw (град.) · lap · speed (м/с). Телу: тангаж и крен кузова (град.; в UE тангаж
#:   положителен носом вверх), высота глаза, МЕРЕНАЯ у мира на кадре (дышит с подвеской), команда захвата (руль ·
#:   педаль ∈ [−1, 1]) и вестибуляр С ДАТЧИКА — единица и знак те же, что у живого хоста (`carla_host`: g_lat = ay ·
#:   g_lon = ax · yaw_rate = gz; оси кузова x вперёд · y вправо). Записи короче читаются как «нет», не нулями.
#: ⊗ До 08-25 одно имя файла несло четыре раскладки (номер круга читался из скорости), `EYE_H_M = 1.5` врал про
#:   высоту глаза на +15.2% (корень кузова ниже дороги; мерено `carla_body_sense_probe` ③), а акт, восстановленный из
#:   позы, не нёс о следующем виде ничего (−0.002, `drive_born_probe`).
POSE_COLS = ("x", "y", "yaw", "lap", "speed", "pitch", "roll", "eye_h", "steer", "throttle",
             "g_lat", "g_lon", "yaw_rate")
POSE_N = len(POSE_COLS)
_POSE_PITCH = POSE_COLS.index("pitch")
_POSE_ROLL = POSE_COLS.index("roll")
_POSE_EYE_H = POSE_COLS.index("eye_h")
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
    """Кадры (пара ⊕ периферия) ⊕ позы (эталон, судит ЗАПИСЬ, не узнавание) ⊕ время мира кадров."""

    def __init__(self, name: str, n: "int | None" = None):
        self._bodies = None                              # тело на водителя — рождается первым звонком
        self.dir = os.path.join(_ROOT, "media", name)
        self.name = name
        self.frames = np.load(os.path.join(self.dir, "frames.npy"), mmap_mode="r")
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
        if self.poses is not None:
            lim.append(len(self.poses))
        if self.t is not None:
            lim.append(len(self.t))
        if n:
            lim.append(int(n))
        self.n = min(lim)
        self.dt = float(np.median(np.diff(self.t[:self.n]))) if self.t is not None and self.n > 1 else FRAME_DT

    # ── ВТОРОЙ ГЛАЗ ─────────────────────────────────────────────────────────────────────────────
    # ⊗⊗⊗⊗ ДАРОВАЯ ГЛУБИНА ВЫЧИЩАЛАСЬ ДЕСЯТЬ РАЗ И КАЖДЫЙ РАЗ ОТРАСТАЛА, ПОТОМУ ЧТО ЕЁ ЛЕГЧЕ ВЗЯТЬ.
    # `depths.npy` есть у каждой записи, `frames_right.npy` — не у каждой, и «взять то, что лежит»
    # всегда короче, чем «спросить, есть ли пара». Отсюда и рецидив: правило было в голове, а не в
    # коде. ⇒ выбор делается ПРАВИЛЬНО САМ в одном месте (`feed_kwargs`), а даровой ветви больше нет.
    @property
    def has_right(self) -> bool:
        return self._rights is not None

    def right(self, i: int) -> "np.ndarray | None":
        """Кадр ВТОРОГО ГЛАЗА — то, из чего орган ЗАРАБАТЫВАЕТ глубину; None у записи без пары."""
        return None if self._rights is None else np.asarray(self._rights[int(i)])

    @property
    def law(self) -> dict:
        """ЗАКОН ИСТОЧНИКА, КОТОРЫМ СНЯТА ЗАПИСЬ — оптика захвата, а не догадка потребителя.

        ⊗⊗⊗⊗ БЕЗ ЗАКОНА ПАРА ГЛАЗ НИЧЕГО НЕ ДАЁТ. `figure` спрашивает ХОД пола, а ожидаемый ход есть
        ГЕОМЕТРИЯ КАМЕРЫ; не зная поля зрения, потребитель подставляет умолчание (60°) на записи,
        снятой в 90°, и профиль пола промахивается ВЕСЬ. Мерено 08-17: с честным шумом и чужим
        законом объектный этаж отдаёт НОЛЬ масок на всех 200 кадрах — прежде это скрывалось тем, что
        шум подставлялся `1e-3`, то есть орган делал вид, что у него нет ошибки измерения.
        ⊙ Величина не выдумывается: вся `media` снята одним капчуром (`carla_host`), и его оптика
        объявлена там же — угол камеры, высота глаза, разнос глаз, проектный темп В МЕТРАХ В СЕКУНДУ (тело
        живёт в метрах). У кого две декларации, у того две правды."""
        from process.carla_host import CARLA_BASELINE_M, CARLA_FOV_DEG, EYE_H_M, V_DESIGN_MS
        return {"fov_deg": float(CARLA_FOV_DEG), "eye_h": float(EYE_H_M), "baseline": float(CARLA_BASELINE_M),
                "v_design": float(V_DESIGN_MS)}

    def seat_pitch(self, i: int) -> "float | None":
        """НАКЛОН ГЛАЗА ВНИЗ ОТ СВОЕЙ ДОРОГИ на кадре `i`, рад — из ТАНГАЖА КУЗОВА, записанного
        захватом. `None` ⇒ запись снята до 08-25 и позы не несёт.

        ⊙ Камера захвата привинчена без своего наклона (`Transform(Location(x=1.4, z=1.5))`,
        поворота нет) ⇒ наклон глаза от дороги есть РОВНО тангаж кузова, как и у живого хоста."""
        if self.poses is None or self.poses.shape[1] <= _POSE_PITCH:
            return None
        return math.radians(-float(self.poses[i, _POSE_PITCH]))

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
                    "yaw_rate": float(p[j, _POSE_YAW_RATE])}
        # ⊙ ЗАПИСЬ БЕЗ ДАТЧИКА: перегрузка есть ПРОИЗВОДНАЯ позы, и восстанавливается без единого допущения —
        #   продольная = dv/dt, боковая = v·dψ/dt, ровно то, что чувствует отолит в повороте; шаг захвата — `FRAME_DT`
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
                "yaw_rate": turn}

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
        """ЗАКОН ИСТОЧНИКА НА КАДРЕ `i` — оптика ⊕ то, что запись несёт покадрово: высота глаза, МЕРЕНАЯ захватом
        (дышит с подвеской и уклоном: СКО 63.6 мм при размахе 308, мерено 08-25 — у записи без неё остаётся
        объявленная), тело кадра (`body_at`) и ВРЕМЯ МИРА кадра, если запись его несёт — живой закон несёт `t`,
        и по нему тело и глаз живут одними часами (`Body.take(at)`).
        ⊗ Горизонт кадра из посадки (`horizon_frac`) снят 09-13: читателя в рантайме нет, посадка едет своим числом."""
        lw = dict(self.law)
        if (self.poses is not None and self.poses.shape[1] > _POSE_EYE_H
                and float(self.poses[i, _POSE_EYE_H]) > 0.1):
            lw["eye_h"] = float(self.poses[i, _POSE_EYE_H])
        lw.update(self.body_at(i))
        if self.t is not None:
            lw["t"] = float(self.t[i])
        return lw

    @property
    def has_wide(self) -> bool:
        return self._wides is not None and self._wide is not None

    def wide(self, i: int) -> "np.ndarray | None":
        """КАДР ПЕРИФЕРИИ — свой размер, как снят; None у записи без широкой камеры."""
        return None if self._wides is None else np.asarray(self._wides[int(i)])

    @property
    def wide_fov(self) -> "float | None":
        """УГОЛ ПЕРИФЕРИИ, град. — закон широкой камеры лежит рядом с её кадрами (`wide.npy`: угол · ширина · высота);
        глаз у неё ТОТ ЖЕ, что у острой (камера привинчена туда же), свои только угол и размер."""
        return None if self._wide is None else float(self._wide[0])

    def feed_kwargs(self, i: int) -> dict:
        """ЧЕМ КОРМИТЬ СУБСТРАТ НА КАДРЕ `i` — выбор делается ЗДЕСЬ, а не у каждого вызывающего: закон кадра, второй
        глаз (пусть зарабатывает дальность; у записи без пары её НЕТ ВОВСЕ — `None`, а не подмена) и периферия
        своим кадром. ⊗ Даровой ветви нет (08-18): у входа тракта параметра `depth` не существует."""
        return {"law": self.law_at(i), "frame_right": self.right(i), "frame_wide": self.wide(i)}

    def frame(self, i: int) -> np.ndarray:
        """КАДР ОСТРОГО ГЛАЗА — как снят (uint8, вид на память записи без копии; в вещественные его переводит глаз,
        по разу). ⊗ Загрубление и передискретизация (`RT_COARSE_FRAME`/`RT_RESIZE_W`) сняты 09-13: ручки никто не
        ставил, а их путь копировал каждый кадр во float64."""
        return np.asarray(self.frames[int(i)])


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
