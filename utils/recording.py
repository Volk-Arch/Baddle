"""Запись → ровно то, что видит субстрат: пара кадров как снята, закон источника, тело — с позы и датчиков записи.
Пробы и прогон «по записи» (`drive_runner.ReplayRun`) кормят субстрат через `feed_kwargs`. Метры глубины записи
(`depths.npy`) на вход органа не идут — глубину зарабатывает пара; судье они истина мира, и он грузит их сам.
"""
import math
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Столбцы `poses.npy` — одно объявление на все захваты и читателей (его импортируют и захваты на `.venv-carla10`, где
#:   нет torch). Судье — истина мира: x · y · yaw (град.) · lap · speed (м/с). Телу — тангаж и крен кузова (град.; в UE
#:   тангаж положителен носом вверх), высота глаза, мерённая у мира на кадре, команда захвата (руль · педаль ∈ [−1, 1]) и
#:   вестибуляр с датчика — единицы и знаки те же, что у `carla_host` (g_lat = ay · g_lon = ax · yaw_rate = gz).
#:   Запись с меньшим числом столбцов читается как «нет», не нулями.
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
_POSE_STEER = POSE_COLS.index("steer")
_POSE_THROTTLE = POSE_COLS.index("throttle")
_POSE_NECK = POSE_N                 # необязательный столбец ЗА раскладкой: угол шеи, рад — его пишет только дамп своей ноги судьи
# Шаг захвата записей без `times.npy`, с — по замеру самой записи (|Δпозы| / скорость), а не по декларации захвата;
#   от него все производные тела (перегрузка, рыскание, проезд за кадр).
FRAME_DT = 0.2
#: Оптика пары, которой сняты записи до 10-01: поле 90°, глаза параллельны (`carla_host` того времени).
PAIR_0919 = (90.0, 0.0)


class Recording:
    """Кадры пары ⊕ позы (эталон судьи, не вход узнавания) ⊕ время мира кадров."""

    def __init__(self, name: str, n: "int | None" = None):
        self.dir = os.path.join(_ROOT, "media", name)
        self.name = name
        self.frames = np.load(os.path.join(self.dir, "frames.npy"), mmap_mode="r")
        rp = os.path.join(self.dir, "frames_right.npy")
        self._rights = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
        # оптика пары — закон записи (`optics.npy`: поле, град · разворот глаз наружу, град); запись без файла снята до 10-01
        #   (`PAIR_0919`)
        op = os.path.join(self.dir, "optics.npy")
        self._optics = tuple(float(v) for v in np.load(op)) if os.path.exists(op) else PAIR_0919
        # тело записи — полуширина кузова, м (`body.npy`); записи до 10-03 её не несут — тело записи орган берёт своим
        bp = os.path.join(self.dir, "body.npy")
        self._half = float(np.load(bp)[0]) if os.path.exists(bp) else None
        pp = os.path.join(self.dir, "poses.npy")
        self.poses = np.load(pp) if os.path.exists(pp) else None
        # ЧУВСТВА — ТОГО ТИКА, ЧТО КАДР ПОКАЗЫВАЕТ: движок рисует мир прошлого тика, а записи до 10-02 клали к кадру позу и
        #   датчики своего (мерено 10-02: шея и поза ложатся на картинку тиком позже на всех четырёх записях); сдвиг —
        #   закон записи (третье число `optics.npy`; у записей без него — 1), и поза кадра берётся у показанного тика —
        #   одна для тела и для судей
        lag = int(self._optics[2]) if len(self._optics) > 2 else 1
        if self.poses is not None and lag:
            self.poses = self.poses[np.maximum(np.arange(len(self.poses)) - lag, 0)]
        # запись живого мира по тикам (`scripts/carla_live_capture.py`) несёт время мира каждого кадра: шаг берётся по
        #   нему, каналы и отолиты — с датчика (`body_at`, `drive`); без него шаг — `FRAME_DT`, каналы — приращение курса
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

    # ── второй глаз ─────────────────────────────────────────────────────────────────────────────
    @property
    def has_right(self) -> bool:
        return self._rights is not None

    def right(self, i: int) -> "np.ndarray | None":
        """Кадр второго глаза — из него орган зарабатывает глубину; None у записи без пары."""
        return None if self._rights is None else np.asarray(self._rights[int(i)])

    @property
    def law(self) -> dict:
        """Закон источника, которым снята запись: оптика пары — её собственная (`optics.npy`: поле глаза, разворот глаз
        наружу), высота глаза, разнос глаз, проектный темп в м/с — из объявлений `carla_host`. Ожидаемый ход пола — геометрия
        камеры, и умолчание потребителя промахивается."""
        from process.carla_host import CARLA_BASELINE_M, EYE_H_M, G_MS2, V_DESIGN_MS
        law = {"fov_deg": self._optics[0], "toe": self._optics[1], "eye_h": float(EYE_H_M),
               "baseline": float(CARLA_BASELINE_M), "v_design": float(V_DESIGN_MS), "gravity": float(G_MS2)}
        if self._half is not None:
            law["half"] = self._half                   # полуширина кузова, м; без объявления ключа нет (как у живого хоста)
        return law

    def seat_pitch(self, i: int) -> "float | None":
        """Наклон глаза вниз от своей дороги на кадре `i`, рад — минус тангаж кузова (камера захвата без своего наклона,
        как у живого хоста); None, если запись тангажа не несёт."""
        if self.poses is None or self.poses.shape[1] <= _POSE_PITCH:
            return None
        return math.radians(-float(self.poses[i, _POSE_PITCH]))

    def body_at(self, i: int) -> dict:
        """Тело на кадре `i`: перегрузка и рыскание (и чем тело вели) — с датчика записи или производными позы; {} без позы.
        Позы кузова в законе нет, как и живьём (`carla_host`): её смену тангажом телу даёт `drive` — заместитель канала."""
        if self.poses is None or self.poses.shape[1] <= _POSE_ROLL or self.n < 3:
            return {}
        if self.t is not None:
            # запись по тикам: отолиты и каналы — показание датчика этого тика, как у живого хоста, а не производная позы
            j = min(max(0, int(i)), self.n - 1)
            p = self.poses
            out = {"g_lon": float(p[j, _POSE_G_LON]),
                   "g_lat": float(p[j, _POSE_G_LAT]),
                   "yaw_rate": float(p[j, _POSE_YAW_RATE]),
                   # чем тело вели на этом тике — тем же законом, что живьём (`carla_host`); ведёт ЗАПИСЬ — руль и педаль в
                   #   чужих руках (`foreign`): показ — смыслу прочтённого исход учит, пар своей тяги и порога ног нет —
                   #   петля тела разомкнута (09-24, «учиться только ошибкой»)
                   "steer": float(p[j, _POSE_STEER]), "throttle": float(p[j, _POSE_THROTTLE]), "foreign": True}
            if p.shape[1] > _POSE_NECK:
                out["neck"] = float(p[j, _POSE_NECK])   # запись с головой на шее; у прежних записей шеи нет — ключа нет
            return out
        # запись без датчика: перегрузка — производная позы на шаге `FRAME_DT` (продольная dv/dt, боковая v·dψ/dt)
        j = min(max(1, int(i)), self.n - 2)
        p = self.poses
        v0, v1 = float(p[j - 1, _POSE_SPEED]), float(p[j + 1, _POSE_SPEED])
        y0, y1 = math.radians(float(p[j - 1, _POSE_YAW])), math.radians(float(p[j + 1, _POSE_YAW]))
        dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi          # поворот — по кругу
        turn = dy / (2.0 * FRAME_DT)
        return {"g_lon": (v1 - v0) / (2.0 * FRAME_DT),
                "g_lat": float(p[j, _POSE_SPEED]) * turn,
                "yaw_rate": turn, "foreign": True}

    def drive(self, body, i: int) -> None:
        """Каналы и отолиты на кадре `i` — в тело (`Body.feel`; каналы прочтёт шаг мира, `Body.take`): у записи по тикам —
        гироскоп тика, иначе приращение записанного курса за кадр (i−1 → i] как заместитель гироскопа. Разность назад,
        не центральная: телепорт круга — скачок курса тем же кадром, что рвёт мир, и тело теряется, а не едет вкось.
        Отолиты — продольный толчок кадра (`body_at`) в мере роста тела (высота глаза кадра): они несут ход между
        взглядами, как у живого тонкого тика (`Stream._intake`)."""
        if self.poses is None or self.poses.shape[1] <= _POSE_YAW:
            return
        if self.t is not None:
            # запись по тикам: каналы — гироскоп тика на шаг записи, тангаж — смена записанной позы (заместитель канала:
            #   гироскопа по тангажу запись не несёт; живое тело берёт его с датчика, `carla_host`); приращение помечено
            #   временем мира кадра
            j = min(max(0, int(i)), self.n - 1)
            b = self.body_at(j)
            dp = -(float(self.seat_pitch(j) or 0.0) - float(self.seat_pitch(j - 1) or 0.0)) if j > 0 else 0.0
            lw = self.law_at(j)
            if body.feel(yaw=float(b["yaw_rate"]) * self.dt, pitch=dp, dt=self.dt, at=float(self.t[j]),
                         push=float(b["g_lon"]) / float(lw["eye_h"]), gravity=float(lw["gravity"]) / float(lw["eye_h"])):
                # ЗАПИСЬ ИДЁТ НА ХОДУ: тело просыпается в первом её миге, который почувствовало, — с её ходом и наклоном этого мига
                #   (начальное условие прибора, не чувство органа; живое тело просыпается стоя, и что отолиты чувствуют в первый
                #   миг, есть тяжесть, `Body.feel`)
                body.wake(float(self.poses[j, _POSE_SPEED]) / float(lw["eye_h"]), -float(self.seat_pitch(j) or 0.0))
            return
        j = int(i)
        dyaw = 0.0
        if 0 < j < self.n:
            y0, y1 = math.radians(float(self.poses[j - 1, _POSE_YAW])), math.radians(float(self.poses[j, _POSE_YAW]))
            dyaw = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        b = self.body_at(j)
        # отолиты записи без датчика — производная позы: тяжести в них нет
        body.feel(yaw=dyaw, dt=FRAME_DT,
                  push=float(b["g_lon"]) / float(self.law_at(min(j, self.n - 1))["eye_h"]) if "g_lon" in b else 0.0,
                  gravity=0.0)

    def law_at(self, i: int) -> dict:
        """Закон источника на кадре `i`: оптика ⊕ покадровое — высота глаза, мерённая захватом (без неё — объявленная),
        тело кадра (`body_at`) и время мира `t`, если запись его несёт (по нему тело и глаз живут одними часами)."""
        lw = dict(self.law)
        if (self.poses is not None and self.poses.shape[1] > _POSE_EYE_H
                and float(self.poses[i, _POSE_EYE_H]) > 0.1):
            lw["eye_h"] = float(self.poses[i, _POSE_EYE_H])
        lw.update(self.body_at(i))
        if self.t is not None:
            lw["t"] = float(self.t[i])
        return lw

    def feed_kwargs(self, i: int) -> dict:
        """Чем кормить субстрат на кадре `i` — выбор здесь, а не у вызывающих: закон кадра и второй глаз (None у записи
        без пары, не подмена)."""
        return {"law": self.law_at(i), "frame_right": self.right(i)}

    def frame(self, i: int) -> np.ndarray:
        """Кадр левого глаза как снят: uint8, вид на память записи без копии (в вещественные переводит глаз, по разу)."""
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
