"""Запись → ровно то, что видит субстрат: пара кадров, закон источника, тело — с позы и датчиков записи.
Читают пробы и `ReplayRun` через `feed_kwargs`. Метры глубины (`depths.npy`) органу не идут — глубину зарабатывает
пара; судье они истина мира, он грузит их сам.
"""
import math
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Столбцы `poses.npy` — одно объявление на захваты (их `.venv-carla10` без torch) и читателей; единицы и знаки `carla_host`:
#:   судье x · y · yaw (град.) · lap · speed (м/с); телу pitch · roll (град., UE: нос вверх +) · eye_h (м) · steer ·
#:   throttle ∈ [−1, 1] · g_lat = ay · g_lon = ax · yaw_rate = gz. Нет столбца — «нет», не нули.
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
_POSE_NECK = POSE_N                 # необязательный: угол шеи, рад
# Шаг захвата без `times.npy`, с — выведено из записи (|Δпозы| / скорость).
FRAME_DT = 0.2
#: Оптика пары без `optics.npy`: поле 90°, глаза параллельны.
PAIR_0919 = (90.0, 0.0)


class Recording:
    """Кадры пары ⊕ позы (эталон судьи) ⊕ время мира кадров."""

    def __init__(self, name: str, n: "int | None" = None):
        self.dir = os.path.join(_ROOT, "media", name)
        self.name = name
        self.frames = np.load(os.path.join(self.dir, "frames.npy"), mmap_mode="r")
        rp = os.path.join(self.dir, "frames_right.npy")
        self._rights = np.load(rp, mmap_mode="r") if os.path.exists(rp) else None
        # `optics.npy`: поле, град · toe, град · сдвиг чувств, тиков
        op = os.path.join(self.dir, "optics.npy")
        self._optics = tuple(float(v) for v in np.load(op)) if os.path.exists(op) else PAIR_0919
        # `body.npy`: полуширина кузова, м; нет — тело орган берёт своё
        bp = os.path.join(self.dir, "body.npy")
        self._half = float(np.load(bp)[0]) if os.path.exists(bp) else None
        pp = os.path.join(self.dir, "poses.npy")
        self.poses = np.load(pp) if os.path.exists(pp) else None
        # движок рисует прошлый тик: чувства — того тика, что кадр показывает (без третьего числа сдвиг 1)
        lag = int(self._optics[2]) if len(self._optics) > 2 else 1
        if self.poses is not None and lag:
            self.poses = self.poses[np.maximum(np.arange(len(self.poses)) - lag, 0)]
        # `times.npy`: время мира кадров — шаг по нему, каналы и отолиты с датчика; без него `FRAME_DT` и приращение курса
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
        return None if self._rights is None else np.asarray(self._rights[int(i)])

    @property
    def law(self) -> dict:
        """Закон источника: оптика записи ⊕ объявления `carla_host`."""
        from world.carla_host import CARLA_BASELINE_M, EYE_H_M, G_MS2, V_DESIGN_MS
        law = {"fov_deg": self._optics[0], "toe": self._optics[1], "eye_h": float(EYE_H_M),
               "baseline": float(CARLA_BASELINE_M), "v_design": float(V_DESIGN_MS), "gravity": float(G_MS2)}
        if self._half is not None:
            law["half"] = self._half
        return law

    def seat_pitch(self, i: int) -> "float | None":
        """Наклон глаза вниз от дороги, рад = −тангаж кузова; None без тангажа."""
        if self.poses is None or self.poses.shape[1] <= _POSE_PITCH:
            return None
        return math.radians(-float(self.poses[i, _POSE_PITCH]))

    def body_at(self, i: int) -> dict:
        """Тело кадра → перегрузка, рыскание, чем вели (датчик или производные позы); {} без позы."""
        if self.poses is None or self.poses.shape[1] <= _POSE_ROLL or self.n < 3:
            return {}
        if self.t is not None:
            j = min(max(0, int(i)), self.n - 1)
            p = self.poses
            out = {"g_lon": float(p[j, _POSE_G_LON]),
                   "g_lat": float(p[j, _POSE_G_LAT]),
                   "yaw_rate": float(p[j, _POSE_YAW_RATE]),
                   # ведёт запись: петля тела разомкнута, учит только исход
                   "steer": float(p[j, _POSE_STEER]), "throttle": float(p[j, _POSE_THROTTLE]), "foreign": True}
            if p.shape[1] > _POSE_NECK:
                out["neck"] = float(p[j, _POSE_NECK])
            return out
        # без датчика: dv/dt и v·dψ/dt на `FRAME_DT`
        j = min(max(1, int(i)), self.n - 2)
        p = self.poses
        v0, v1 = float(p[j - 1, _POSE_SPEED]), float(p[j + 1, _POSE_SPEED])
        y0, y1 = math.radians(float(p[j - 1, _POSE_YAW])), math.radians(float(p[j + 1, _POSE_YAW]))
        dy = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        turn = dy / (2.0 * FRAME_DT)
        return {"g_lon": (v1 - v0) / (2.0 * FRAME_DT),
                "g_lat": float(p[j, _POSE_SPEED]) * turn,
                "yaw_rate": turn, "foreign": True}

    def drive(self, body, i: int) -> None:
        """Каналы и отолиты кадра → `Body.feel` (толчок — в высотах глаза кадра); без гироскопа — разность курса назад, не
        центральная (телепорт круга рвёт мир тем же кадром)."""
        if self.poses is None or self.poses.shape[1] <= _POSE_YAW:
            return
        if self.t is not None:
            j = min(max(0, int(i)), self.n - 1)
            b = self.body_at(j)
            # тангаж — смена позы (гироскопа тангажа запись не несёт)
            dp = -(float(self.seat_pitch(j) or 0.0) - float(self.seat_pitch(j - 1) or 0.0)) if j > 0 else 0.0
            lw = self.law_at(j)
            if body.feel(yaw=float(b["yaw_rate"]) * self.dt, pitch=dp, dt=self.dt, at=float(self.t[j]),
                         push=float(b["g_lon"]) / float(lw["eye_h"]), gravity=float(lw["gravity"]) / float(lw["eye_h"])):
                # запись на ходу: тело просыпается с ходом и наклоном первого мига (начальное условие прибора)
                body.wake(float(self.poses[j, _POSE_SPEED]) / float(lw["eye_h"]), -float(self.seat_pitch(j) or 0.0))
            return
        j = int(i)
        dyaw = 0.0
        if 0 < j < self.n:
            y0, y1 = math.radians(float(self.poses[j - 1, _POSE_YAW])), math.radians(float(self.poses[j, _POSE_YAW]))
            dyaw = (y1 - y0 + math.pi) % (2 * math.pi) - math.pi
        b = self.body_at(j)
        # производная позы — тяжести нет
        body.feel(yaw=dyaw, dt=FRAME_DT,
                  push=float(b["g_lon"]) / float(self.law_at(min(j, self.n - 1))["eye_h"]) if "g_lon" in b else 0.0,
                  gravity=0.0)

    def law_at(self, i: int) -> dict:
        """Закон кадра: оптика ⊕ высота глаза захвата ⊕ тело кадра ⊕ время мира `t`."""
        lw = dict(self.law)
        if (self.poses is not None and self.poses.shape[1] > _POSE_EYE_H
                and float(self.poses[i, _POSE_EYE_H]) > 0.1):
            lw["eye_h"] = float(self.poses[i, _POSE_EYE_H])
        lw.update(self.body_at(i))
        if self.t is not None:
            lw["t"] = float(self.t[i])
        return lw

    def feed_kwargs(self, i: int) -> dict:
        return {"law": self.law_at(i), "frame_right": self.right(i)}

    def frame(self, i: int) -> np.ndarray:
        """Левый кадр как снят: uint8, без копии."""
        return np.asarray(self.frames[int(i)])


def open_set(name: "str | None" = None, n: "int | None" = None) -> "Recording | None":
    """`RT_SET`/`N_FRAMES`; None, если записи нет."""
    name = name or os.environ.get("RT_SET", "carla_full")
    if n is None:
        env = os.environ.get("N_FRAMES")
        n = int(env) if env else None
    try:
        return Recording(name, n)
    except FileNotFoundError:
        return None
