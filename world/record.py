"""Запись → ровно то, что видит субстрат: пара кадров ⊕ закон источника (тело — датчиками записи), кадр за кадром на
времени мира записи. Тело входит только законом (`feed_kwargs`/`law_at`) — через дверь дома, как живьём
(`world.sources.replay`); поза записи — судье. Метры глубины (`depths.npy`) органу не идут — глубину зарабатывает пара; судье
они истина мира, он грузит их сам.
"""
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Столбцы `poses.npy` — одно объявление на захваты (их `.venv-carla10` без torch) и читателей; единицы и знаки `carla_host`:
#:   судье x · y · yaw (град.) · lap · speed (м/с) · pitch · roll (град., UE: нос вверх +) · steer · throttle ∈ [−1, 1];
#:   телу eye_h (м; медиана — анатомия) · g_lat = ay · g_lon = ax · yaw_rate = gz ⊕ необязательный угол шеи. Нет столбца —
#:   «нет», не нули; новые столбцы — не в конец (за ним шея).
POSE_COLS = ("x", "y", "yaw", "lap", "speed", "pitch", "roll", "eye_h", "steer", "throttle",
             "g_lat", "g_lon", "yaw_rate")
POSE_N = len(POSE_COLS)
_POSE_EYE_H = POSE_COLS.index("eye_h")
_POSE_G_LAT = POSE_COLS.index("g_lat")
_POSE_G_LON = POSE_COLS.index("g_lon")
_POSE_YAW_RATE = POSE_COLS.index("yaw_rate")
_POSE_NECK = POSE_N                 # необязательный: угол шеи, рад
#: Оптика пары без `optics.npy`: поле 90°, глаза параллельны.
PAIR_0919 = (90.0, 0.0)


class _Frames:
    """Кадры одного глаза записи — ЧТЕНИЕМ файла по кадру, не отображением: отображённые страницы 51 ГБ записи копились бы в
    рабочем наборе читающего процесса (две ноги судьи загнали 34 ГБ машины в подкачку), прочитанное ложится в кэш системы,
    который вытесняется, как всякий кэш. → `[i]` — кадр uint8, `len`."""

    __slots__ = ("path", "shape", "dtype", "_at", "_n")

    def __init__(self, path: str):
        m = np.load(path, mmap_mode="r")
        self.path, self.shape, self.dtype, self._at = path, m.shape, m.dtype, int(m.offset)
        self._n = int(np.prod(m.shape[1:]))
        del m

    def __len__(self) -> int:
        return int(self.shape[0])

    def __getitem__(self, i: int) -> np.ndarray:
        with open(self.path, "rb") as f:
            return np.fromfile(f, dtype=self.dtype, count=self._n,
                               offset=self._at + int(i) * self._n * self.dtype.itemsize).reshape(self.shape[1:])


class Recording:
    """Кадры пары ⊕ позы (эталон судьи) ⊕ время мира кадров."""

    def __init__(self, name: str, n: "int | None" = None):
        self.dir = os.path.join(_ROOT, "media", name)
        self.name = name
        self.frames = _Frames(os.path.join(self.dir, "frames.npy"))
        rp = os.path.join(self.dir, "frames_right.npy")
        self._rights = _Frames(rp) if os.path.exists(rp) else None
        # `optics.npy`: поле, град · toe, град · сдвиг чувств, тиков
        op = os.path.join(self.dir, "optics.npy")
        self._optics = tuple(float(v) for v in np.load(op)) if os.path.exists(op) else PAIR_0919
        # `body.npy`: полуширина кузова, м; нет — тело орган берёт своё
        bp = os.path.join(self.dir, "body.npy")
        self._half = float(np.load(bp)[0]) if os.path.exists(bp) else None
        # запись — пара ⊕ позы судьи ⊕ время мира кадров; без них записи нет (`open_set` → None)
        self.poses = np.load(os.path.join(self.dir, "poses.npy"))
        # движок рисует прошлый тик: чувства — того тика, что кадр показывает (без третьего числа сдвиг 1)
        lag = int(self._optics[2]) if len(self._optics) > 2 else 1
        if lag:
            self.poses = self.poses[np.maximum(np.arange(len(self.poses)) - lag, 0)]
        # высота глаза — анатомия: медиана своего столбца, раз (покадровая — уклон и подвеска, их несут гироскоп и вертикаль)
        eh = self.poses[:, _POSE_EYE_H]
        eh = eh[eh > 0.1]
        self._eye_h = float(np.median(eh)) if eh.size else None
        self.t = np.load(os.path.join(self.dir, "times.npy"))
        self.n = min([len(self.frames), len(self.poses), len(self.t)] + ([int(n)] if n else []))

    # ── второй глаз ─────────────────────────────────────────────────────────────────────────────
    @property
    def has_right(self) -> bool:
        return self._rights is not None

    def right(self, i: int) -> "np.ndarray | None":
        return None if self._rights is None else np.asarray(self._rights[int(i)])

    @property
    def law(self) -> dict:
        """Закон источника: оптика записи ⊕ высота глаза записи (без столбца — объявление `carla_host`) ⊕ его объявления."""
        from world.carla_host import CARLA_BASELINE_M, CARLA_OTOLITH_M, CARLA_PIVOT_M, EYE_H_M, G_MS2
        law = {"fov_deg": self._optics[0], "toe": self._optics[1],
               "eye_h": float(EYE_H_M) if self._eye_h is None else self._eye_h,
               "baseline": float(CARLA_BASELINE_M), "gravity": float(G_MS2), "pivot": float(CARLA_PIVOT_M),
               "otolith": float(CARLA_OTOLITH_M)}
        if self._half is not None:
            law["half"] = self._half
        return law

    def step(self, i: int) -> float:
        """Шаг времени мира к кадру `i`, с: 0 у первого кадра и у повтора записи (живьём так же — первый тик без шага)."""
        return float(self.t[i] - self.t[i - 1]) if i else 0.0

    def law_at(self, i: int) -> dict:
        """Закон кадра: оптика ⊕ тело кадра (датчики записи: отолиты, рыскание, шея, передача мира записи — `gear_of` хоста)
        ⊕ время мира `t`. Руки тела на органах управления записи не лежали — чем вели, знает судья."""
        from world.carla_host import gear_of
        p = self.poses[int(i)]
        lw = dict(self.law)
        lw.update({"g_lon": float(p[_POSE_G_LON]), "g_lat": float(p[_POSE_G_LAT]), "yaw_rate": float(p[_POSE_YAW_RATE])})
        if p.shape[0] > _POSE_NECK:
            lw["neck"] = float(p[_POSE_NECK])
            lw["gear"] = gear_of(lw["neck"])
        lw["t"] = float(self.t[i])
        return lw

    def feed_kwargs(self, i: int) -> dict:
        return {"law": self.law_at(i), "frame_right": self.right(i)}

    def frame(self, i: int) -> np.ndarray:
        """Левый кадр как снят: uint8, прочитан с диска."""
        return np.asarray(self.frames[int(i)])


def open_set(name: str, n: "int | None" = None) -> "Recording | None":
    """Запись `name` (первые `n` кадров; None — вся); None, если записи нет. Ручки окружения читают приборы сами."""
    try:
        return Recording(name, n)
    except FileNotFoundError:
        return None
