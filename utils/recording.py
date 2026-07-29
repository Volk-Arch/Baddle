"""Запись → ровно то, что видит СУБСТРАТ. Одна функция, которую зовут пробы-гейты.

Капчур сохраняет глубину в МЕТРАХ (небо = 1000), а канал субстрата — это БЛИЗОСТЬ: живой мир
пропускает камеру через `carla_host.nearness` (`clip(1 − d/VIEW_M)·16`) ДО того, как глубина дойдёт
до органа, и сам `carla_host` предупреждает: «anything replaying them must pass through here».

⚠⚠ Предупреждение не сработало ДВАЖДЫ, и это молчаливый стык, а не небрежность: каждая проба грузила
`depths.npy` сама, поэтому ошибка была невидима — код не падает, числа выглядят правдоподобно.
07-26 так были испорчены шесть проб; 07-29 набор проб карты повторил то же самое с нуля. Мерено на
400 кадрах `carla_drive_route`, ОДИН И ТОТ ЖЕ сегментатор:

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
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Recording:
    """Кадры ⊕ глубина В КАНАЛЕ СУБСТРАТА ⊕ позы (эталон, судит ЗАПИСЬ, не узнавание)."""

    def __init__(self, name: str, n: "int | None" = None):
        self.dir = os.path.join(_ROOT, "media", name)
        self.name = name
        self.frames = np.load(os.path.join(self.dir, "frames.npy"), mmap_mode="r")
        dp = os.path.join(self.dir, "depths.npy")
        self._depths = np.load(dp, mmap_mode="r") if os.path.exists(dp) else None
        pp = os.path.join(self.dir, "poses.npy")
        self.poses = np.load(pp) if os.path.exists(pp) else None
        lim = [len(self.frames)]
        if self._depths is not None:
            lim.append(len(self._depths))
        if self.poses is not None:
            lim.append(len(self.poses))
        if n:
            lim.append(int(n))
        self.n = min(lim)

    @property
    def has_depth(self) -> bool:
        return self._depths is not None

    def frame(self, i: int) -> np.ndarray:
        return np.asarray(self.frames[i], dtype=float)

    def depth(self, i: int) -> "np.ndarray | None":
        """Глубина КАК ЕЁ ВИДИТ ОРГАН — близость, а не метры капчура."""
        if self._depths is None:
            return None
        from process.carla_host import nearness
        return nearness(np.asarray(self._depths[i], dtype=float))

    def metres(self, i: int) -> "np.ndarray | None":
        """Сырые метры — только для того, кто судит саму ЗАПИСЬ (эталон), не для органа."""
        return None if self._depths is None else np.asarray(self._depths[i], dtype=float)

    @property
    def lap(self) -> "np.ndarray | None":
        return None if self.poses is None else self.poses[:self.n, 3].astype(int)

    @property
    def xy(self) -> "np.ndarray | None":
        return None if self.poses is None else self.poses[:self.n, :2]


def open_set(name: "str | None" = None, n: "int | None" = None) -> "Recording | None":
    """`RT_SET`/`N_FRAMES` как у всех проб. None, если записи нет — печатать [SKIP] и выходить."""
    name = name or os.environ.get("RT_SET", "carla_drive_route")
    if n is None:
        env = os.environ.get("N_FRAMES")
        n = int(env) if env else None
    try:
        return Recording(name, n)
    except FileNotFoundError:
        return None
