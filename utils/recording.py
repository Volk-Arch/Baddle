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
from utils.swallow import swallowed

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
        # ⊙⊙ КАСКАД: запись — тоже ИСТОЧНИК, и она объявляет свою ширину, как это делают
        # `feed_visual_field` / `feed_frame` / `see_place` для живого кадра. Без этого проба, грузящая
        # массивы напрямую, считала бы пиксельные константы для сетчатки 256 при кадре 1024: поиск
        # диспаритета обрезал бы ближний диапазон, окна съёжились бы по углу. Ровно тот молчаливый
        # стык, ради которого масштаб и перестал объявляться руками — и он поймал МЕНЯ на моей же пробе.
        try:
            from adapters.phase_visual import set_retina
            set_retina(int(self.frames.shape[2]))
        except Exception:
            swallowed()

    @property
    def has_depth(self) -> bool:
        return self._depths is not None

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
        """Глубина КАК ЕЁ ВИДИТ ОРГАН — близость, а не метры капчура."""
        if self._depths is None:
            return None
        from process.carla_host import nearness
        d = nearness(np.asarray(self._depths[i], dtype=float))
        d = self._coarsen(d, int(os.environ.get("RT_COARSE_DEPTH", 1)))
        return self._resize(d, int(os.environ.get("RT_RESIZE_W", 0)))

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
