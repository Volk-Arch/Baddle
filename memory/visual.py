"""Память вещей зрения: объектные файлы в системе головы (`ObjectFiles`: едут с миром и живут его объяснённостью) ⊕
знакомость вида по словам (`Familiar`: узнаёт, а вспомнить не может) — без альбома (09-20). Поле мест — у органа места
(`memory.places.PlaceField`). Отвергнутые формы (альбом видов вещи, мягкое чтение, след файла с памятью …) —
`planning/rejected.md`.
"""
from __future__ import annotations


import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR
from house.laws import BODY_WINDOW_S, OUT_OF_ORDINARY, Lived
from house.laws import HALF_SATURATED

#: сколько узнаваний нужно прожить, прежде чем обычное знакомости своё
_STEP_MIN = 30


class ObjectFiles:
    """Объектные файлы вещей (Kahneman & Treisman): направление в системе головы `where` (m × 2, рад), жизнь `trace`,
    протяжённость `extent`, прожитое `lived` (сколько на вещь смотрели) и место, где файл открыт. Видов файл НЕ хранит:
    «та же вещь» — непрерывность файла или слово учителя, узнавание — знакомость (`Familiar`). Индекс файла устойчив;
    ключ вещи в общем ядре — `t{индекс}`."""

    __slots__ = ("band", "where", "trace", "lived", "extent")

    def __init__(self, band: float):
        self.band = float(band)                                   # фовея глаза, рад
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)

    @property
    def n_wells(self) -> int:
        return int((self.lived > 0.0).sum())

    def alive(self) -> np.ndarray:
        return np.flatnonzero(self.lived > 0.0)

    def open(self, at=None, extent: float = 0.0) -> int:
        """Новый файл под взглядом этого мига → его индекс."""
        w = int(self.where.shape[0])
        self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
        self.trace = np.append(self.trace, 0.0)
        self.lived = np.append(self.lived, 0.0)
        self.extent = np.append(self.extent, 0.0)
        self.attend(w, at, extent)
        return w

    def attend(self, w: int, at=None, extent: float = 0.0) -> None:
        """Файл `w` под взглядом этого мига: направление, полный след, протяжённость, прожитое."""
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[w] = (float(at[0]), float(at[1]))
            self.trace[w] = 1.0
            self.extent[w] = max(float(self.extent[w]), float(extent or 0.0))
        self.lived[w] += 1.0

    def step(self, shift_of, mu_of, attended: "int | None" = None) -> None:
        """Файлы едут с миром и живут его объяснённостью. `shift_of(dirs)` — ход мира за кадр, тот же, что у стоячего
        поля; `mu_of(dirs)` — доля необъяснённого мира. `attended` — файл, который весь шаг держал взгляд: внимание
        держит его живым, что бы поле ни объяснило вокруг. """
        if self.where.shape[0] == 0:
            return
        fin = np.isfinite(self.where).all(axis=1) & (self.trace > 0.0)
        if fin.any():
            self.where[fin] += np.asarray(shift_of(self.where[fin]), dtype=float).reshape(-1, 2)
        live = self.trace > 0.0
        if live.any():
            mu = np.clip(np.asarray(mu_of(self.where[live]), dtype=float), 0.0, 1.0)
            self.trace[live] = 1.0 - mu                          # жив, насколько мир здесь объяснён сейчас, без памяти
        if attended is not None and 0 <= int(attended) < self.trace.size and self.trace[int(attended)] > 0.0:
            self.trace[int(attended)] = 1.0

    def at_well(self, at) -> "int | None":
        """Самый живой файл, накрывающий направление `at` в своей протяжённости (не у́же фовеи) и ещё живой
        (мир объяснил больше половины); иначе `None`."""
        if self.where.shape[0] == 0 or at is None:
            return None
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED) & (self.lived > 0.0)
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Прожитое ослабевает одним законом ночи; файл ниже пола уходит. Наружу — ушедшие."""
        if self.lived.size == 0:
            return []
        from house.laws import downscaled
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in np.flatnonzero((self.lived > 0.0) & (self.lived < float(floor)))]
        self.lived[gone] = 0.0
        self.trace[gone] = 0.0
        return gone

    def mass(self) -> float:
        return float(self.lived.sum()) if self.lived.size else 0.0

    def to_dict(self) -> dict:
        """Список файлов — без направлений и следов: направление файла — в системе головы позы, которой после сна нет
        (рабочая память, Kahneman, Treisman & Gibbs 1992); индекс держит ключ вещи в ядре и её слово."""
        return {"band": self.band, "lived": self.lived.tolist(), "extent": self.extent.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectFiles":
        t = cls(float(d["band"]))
        t.lived = np.asarray(d["lived"], dtype=float)
        t.extent = np.asarray(d["extent"], dtype=float)
        t.where = np.full((t.lived.size, 2), np.nan)
        t.trace = np.zeros(t.lived.size)
        return t


#: анатомия зернистого слоя (периринальная кора, грибовидное тело: редкое случайное расширение входа): сколько зернистых
#: клеток, со скольких входов вида собирает каждая, сколько из них активны разом (k победителей)
_GRANULE, _FAN, _ACTIVE = 20000, 6, 400    # активны ~2% — как у клеток Кеньона; мерено на карточках 09-20: 50 → 64%, 400 → 70%, 2000 → 62%


def _device_unit(view):
    """Вид единичным вектором float64 там, где его читают (на устройстве, `house.device.torch_device`): тензор взгляда — как есть,
    массив хоста — одной передачей; нулевой остаётся нулевым."""
    from house.device import torch_device
    torch, dev = torch_device()
    v = (torch.as_tensor(np.asarray(view, dtype=np.float64), device=dev) if isinstance(view, np.ndarray) or not hasattr(view, "numel")
         else view).reshape(-1).double()
    n = torch.linalg.vector_norm(v)
    return torch.where(n > 1e-9, v / torch.clamp(n, min=1e-12), v)


class Familiar:
    """УЗНАВАНИЕ — ЗНАКОМОСТЬ, НЕ АЛЬБОМ (Игорь 09-19: «узнаём точно, а вспомнить не можем — хранится не картинка»). Вид
    проходит редкое случайное расширение (зернистый слой, активны сильнейшие), и у слова ослабляются веса клеток, которые
    сработали на его видах: память слова — `_GRANULE` бит, видов она не хранит и с числом взглядов не растёт (Bogacz &
    Brown 2003: ёмкость «видел / не видел» на порядки выше ёмкости воспроизведения). Вид кодируется тем, чем он отличается
    от среднего всего виденного (разделение образов: виды разных вещей делят общую форму спектра) — среднее одно, размера
    вида. Чтение: слово, чьей памяти вид знакомее всех, — если эта знакомость ИЗ РЯДА ВОН против ОБЫЧНОГО (`_ordinary`:
    знакомости, с которыми орган узнавал виды, — медиана ⊕ 2·1.4826·MAD за минуты тела): зазор узнавания растёт из
    собственного распределения органа, а не спускается числом (`docs/the-gap.ru.md`); иначе честное НИКТО. Мерено 09-28 на сырье `carla_live2048` (своё / чужое на взглядах в названное, ложное на неназванном): норма
    обычного за ≥ 480 взглядов — 52…58% / 4…6% / 0…2% (за 120 — 11% / 7% / 6%: короткая норма садится на соседство).
    Живёт там же, где вид (на устройстве: вид мелких клеток — 108 тыс. чисел): зернистый слой, средний вид и биты слов — там, на
    хост едут только знакомости слов."""

    __slots__ = ("_gran", "_mean", "_n", "words", "_ordinary")

    def __init__(self) -> None:
        self._gran = None                          # зернистый слой: из каких входов вида собирает каждая зернистая клетка
        self._mean = None                          # средний вид всего виденного (единичные виды) — против него кодируется вид
        self._n = 0
        self.words: dict = {}                      # слово → биты: вес зернистой клетки ещё цел (True) или ослаблен его видами
        self._ordinary = Lived(BODY_WINDOW_S, _STEP_MIN, OUT_OF_ORDINARY, robust=True)   # знакомость узнаваемого — своему лучшему слову

    def _active(self, view, learn: bool):
        """Зернистые клетки, сработавшие на вид (номера на устройстве): вид против среднего виденного, k сильнейших."""
        import torch
        v = _device_unit(view)
        if self._mean is None or self._mean.shape[0] != v.shape[0]:
            self._mean, self._n, self._gran = torch.zeros_like(v), 0, None
        x = v - self._mean
        if learn:
            self._n += 1
            self._mean += (v - self._mean) / self._n
        code = torch.cat([torch.clamp(x, min=0.0), torch.clamp(-x, min=0.0)])
        if self._gran is None:
            self._gran = torch.as_tensor(np.random.default_rng(0).integers(0, code.shape[0], size=(_GRANULE, _FAN)),
                                         device=v.device)
        g = code[self._gran]
        s = g[:, 0]
        for k in range(1, _FAN):                     # сумма входов клетки подряд — как её складывает хост
            s = s + g[:, k]
        return torch.topk(s, _ACTIVE, sorted=False).indices

    def live(self, word: str, view) -> None:
        """Вид прожит под словом `word` (слово учителя или непрерывность названного файла): веса его клеток у слова
        ослабляются."""
        import torch
        a = self._active(view, learn=True)
        bits = self.words.get(word)
        if bits is None:
            bits = self.words[word] = torch.ones(_GRANULE, dtype=torch.bool, device=a.device)
        bits[a] = False

    def known(self, view) -> dict:
        """Знакомость вида каждому слову ∈ [0, 1] — доля сработавших клеток, чьи веса у слова ослаблены, СВЕРХ СЛУЧАЙНОЙ ДОЛИ
        САМОГО СЛОВА (доли всех его клеток, что он ослабил): слово, прожившее много видов, знакомо всякому виду «случайно» и
        становилось хабом, знакомым всему (мерено 10-03, `carla_live2048`: «сад» с 95 видами забирал все 602 взгляда на «лес» с
        3, своё имя — на 5…11% взглядов); одна передача на хост."""
        if not self.words:
            return {}
        import torch
        a = self._active(view, learn=False)
        names = list(self.words)
        bits = torch.stack([self.words[w] for w in names])
        f = (1.0 - bits[:, a].double().mean(dim=1)).cpu().numpy()
        p = (1.0 - bits.double().mean(dim=1)).cpu().numpy()                # случайная доля слова
        ex = np.clip((f - p) / np.maximum(1.0 - p, 1e-12), 0.0, 1.0)
        return {w: float(x) for w, x in zip(names, ex)}

    def read(self, view, at: "float | None" = None) -> "tuple[str | None, float]":
        """(слово или None, знакомость вида этому слову ∈ [0, 1]): слово — если знакомость из ряда вон против обычного (пока
        обычное не прожито — никто). `at` — момент мира, когда чтение есть акт узнавания органа (осмотр, `ThingFloor._read_dug`):
        тогда знакомость проживается в обычное — после суда, не до; без `at` — чтение, ничего не пишущее (рот)."""
        fam = self.known(view)
        if not fam:
            return None, 0.0
        best = max(fam, key=fam.get)
        f = fam[best]
        out = f > self._ordinary.width()
        if at is not None:
            self._ordinary.add(f, float(at))
        return (best if out else None), f

    def to_dict(self) -> dict:
        return {"mean": None if self._mean is None else [float(a) for a in self._mean.cpu().numpy()], "n": int(self._n),
                "words": {w: np.packbits(b.cpu().numpy()).tobytes().hex() for w, b in self.words.items()},
                "ordinary": self._ordinary.to_list()}

    @classmethod
    def from_dict(cls, d: dict) -> "Familiar":
        from house.device import torch_device
        torch, dev = torch_device()
        f = cls()
        f._mean = None if d["mean"] is None else torch.as_tensor(np.asarray(d["mean"], dtype=np.float64), device=dev)
        f._n = int(d["n"])
        f.words = {w: torch.as_tensor(np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:_GRANULE].astype(bool),
                                      device=dev)
                   for w, h in d["words"].items()}
        f._ordinary.restore(d["ordinary"])
        return f
