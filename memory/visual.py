"""Память вещей зрения: объектные файлы в системе головы (`ObjectFiles`: едут с миром и живут его объяснённостью) ⊕
периринальная кора (`Familiar`: код вида и тождества вещей, которые кладёт ночь из индекса гиппокампа; узнаёт, а
вспомнить не может) — без альбома (09-20). Поле мест — у органа места
(`memory.places.PlaceField`). Отвергнутые формы (альбом видов вещи, мягкое чтение, след файла с памятью …) —
`planning/rejected.md`.
"""
from __future__ import annotations


import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR
from house.laws import HALF_SATURATED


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
    """ПЕРИРИНАЛЬНАЯ КОРА — код вещи и её ТОЖДЕСТВО (10-05; ключ — вещь, не слово). Вид — тем, чем он отличается от среднего
    видов, прожитых под словом мира (разделение образов: виды разных вещей делят общую форму спектра; среднее одно, размера
    вида; ⊗ среднее всех осмотров 10-05 — код дрейфовал за весь первый круг, ложных имён втрое больше), — проходит
    редкое случайное расширение (зернистый слой, активны сильнейшие): сработавшие клетки (`cells`) — код вещи этого взгляда.
    ТОЖДЕСТВО — какие клетки вещь зажигала во всех своих встречах (`_units`): его кладёт НОЧЬ из индекса гиппокампа (`consolidate`
    — кора учится медленно, повтором эпизодов: McClelland и др. 1995), не один показ днём; эпизод ложится в тождество, похожее на
    него как ТОТ ЖЕ НАБОР (доля общих клеток больше половины объединения — закон тождества чанка; ⊗ «знакомо из ряда вон» 10-05:
    выросшее тождество знакомо всякому эпизоду, и 382 эпизода слились в 11) и не названное миром иначе, — иначе новое.
    Знакомость вида тождеству — доля его клеток сверх случайной доли самого тождества: вобравшее многое не становится хабом
    (Bogacz & Brown 2003: читатели знакомости независимы). «Знаю, что это» — тождество из ряда вон знакомее прочих на глубине
    покоя, которую держит модулятор (`recognise(depth)`; ⊗ своё обычное у каждого тождества — 10-05, `planning/rejected.md`);
    «знаю, но слова нет» — тождество без имени. Связь «тождество → имя»
    учится словом мира ОШИБКОЙ (Рескорла — Вагнер; Oppenheim, Dell & Schwartz 2010): услышанное крепнет, соперники слабеют.
    ВИД ≠ ЕДИНИЧНАЯ ВЕЩЬ: имя одного тождества на похожее не переносится; имя, которым мир звал многие тождества, — вид, и оно
    переносится на новый пример, знакомый их сумме. Живёт там же, где вид (на устройстве: вид мелких клеток — 108 тыс. чисел)."""

    __slots__ = ("_gran", "_mean", "_n", "_units", "lived", "names")

    def __init__(self) -> None:
        self._gran = None                          # зернистый слой: из каких входов вида собирает каждая зернистая клетка
        self._mean = None                          # средний вид всего виденного (единичные виды) — против него кодируется вид
        self._n = 0
        self._units = None                         # тождества × клетки: что вещь зажигала во всех своих встречах (устройство)
        self.lived = np.zeros(0)                   # сколько встреч легло в тождество
        self.names: list = []                      # тождество → {имя: ожидание ∈ [0, 1]} — связь, выученная словом мира

    @property
    def n_units(self) -> int:
        return int(self.lived.size)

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

    def cells(self, view, learn: bool = False):
        """Код вещи этого взгляда — зернистые клетки, сработавшие на вид (номера на устройстве). `learn` — вид прожит под словом
        мира и входит в среднее; чтение (осмотр, слово между взглядами, проба) ничего не пишет."""
        return self._active(view, learn)

    @staticmethod
    def _over(rows, cells) -> np.ndarray:
        """Знакомость клеток `cells` (номера) каждой строке ∈ [0, 1] — доля их, что строка зажигала, сверх её случайной доли."""
        f = rows[:, cells].double().mean(dim=1)
        p = rows.double().mean(dim=1)
        return ((f - p) / (1.0 - p).clamp_min(1e-12)).clamp(0.0, 1.0).cpu().numpy()

    def _name_of(self, u: int) -> "str | None":
        """Имя тождества — то, которого оно ждёт сильнее, чем нет (> ½); иначе слова нет."""
        nm = self.names[u]
        best = max(nm, key=nm.get) if nm else None
        return best if best is not None and nm[best] > HALF_SATURATED else None

    def recognise(self, cells, depth: float) -> "tuple[str | None, float, int | None]":
        """Знаю ли, что это: тождество, которому вид знакомее, — из ряда вон среди всех на глубине покоя `depth` (разбросов;
        держит модулятор); его имя — или слова нет («знаю, но не помню»). Тождества нет — ВИД: имя, которым мир звал многие
        тождества, если сумме их клеток вид знаком из ряда вон на той же глубине. → (имя | None, знакомость, тождество | None)."""
        from house.laws import ADAPTIVE_MIN_SAMPLES, adaptive_resonance_threshold
        n = self.n_units
        if n < ADAPTIVE_MIN_SAMPLES:
            return None, 0.0, None
        m = self._over(self._units[:n], cells)
        bar = adaptive_resonance_threshold(m, sigma_k=depth, robust=True)
        j = int(np.argmax(m))
        if m[j] > bar:
            return self._name_of(j), float(m[j]), j
        kinds: dict = {}
        for u in range(n):
            nm = self._name_of(u)
            if nm is not None:
                kinds.setdefault(nm, []).append(u)
        best = (None, 0.0)
        for nm, us in kinds.items():
            if len(us) > 1:
                k = float(self._over(self._units[us].any(dim=0, keepdim=True), cells)[0])
                if k > bar and k > best[1]:
                    best = (nm, k)
        return best[0], best[1], None

    def consolidate(self, code, name: "str | None", heard: int) -> int:
        """Ночь проигрывает эпизод вещи (`code` — клетки, что она зажигала в этой встрече, строкой на устройстве; `name` — имя,
        которое дал мир, или None; `heard` — сколько раз мир его сказал: каждое услышанное учит связь заново): эпизод ложится в тождество, с которым он ТОТ ЖЕ НАБОР (общих клеток больше половины
        объединения), если мир не звал их по-разному, иначе — новое тождество; имя учит связь ошибкой. → тождество."""
        import torch
        n = self.n_units
        j = None
        if n and bool(code.any()):
            rows = self._units[:n]
            same = ((rows & code).sum(dim=1).double() / (rows | code).sum(dim=1).double().clamp_min(1.0)).cpu().numpy()
            k = int(np.argmax(same))
            if same[k] > HALF_SATURATED and (name is None or self._name_of(k) in (None, name)):
                j = k
        if j is None:
            if self._units is None or n >= self._units.shape[0]:
                grown = torch.zeros((max(16, 2 * n), _GRANULE), dtype=torch.bool, device=code.device)
                if self._units is not None:
                    grown[:n] = self._units[:n]
                self._units = grown
            j = n
            self._units[j] = code
            self.lived = np.append(self.lived, 0.0)
            self.names.append({})
        else:
            self._units[j] |= code
        self.lived[j] += 1.0
        if name is not None:
            # РЕСКОРЛА — ВАГНЕР по именам тождества: услышанное ждётся к 1, прочие — к 0, половиной пути за каждое услышанное
            #   (одно — ровно «не знаю», ½; имя звучит, когда ждётся сильнее, чем нет)
            nm = self.names[j]
            if name not in nm:
                nm[name] = 0.0                         # ещё не ждётся
            for _ in range(max(1, int(heard))):
                for key in nm:
                    nm[key] += HALF_SATURATED * ((1.0 if key == name else 0.0) - nm[key])
        return j

    def to_dict(self) -> dict:
        units = self._units[:self.n_units].cpu().numpy() if self.n_units else np.zeros((0, 0), bool)
        return {"mean": None if self._mean is None else [float(a) for a in self._mean.cpu().numpy()], "n": int(self._n),
                "units": [np.packbits(u).tobytes().hex() for u in units], "lived": self.lived.tolist(),
                "names": [dict(nm) for nm in self.names]}

    @classmethod
    def from_dict(cls, d: dict) -> "Familiar":
        from house.device import torch_device
        torch, dev = torch_device()
        f = cls()
        f._mean = None if d["mean"] is None else torch.as_tensor(np.asarray(d["mean"], dtype=np.float64), device=dev)
        f._n = int(d["n"])
        rows = [np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8))[:_GRANULE].astype(bool) for h in d["units"]]
        f._units = torch.as_tensor(np.stack(rows), device=dev) if rows else None
        f.lived = np.asarray(d["lived"], dtype=float)
        f.names = [{str(k): float(v) for k, v in nm.items()} for nm in d["names"]]
        return f
