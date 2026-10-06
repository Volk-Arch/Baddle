"""Память вещей зрения: объектные файлы в системе головы (едут с миром, живут его объяснённостью) ⊕ периринальная
кора (тождества кладёт ночь из индекса; узнаёт, но не вспоминает); альбома видов нет. Отвергнутые формы —
`planning/rejected.md`.
"""
from __future__ import annotations


import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR
from house.laws import HALF_SATURATED


class ObjectFiles:
    """Объектные файлы (Kahneman & Treisman): `where` (m × 2, рад, система головы), `trace`, `extent`, `lived`.
    Видов не хранят: «та же вещь» — непрерывность файла, узнавание — `Familiar`; индекс устойчив, ключ ядра —
    `t{индекс}`."""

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
        """Новый файл под взглядом → индекс."""
        w = int(self.where.shape[0])
        self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
        self.trace = np.append(self.trace, 0.0)
        self.lived = np.append(self.lived, 0.0)
        self.extent = np.append(self.extent, 0.0)
        self.attend(w, at, extent)
        return w

    def attend(self, w: int, at=None, extent: float = 0.0) -> None:
        """Файл `w` под взглядом: направление, полный след, протяжённость, прожитое."""
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[w] = (float(at[0]), float(at[1]))
            self.trace[w] = 1.0
            self.extent[w] = max(float(self.extent[w]), float(extent or 0.0))
        self.lived[w] += 1.0

    def step(self, shift_of, mu_of, attended: "int | None" = None) -> None:
        """Файлы едут с миром (`shift_of` — ход мира за кадр, как у стоячего поля) и живы объяснённостью (1 − `mu_of`);
        `attended` держит живым внимание."""
        if self.where.shape[0] == 0:
            return
        fin = np.isfinite(self.where).all(axis=1) & (self.trace > 0.0)
        if fin.any():
            self.where[fin] += np.asarray(shift_of(self.where[fin]), dtype=float).reshape(-1, 2)
        live = self.trace > 0.0
        if live.any():
            mu = np.clip(np.asarray(mu_of(self.where[live]), dtype=float), 0.0, 1.0)
            self.trace[live] = 1.0 - mu                          # без памяти
        if attended is not None and 0 <= int(attended) < self.trace.size and self.trace[int(attended)] > 0.0:
            self.trace[int(attended)] = 1.0

    def at_well(self, at) -> "int | None":
        """Самый живой файл над `at` в своей протяжённости (≥ фовеи), след > ½; иначе None."""
        if self.where.shape[0] == 0 or at is None:
            return None
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED) & (self.lived > 0.0)
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Прожитое ослабевает (`downscaled`); файл ниже пола уходит. → ушедшие."""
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
        """Без направлений и следов: направление — в системе головы позы, которой после сна нет (рабочая память, Kahneman,
        Treisman & Gibbs 1992)."""
        return {"band": self.band, "lived": self.lived.tolist(), "extent": self.extent.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectFiles":
        t = cls(float(d["band"]))
        t.lived = np.asarray(d["lived"], dtype=float)
        t.extent = np.asarray(d["extent"], dtype=float)
        t.where = np.full((t.lived.size, 2), np.nan)
        t.trace = np.zeros(t.lived.size)
        return t


#: зернистый слой (периринальная кора, грибовидное тело): клеток, входов на клетку, активных
_GRANULE, _FAN, _ACTIVE = 20000, 6, 400    # активны ~2% — как у клеток Кеньона


def _device_unit(view):
    """Единичный float64 на устройстве; нуль остаётся нулём."""
    from house.device import torch_device
    torch, dev = torch_device()
    v = (torch.as_tensor(np.asarray(view, dtype=np.float64), device=dev) if isinstance(view, np.ndarray) or not hasattr(view, "numel")
         else view).reshape(-1).double()
    n = torch.linalg.vector_norm(v)
    return torch.where(n > 1e-9, v / torch.clamp(n, min=1e-12), v)


class Familiar:
    """ПЕРИРИНАЛЬНАЯ КОРА — код вещи и её тождество (ключ — вещь, не слово). Код — редкое случайное расширение вида
    против среднего видов, прожитых под словом мира (разделение образов). Тождество — клетки вещи во всех встречах;
    кладёт его ночь из индекса повтором (McClelland и др. 1995): ТОТ ЖЕ НАБОР — общих клеток > ½ объединения (закон
    тождества чанка).
    Знакомость — сверх случайной доли тождества: вобравшее многое не хаб (Bogacz & Brown 2003). Связь «тождество → имя»
    учится словом мира ошибкой; имя одного тождества на похожее не переносится, имя многих — ВИД, переносится."""

    __slots__ = ("_gran", "_mean", "_n", "_units", "lived", "names")

    def __init__(self) -> None:
        self._gran = None                          # входы вида каждой зернистой клетки
        self._mean = None                          # средний вид — против него код
        self._n = 0
        self._units = None                         # тождества × клетки (устройство)
        self.lived = np.zeros(0)                   # встреч в тождестве
        self.names: list = []                      # тождество → {имя: ожидание ∈ [0, 1]}

    @property
    def n_units(self) -> int:
        return int(self.lived.size)

    def _active(self, view, learn: bool):
        """Клетки на вид: вид минус среднее, k сильнейших."""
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
        for k in range(1, _FAN):                     # как складывает хост
            s = s + g[:, k]
        return torch.topk(s, _ACTIVE, sorted=False).indices

    def cells(self, view, learn: bool = False):
        """Код вещи взгляда (номера на устройстве); `learn` — вид под словом мира входит в среднее, чтение не пишет."""
        return self._active(view, learn)

    @staticmethod
    def _over(rows, cells) -> np.ndarray:
        """Доля `cells`, зажжённых строкой, сверх случайной ∈ [0, 1]."""
        f = rows[:, cells].double().mean(dim=1)
        p = rows.double().mean(dim=1)
        return ((f - p) / (1.0 - p).clamp_min(1e-12)).clamp(0.0, 1.0).cpu().numpy()

    def _name_of(self, u: int) -> "str | None":
        """Имя, ждущееся > ½; иначе None."""
        nm = self.names[u]
        best = max(nm, key=nm.get) if nm else None
        return best if best is not None and nm[best] > HALF_SATURATED else None

    def recognise(self, cells, depth: float) -> "tuple[str | None, float, int | None]":
        """Тождество из ряда вон знакомее прочих (глубина покоя `depth`, разбросы) → его имя или «знаю, но слова нет»;
        иначе ВИД — имя многих тождеств, знакомое их сумме. → (имя, знакомость, тождество)."""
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
        """Ночной эпизод (`code` — клетки встречи) — в тождество, с которым он ТОТ ЖЕ НАБОР (общих > ½ объединения) и не
        назван миром иначе; иначе новое. `heard` — сколько раз мир сказал имя: каждое учит связь. → тождество."""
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
            # Рескорла — Вагнер (Oppenheim, Dell & Schwartz 2010): услышанное к 1, прочие к 0, полпути за каждое
            #   услышанное (одно — ровно ½, «не знаю»; имя звучит, когда ждётся сильнее, чем нет)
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
