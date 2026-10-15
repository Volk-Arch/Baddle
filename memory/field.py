"""Поле мысли — СРЕДА (Игорь 10-07: «поле — среда, которую волны звука и зрения возмущают, интерферируют; релаксирует оно
потому, что само такое, а не функциями на нём»; «поле было построено на подавлении, а не на активации»). Состояние — волна
поля `H` (n осцилляторов): вход мира держит резонанс волны своего узла полным, пока длится, и течёт — соседнее
захватывается при резонансе; всё релаксирует за τ; синапс «что за чем» `E` несёт отпущенное к приёмникам, и принятое
входит в волну их волнами; член ↔ чанк `C` (номер члена; у имени — вес формы) — разворот, со-удержание `A` — звезда слова. Узел
(слово, имя, вещь, чанк) — сборка с волной `Z`: тождество (`recall`: вход ложится в ту сборку, что выступила из ряда вон по
закону суммы, иначе вербует свободную — `_recruit`) и присутствие — разреженное объяснение волны сборками ПОДАВЛЕНИЕМ (соседи
тормозят друг друга в меру положительного перекрытия волн; что не выступает над шумом суперпозиции — погашено): «кот» читается
обоими своими чанками, кот ⊕ серый разом — одним. СИНАПСЫ РАСТУТ САМИ, в законе зерна: удивительное появление входа мира
связывается с тем, что держалось до него («что за чем») и держится с ним (со-удержание); вызовов «посадить ребро» нет. Мысль —
куда течёт поток; абстракция — один закон на всяком этаже по ключам мира (`wrap`); глубина бассейна, сумма вошедшего `lex`.
Адрес узла — ключ органа; текст — метка рта.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import (ADAPTIVE_MIN_SAMPLES, FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, NIGHT_FACTOR, NIGHT_FLOOR,
                        OUT_OF_ORDINARY, TWO_PI, downscaled, out_of_ordinary)

#: релаксация сборки, с — одна на всю среду: синаптическая фасилитация (Mongillo, Barak & Tsodyks 2008: τ_F = 1.5 с),
#:   названа биологией до замера; чанк держится дольше слова не своей τ, а тем, что его кормит отзвучавшее каждого члена
TAU_S = 1.5
#: зерно среды, с — зерно уха (три кадра улитки по 10 мс: тоньше ухо не различает); на нём и начала входов
GRAIN_S = 0.03
#: восстановление ресурса сборки, с — депрессия синапса (Tsodyks & Markram 1997: 0.45…0.8 с); миг присутствия тратит
#:   долю U = ½ ресурса (среднее U_SE ≈ 0.5) — состояние кончается за 0.3…0.7 с (Mazzucato et al. 2015: 0.3…0.7 с)
TAU_REC_S = 0.8
#: мембрана сборки, с (Dayan & Abbott 2001: 10…20 мс) — успевает осесть за зерно; шаг её Эйлера — четверть мембраны
TAU_M_S = 0.01
_M_STEPS = int(round(GRAIN_S / (0.25 * TAU_M_S)))

# предел вместилища — употребление: узнанный чанк углубляется, ночь (`rem_downscale`) спускает непрожитое
_DURABLE_CHUNK_DEEPEN = 0.5      # узнан снова → глубина += (LTP)
_DURABLE_CHUNK_INIT = 1.0        # глубина свежего чанка
#: проекции входа в фазы среды — матрица на (n, сид, ширина входа), одна на процесс
_R: dict = {}

#: области поля — по префиксу ключа органа; прочее — своя область
_AREAS = ("слово:", "имя:", "вещь:", "chunk:", "тело:")
WORD, NAME, THING, CHUNK, BODY, OTHER = range(6)
#: волна сборки — угол её суммы у того, чья волна и есть сумма вошедшего (имя — его формы); вещь пишет зубчатая, целое —
#:   свои члены при рождении
_SUMMED = (NAME,)


class BeliefCore:
    def __init__(self, n_units: int = 256, seed: int = 42):
        self.n = int(n_units)
        self._seed = int(seed)
        self._row: dict[str, int] = {}                             # адрес → строка
        self._key_at: list = []                                    # строка → адрес (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}
        self._born: dict[str, int] = dict.fromkeys(_AREAS[:4], 0)     # завербовано сборок по области
        self._last: dict[int, str] = {}                            # этаж → последний свёрнутый на нём
        self._k = 0                                                # зёрен прожито: время среды k·GRAIN_S
        self._src: list = []                                       # входы мира: [строка, зерно начала, конца]
        self._aff: list = []                                       # входы тела: [строка, зерно начала, конца, сила]
        self._stale = True                                         # строение сменилось — строение заново
        self._geo = None                                           # строение среды под потоком (`_flow`)
        self._law = None                                           # запись зерна на этом строении (`_grain_law`)
        self.Z = None
        self._alloc_tensors(64)
        torch, dev = torch_device()
        self.H = torch.zeros(self.n, dtype=torch.complex64, device=dev)   # СРЕДА: волна поля — её состояние

    # ── вместилище ──
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = torch_device()
        old = self.Z
        k = 0 if old is None else old.shape[0]
        n = self.n
        new = {"Z": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "lex": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "area": torch.full((cap,), OTHER, dtype=torch.int64, device=dev),
               "live": torch.zeros(cap, dtype=torch.bool, device=dev),
               "x": torch.zeros(cap, dtype=torch.float32, device=dev),
               "u": torch.zeros(cap, dtype=torch.float32, device=dev),
               "f": torch.zeros(cap, dtype=torch.float32, device=dev),
               "depth": torch.zeros(cap, dtype=torch.float32, device=dev),
               "lvl": torch.zeros(cap, dtype=torch.float32, device=dev),
               "dep": torch.zeros(cap, dtype=torch.float32, device=dev),
               "last": torch.zeros(cap, dtype=torch.float32, device=dev)}
        for name in ("E", "A", "C", "P"):
            new[name] = torch.zeros((cap, cap), dtype=torch.float32, device=dev)
        if old is not None:
            for name, t in new.items():
                src = getattr(self, name)
                if t.dim() == 2 and name in ("E", "A", "C", "P"):
                    t[:k, :k] = src
                else:
                    t[:k] = src
        for name, t in new.items():
            setattr(self, name, t)
        self._stale = True

    def _alloc(self, key: str, phases) -> int:
        """Новый узел с волной `phases` на своём этаже (тело — свой этаж −1, слов не гасит; прочее — 0, пока не целое);
        вместилище растёт вдвое."""
        if self._free:
            r = self._free.pop()
        else:
            r = len(self._key_at)
            if r >= self.Z.shape[0]:
                self._alloc_tensors(2 * self.Z.shape[0])
            self._key_at.append(None)
        self._key_at[r] = key
        self._row[key] = r
        i = key.find(":")
        prefix = key[: i + 1] if i >= 0 else ""
        self.area[r] = _AREAS.index(prefix) if prefix in _AREAS else OTHER
        self.lvl[r] = -1.0 if prefix == "тело:" else 0.0
        self.live[r] = True
        self.Z[r] = self._z(phases)
        self._stale = True                                         # новый узел — строение
        return r

    def _floor_over(self, rows) -> int:
        """Этаж целого — на один выше старшей своей части, как лемма над словоформами (Levelt, Roelofs & Meyer 1999);
        пишется, когда целое родится."""
        return 1 + int(max(float(self.lvl[r]) for r in rows))

    def _release(self, rows) -> None:
        """Узлы уходят: строки свободны, метка уходит с волной."""
        rows = [int(r) for r in rows]
        if not rows:
            return
        torch, dev = torch_device()
        ix = torch.as_tensor(rows, device=dev)
        for name in ("Z", "lex", "x", "u", "f", "depth", "lvl", "dep", "last"):
            getattr(self, name)[ix] = 0
        for name in ("E", "A", "C"):
            m = getattr(self, name)
            m[ix] = 0
            m[:, ix] = 0
        self.live[ix] = False
        self.area[ix] = OTHER
        for r in rows:
            key = self._key_at[r]
            self._key_at[r] = None
            self._free.append(r)
            if key is not None:
                self._row.pop(key, None)
                self._labels.pop(key, None)
        self._stale = True

    def _z(self, phases):
        """Фазы → единичные фазоры на устройстве."""
        torch, dev = torch_device()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        return torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def prepare(self, size: int):
        """Проекция входа ширины `size` — матрица по сиду среды (на видеокарте, если есть); строить дорого: вне замка ядра,
        под ним только читается. → матрица."""
        key = (self.n, self._seed, int(size))
        if key not in _R:
            R = np.random.default_rng(self._seed + 1).standard_normal((self.n, int(size))).astype(np.float32)
            torch, dev = torch_device()
            _R[key] = torch.as_tensor(R, device=dev) if dev.type == "cuda" else R
        return _R[key]

    def project(self, e) -> np.ndarray:
        """Вход (массив хоста или тензор устройства) → N фаз ∈ [0, 2π) — вход всякой волны в среду: слово, вид, место.
        Проекция принадлежит принимающей среде, по её сиду (переживает рестарт без сохранения): случайная проекция входа в
        популяцию (Dasgupta, Stevens & Navlakha 2017); единичный вход, `R @ e ~ N(0,1)`, tanh на размах
        (недомасштабированный вход свалил бы фазы в π)."""
        torch, _dev = torch_device()
        if isinstance(e, np.ndarray) or not hasattr(e, "numel"):
            e = np.asarray(e, dtype=np.float32)
            e = e / (np.linalg.norm(e) + 1e-9)
        else:
            e = e.reshape(-1).float()
            e = e / (torch.linalg.vector_norm(e) + 1e-9)
        R = self.prepare(e.shape[0])
        if isinstance(R, np.ndarray):
            y = R @ (e if isinstance(e, np.ndarray) else e.cpu().numpy())
        else:
            y = (R @ torch.as_tensor(e, device=R.device)).cpu().numpy()
        return ((np.tanh(y) + 1.0) * np.pi).astype(float)

    def __contains__(self, key) -> bool:
        return str(key) in self._row

    def phases(self, key) -> "np.ndarray | None":
        """→ фазы узла | None."""
        r = self._row.get(str(key))
        if r is None:
            return None
        return np.angle(self.Z[r].cpu().numpy()).astype(float) % TWO_PI

    def _anchored(self):
        """Стоит сам, не средой: ребро, со-удержание, бассейн, член долговременного разворота или тело."""
        held_by = (self.C * (self.depth > 0)[:, None]).sum(0) > 0
        return (((self.E.sum(0) + self.E.sum(1) + self.A.sum(1)) > 0) | (self.depth > 0) | held_by
                | (self.area == BODY))

    def _recruit(self, kind: str, phases, depth: float = 0.0) -> str:
        """ВЕРБОВКА: вход, которого не узнала ни одна сборка, берёт свободную (новая дорожка — так рождается и слово, и вещь, и
        целое этажом выше); `depth` — бассейн долговременного (имя, вещь, целое; слово стоит синапсами). → ключ."""
        k = f"{kind}#{self._born[kind]}"
        self._born[kind] += 1
        r = self._alloc(k, phases)
        self.depth[r] = float(depth)
        return k

    def _sweep(self) -> None:
        """Отпущенное средой и ничем не стоящее уходит; звучащее и ждущее звука — нет."""
        torch, dev = torch_device()
        busy = torch.zeros_like(self.live)
        if self._src:
            busy[torch.as_tensor([s[0] for s in self._src], device=dev)] = True
        gone = (self.live & (self.x < self.x_min) & ~self._anchored() & ~busy).nonzero().flatten().tolist()
        self._release(gone)

    # ── слово ──
    def _same_wave(self) -> float:
        """Порог той же волны: 1 − разброс cos двух несвязанных узоров на n осцилляторах, 1/√(2n)."""
        return 1.0 - 1.0 / np.sqrt(2.0 * self.n)

    def _overlaps(self, z):
        """Средний cos волны `z` со всеми узлами."""
        return (self.Z.conj() @ z).real / self.n

    def _nearest_row(self, z, mask):
        o = self._overlaps(z)
        o = o.masked_fill(~(mask & self.live), float("-inf"))
        j = int(o.argmax())
        v = float(o[j])
        return (j, v) if np.isfinite(v) else (-1, -1.0)

    def word_at(self, phases) -> "str | None":
        """Слово, с которым волна совпадает до шума (`_same_wave`), без прокладки; иначе None."""
        if not self._row:
            return None
        j, o = self._nearest_row(self._z(phases), self.area == WORD)
        return self._key_at[j] if j >= 0 and o >= self._same_wave() else None

    def hear(self, phases, label: "str | None" = None) -> str:
        """Резонанс — тот же узел; иначе новая дорожка `слово:#k`, в поле сразу (повтор в том же предложении её
        найдёт). → ключ."""
        k = self.word_at(phases)
        if k is None:
            k = self._recruit("слово:", phases)
        if label:
            self._labels[k] = str(label)
        return k

    def label(self, key) -> "str | None":
        """Голос: слово — сказанное о нём, имя — весомейшая форма, прочее (чанк, вещь, место, тело) — None."""
        k = str(key)
        if k.startswith("имя:"):
            r = self._row.get(k)
            if r is None:
                return None
            w = self.C[r]
            return self._labels.get(self._key_at[int(w.argmax())]) if bool((w > 0).any()) else None
        return self._labels.get(k)

    # ── тождество — один закон: сборка есть сумма вошедшего ──
    def _resonance(self, area: int, cue, floor: "int | None" = None) -> tuple:
        """Закон суммы: сборка области `area` (на этаже `floor`) — сумма волн того, что в неё вошло, с модулем (где вошедшее
        согласно — вес, где расходится — ноль); подсказка `cue` (комплексная, n) читается Re(S̄·cue) / Σ|S|; сборок меньше нормы
        выборки — ширины нет. → (строки, отклики | None)."""
        m = self.live & (self.area == area)
        if floor is not None:
            m &= self.lvl == float(floor)
        rows = m.nonzero().flatten()
        if rows.numel() < 1 + ADAPTIVE_MIN_SAMPLES:
            return rows, None
        S = self.lex[rows]
        return rows, ((S.conj() @ cue).real / S.abs().sum(1).clamp_min(1e-12)).cpu().numpy()

    def recall(self, area: int, cue, among=None, floor: "int | None" = None) -> tuple:
        """ТОЖДЕСТВО — один закон для имени, вещи и целого: вход `cue` ложится в сборку, выступившую по закону суммы из всех
        сборок области из ряда вон (`out_of_ordinary`; среди `among` — ключей, которые зовёт контекст, если он дан); иначе
        «никто» — вход вербует свою (`_recruit`): узнавание, которое всегда что-то узнаёт, — не узнавание. → (ключ | None,
        отклик)."""
        rows, sc = self._resonance(area, cue, floor)
        if sc is None:
            return None, 0.0
        ok = np.ones(sc.size, dtype=bool)
        if among is not None:
            want = {self._row[str(k)] for k in among if str(k) in self._row}
            ok = np.isin(rows.cpu().numpy(), list(want))
        if not ok.any():
            return None, 0.0
        j = int(np.flatnonzero(ok)[np.argmax(sc[ok])])
        key = self._key_at[int(rows[j])]
        return (key, float(sc[j])) if sc[j] > out_of_ordinary(np.delete(sc, j)) else (None, float(sc[j]))

    def _lay(self, r: int, cue) -> None:
        """Вход ложится в сумму сборки `r`; у той, чья волна — её сумма (`_SUMMED`), волна — угол суммы."""
        self.lex[r] += cue
        if int(self.area[r]) in _SUMMED:
            self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
            self._stale = True

    # ── имя — лексема: формы, собранные миром ──
    def lexeme_read(self, phases) -> tuple:
        """Имя волны — `recall` среди имён (основа весит, окончание нет); имён меньше нормы выборки — «не знаю».
        → (имя | None, отклик)."""
        return self.recall(NAME, self._z(phases))

    def lexeme_learn(self, lex, member: str, phases, weight: float = 1.0) -> str:
        """Форма в имя: волна (весом удержания вещи) — в сумму, форма — член разворота; волна имени — угол суммы; имя —
        долговременный бассейн тем же законом, что чанк; `lex` None — имя рождается. → ключ имени."""
        r = self._row.get(str(lex)) if lex is not None else None
        if r is None or not str(lex).startswith("имя:"):
            lex = self._recruit("имя:", phases, _DURABLE_CHUNK_INIT - _DURABLE_CHUNK_DEEPEN)
            r = self._row[lex]
        m = self._row.get(str(member))
        if m is None:
            m = self._alloc(str(member), phases)
        self.lvl[r] = max(float(self.lvl[r]), self._floor_over([m]))
        self._lay(r, float(weight) * self._z(phases))
        self.C[r, m] += float(weight)
        self.depth[r] += _DURABLE_CHUNK_DEEPEN
        self._stale = True
        return str(lex)

    # ── вещь — сумма своих видов ──
    def see(self, lay, write, among=None) -> str:
        """Встреча → вещь ВОРОНКОЙ (Игорь 10-08: «узнал — скатилось, нет — лежит на плато или роет новую яму») тем же законом,
        каким имя собирает формы (`recall`): яма вещи — сумма видов её фиксаций против фона (плато — прожитая средняя волна,
        вычтена у органа); где виды согласны — глубина, где расходятся — плоско: яма из несхожего мелеет сама и хабом не
        становится. Тождество — вещь В СЦЕНЕ (объект-в-месте — Gaffan 1994): `among` — вещи, виденные с клеток места, что
        читают нынешний вид (их зовёт контекст органа места); вне своей сцены вещь лишь знакома родом — память разводит
        контексты (Leutgeb et al. 2005), встреча роет. Не скатилась — роет `вещь:#k` волной `write` (зубчатая пишет — Treves &
        Rolls 1992); встреча ложится в сумму ямы. → ключ."""
        torch, dev = torch_device()
        c = torch.as_tensor(np.asarray(lay), dtype=torch.complex64, device=dev)
        key, _sc = self.recall(THING, c, among=among if among is not None else ())
        if key is None:
            key = self._recruit("вещь:", write, _DURABLE_CHUNK_INIT)   # прежде записи: рост вместилища меняет тензоры
        else:
            self.depth[self._row[key]] += _DURABLE_CHUNK_DEEPEN     # узнана снова — глубже (LTP), как имя и чанк
        self._lay(self._row[key], c)
        return key

    def lay_view(self, key: str, view) -> None:
        """Вид (против фона) ложится в сумму вещи `key`: яма копит виды, пока внимание держит её файл."""
        torch, dev = torch_device()
        self.lex[self._row[str(key)]] += torch.as_tensor(np.asarray(view), dtype=torch.complex64, device=dev)

    def lexeme_of(self, key) -> "str | None":
        """Имя, где форма весит больше; иначе None."""
        r = self._row.get(str(key))
        if r is None:
            return None
        w = self.C[:, r] * (self.area == NAME)
        return self._key_at[int(w.argmax())] if bool((w > 0).any()) else None

    # ── посадка ──
    def _ensure(self, key: str, phases) -> int:
        """Узел для связи; волна существующего не переписывается."""
        r = self._row.get(key)
        return r if r is not None else self._alloc(key, phases)

    def lexeme_after(self, key) -> tuple:
        """Имя того, что держалось (`key`), — лексема, чьи формы появлялись, пока оно держалось («что за чем» от него к
        словам, формы одного имени — вместе), и её доля среди всех слов, что появлялись при нём — P(имя | вещь): ни речь, где
        слово звучит, ни вторая вещь того же имени её не делят. → (имя | None, доля)."""
        r = self._row.get(str(key))
        if r is None:
            return None, 0.0
        words = self.area == WORD
        e = self.E[r] * words
        tot = float(e.sum())
        if not tot > 0.0:
            return None, 0.0
        names = (self.live & (self.area == NAME)).nonzero().flatten()
        if names.numel() == 0:
            return None, 0.0
        sc = (self.C[names] > 0).to(e.dtype) @ e
        j = int(sc.argmax())
        return self._key_at[int(names[j])], float(sc[j]) / tot

    def holder_of(self, name, keys) -> tuple:
        """Обратно: кто из `keys` держался, когда появлялись формы имени `name`, — и его доля среди `keys`. → (ключ | None,
        доля)."""
        r = self._row.get(str(name))
        rows = [self._row[str(k)] for k in keys if str(k) in self._row]
        if r is None or not rows:
            return None, 0.0
        torch, dev = torch_device()
        ix = torch.as_tensor(rows, device=dev)
        sc = self.E[ix] @ (self.C[r] > 0).to(self.E.dtype)
        tot = float(sc.sum())
        if not tot > 0.0:
            return None, 0.0
        j = int(sc.argmax())
        return self._key_at[rows[j]], float(sc[j]) / tot

    def clustering(self, key) -> float:
        """Доля связанных пар среди соседей по со-удержанию; 1 при < 2. Хаб (служебное слово) выдаёт себя низкой —
        топологией, без списка стоп-слов."""
        r = self._row.get(str(key))
        if r is None:
            return 1.0
        nb = self.A[r] > 0
        n = int(nb.sum())
        if n < 2:
            return 1.0
        idx = nb.nonzero().flatten()
        sub = (self.A[idx][:, idx] > 0).float()
        linked = int(sub.sum()) // 2
        return linked / (n * (n - 1) // 2)

    def _mask_keys(self, keys):
        torch, dev = torch_device()
        m = torch.zeros(self.Z.shape[0], dtype=torch.bool, device=dev)
        rows = [self._row[str(k)] for k in keys if str(k) in self._row]
        if rows:
            m[torch.as_tensor(rows, device=dev)] = True
        return m

    def _mask(self, kind=None, not_kind=None, keys=None):
        m = self.live.clone()
        if kind is not None:
            m &= self.area == _AREAS.index(kind)
        if not_kind is not None:
            m &= self.area != _AREAS.index(not_kind)
        if keys is not None:
            m &= self._mask_keys(keys)
        return m

    # ── чтение «что за чем» ──
    def _spec(self, r, backward: bool, own: bool):
        """Специфичность: доля входящего веса из `r` (назад — исходящего в `r`); без ребра от `r` — 0: «что за чем» —
        свойство рёбер, не созвучия кодов. `own` — доля веса `r`, P(имя | вещь)."""
        num = self.E[:, r] if backward else self.E[r]
        if own:
            den = num.sum().expand_as(num)
        else:
            den = self.E.sum(1) if backward else self.E.sum(0)
        return (num / den.clamp_min(1e-12)) * (den > 0)

    def step_from(self, start: "str | None", kind: "str | None" = None, not_kind: "str | None" = None, keys=None,
                  backward: bool = False, own: bool = False) -> tuple:
        """Единственное чтение «что за чем» — замер структуры, не ход среды: шаг читает синапс сам — вес ребра от `start`
        (назад — в него) × его доля (`E·spec` — форма специфичности потока `_flow` на синапсе E); волны в шаге не участвуют;
        выбор — в популяции `kind` / `not_kind` / `keys`. → (ключ | None, вес × доля)."""
        r = self._row.get(str(start)) if start is not None else None
        if r is None:
            return None, 0.0
        w = self.E[:, r] if backward else self.E[r]
        o = (w * self._spec(r, backward, own)).masked_fill(~self._mask(kind, not_kind, keys), float("-inf"))
        i = int(o.argmax())
        val = float(o[i])
        return (self._key_at[i], val) if val > 0.0 else (None, 0.0)

    def next_of(self, key, backward: bool = False) -> tuple:
        """Шаг от узла в своей популяции (чанк среди чанков, прочее среди прочих). → (ключ | None, вес × доля)."""
        if str(key).startswith("chunk:"):
            return self.step_from(key, kind="chunk:", backward=backward)
        return self.step_from(key, not_kind="chunk:", backward=backward)

    def superpose(self, keys) -> np.ndarray:
        """Σ e^{iξₖ} → фазы суммы; неизвестные ключи пропускаются."""
        composite = np.zeros(self.n, dtype=complex)
        for r in [self._row[str(k)] for k in keys if str(k) in self._row]:
            composite += self.Z[r].cpu().numpy()
        return np.angle(composite) % TWO_PI

    # ── среда: входы мира и закон ──
    @property
    def x_min(self) -> float:
        """Пол слышимости сборки: флуктуация n осцилляторов в покое, 1/√n."""
        return 1.0 / float(np.sqrt(self.n))

    def sound(self, key: str, phases, t0: float, t1: float) -> None:
        """Вход мира — сила во времени: сборка `key` полна с `t0` до `t1` (с мира, на зерне уха; не раньше прожитого);
        продолжение того же входа длит его, не начинает заново."""
        r = self._row.get(str(key))
        if r is None:
            r = self._alloc(str(key), phases)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        k1 = max(k0 + 1, int(round(float(t1) / GRAIN_S)))
        for s in self._src:
            if s[0] == r and s[1] <= k0 <= s[2]:
                s[2] = max(s[2], k1)
                return
        self._src.append([r, k0, k1])

    def afferent(self, key: str, phases, t0: float, t1: float, a: float) -> None:
        """Вход тела (`body/heart`): сборка `key` тянет подачу с `t0` до `t1` (с мира) афферентной силой в `a` раз громче
        пола среды (J0 — её собственная флуктуация, `_step`), `a` ∈ [0, √n]: на √n — как отпуск полной сборки, весь размах
        среды; в меру неожиданности своей волны; резонанс не держит, как вход мира, — тонет в мысли, что тянет громче, и
        слышна в тишине (Petzschner et al. 2019; Feinstein et al. 2018); синапсов тело не растит — учёбу открывает лишь
        удивительный вход мира."""
        r = self._row.get(str(key))
        if r is None:
            r = self._alloc(str(key), phases)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        a = min(float(np.sqrt(self.n)), max(0.0, float(a)))
        self._aff.append([r, k0, max(k0 + 1, int(round(float(t1) / GRAIN_S))), a])

    def sense(self, items, t0: float, t1: float) -> None:
        """Чувство держит видимое на время кадра: (ключ, фазы | None). Волна узла переписывается, лишь когда вход — другая
        волна по закону тождества среды (`_same_wave`): повторение той же волны строения не трогает (Grill-Spector, Henson &
        Martin 2006); None — узел держится как есть; узла нет, а волны не дали, — исключение."""
        for key, ph in items:
            r = self._row.get(str(key))
            if r is None and ph is None:
                raise KeyError(f"узла {key} нет — держать нечего")
            if r is not None and ph is not None:
                z = self._z(ph)
                if float((self.Z[r].conj() @ z).real) / self.n < self._same_wave():
                    self.Z[r] = z
                    self._stale = True
            self.sound(str(key), ph, t0, t1)

    @property
    def seed(self) -> int:
        """Сид дома: проекция входов и шум зёрен — по нему."""
        return self._seed

    @property
    def lived_to(self) -> float:
        """Докуда среда прожита, с мира (`k·GRAIN_S`)."""
        return self._k * GRAIN_S

    def wake_at(self, t: float) -> None:
        """Среда из связки просыпается в час мира `t` (с): зёрна до него не живутся."""
        self._k = int(np.floor(float(t) / GRAIN_S + 1e-6))
        self.H.zero_()
        self.x.zero_()
        self.u.zero_()
        self.f.zero_()
        self.dep.zero_()
        self.last.zero_()

    def _flow(self) -> None:
        """СТРОЕНИЕ среды (на смене узлов, разворота или волны узла; синапсы «что за чем» и со-удержание растут в зерне и
        строения не меняют): живые, общая ось и перекрытия кодов своего этажа, целые и их части, этажи прожектора, пары,
        чьи синапсы растут (один этаж, не тело: тело — свой этаж, слов не гасит). Этаж узла — его свойство, написанное при
        рождении (`_alloc`, `wrap`, `lexeme_learn`): подавление читает внутри этажа."""
        if not self._stale:
            return
        torch, _dev = torch_device()
        V = (self.C > 0).to(self.E.dtype)
        live = self.live.to(self.x.dtype)
        cnt = live.sum()
        m = (self.Z * live[:, None]).sum(0) / cnt.clamp_min(1.0) * (cnt >= ADAPTIVE_MIN_SAMPLES)
        Zc = self.Z - m[None, :]
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0) * (self.lvl[:, None] == self.lvl[None, :])
        G.fill_diagonal_(0.0)
        whole = V + torch.diag(V.amax(1))                          # целое — и само часть своего целого
        pop = self.area.to(self.lvl.dtype) * 64.0 + self.lvl         # популяция прожектора: область ⊕ этаж
        floors = torch.unique(pop)
        fi = torch.searchsorted(floors, pop)
        grows = self.live & (self.area != BODY)
        same = ((self.lvl[:, None] == self.lvl[None, :]) & grows[:, None] & grows[None, :]).to(self.E.dtype)
        same.fill_diagonal_(0.0)
        geo = dict(live=live, live_n=cnt.clamp_min(1.0), Zc=Zc, G=G, V=V, whole=whole, whole_n=whole.sum(0).clamp_min(1.0),
                   fi=fi, mine=fi[None, :] == torch.arange(floors.numel(), device=fi.device)[:, None], same=same)
        old = self._geo
        if old is None or any(getattr(old, k).shape != v.shape for k, v in geo.items()):
            self._geo, self._law = SimpleNamespace(**geo), None       # новый размер — новая запись зерна
        else:
            for k, v in geo.items():                                   # строение то же по размеру — на месте, запись живёт
                getattr(old, k).copy_(v)
        self._stale = False

    def _presence(self, H):
        """Присутствие — РАЗРЕЖЕННОЕ ОБЪЯСНЕНИЕ волны сборками, подавлением (`docs/fep-subtractive-derivation.ru.md`: паттерн
        — то, что не подавлено; LCA — Rozell, Johnson, Baraniuk & Olshausen 2008): мембрана `u` сборки тянется к её
        резонансу с волной за вычетом торможения выживших соседей СВОЕГО ЭТАЖА в меру ПОЛОЖИТЕЛЬНОГО перекрытия их волн
        (закон Дейла: торможение только тормозит, непохожесть не возбуждает — King, Zylberberg & DeWeese 2013) — слово
        объясняется среди слов, чанк среди чанков; этаж этажа не гасит: чанк лежит в волне со своими словами, а не вместо них
        (чтение в своей популяции — старое ядро; предиктивное кодирование, ART — Rao & Ballard 1999, Grossberg 2013); общая
        ось кодов (средняя волна живых) вне конкуренции; выживает выступившее над шумом суперпозиции 2σ(|H|) и над полом
        слышимости 1/√n и держит свою амплитуду; усталость пройденного `f` — ток адаптации мембраны. Вход мира держит волну,
        не чтение. Мембрана оседает за зерно (`TAU_M_S`). → присутствие ∈ [0, 1]."""
        torch, _dev = torch_device()
        live, G = self._geo.live, self._geo.G
        b = (self._geo.Zc.conj() @ H).real / self.n
        noise = H.abs().pow(2).sum().sqrt() / (self.n * float(np.sqrt(2.0)))
        lam = torch.clamp((OUT_OF_ORDINARY / 1.4826) * noise, min=self.x_min)
        u, a = self.u, self.x
        for _ in range(_M_STEPS):
            u = u + 0.25 * ((b - G @ a - self.f) - u)
            a = torch.where(u > lam, u.clamp(max=1.0), torch.zeros_like(u)) * live
        self.u.copy_(u * live)
        return a

    def _grain_law(self):
        """Закон зерна среды. Состояние — волна поля `H`: отпускает за τ; присутствие — её разреженное объяснение сборками
        (`_presence`) — окно держимого: оно осыпается само, и новая тема его рассыпает. Отпущенное тянет получателей по
        синапсам (`_flow`: вбок, вниз и вверх по этажам, к со-удержанным), тело — своей афферентной силой (`afferent`), в
        меру места (полная сборка не берёт) и РЕСУРСА: быстрого — депрессия, кончающая состояние за доли секунды (`TAU_REC_S`),
        и медленного — усталость пройденного (`FATIGUE_KEEP` за миг: отдых ~20 с), что делит тягу средней усталостью
        популяции: средний тянет вполовину, свежий — полностью, пройденный чаще среднего — меньше, и мысль не идёт назад
        (адаптация уравнивает средние ответы популяции множителем — Benucci, Saleem & Carandini 2013). Мысль, что держит
        себя сама, кончается усталостью ЦЕЛОГО — чанка или имени: его тратит каждая пройденная часть сполна, и уставшее
        целое гасит своих — и отдачу, и приём (общий порог единицы — Russo & Treves 2012; медленный калиевый ток всех клеток
        UP-состояния — Compte et al. 2003; подъём полунасыщения — Sanchez-Vives et al. 2000): петля замкнутого мира слабеет
        как (1 − f)², выгорает и отдаёт накачку флуктуации и телу, а зажигается снова искрой флуктуации, когда целое
        отдохнёт; ход уходит из целого раньше, чем оно устанет. Получатели
        соревнуются за подачу внутри своей популяции — области своего этажа (слово со словом, вещь с вещью), каждый против
        сильнейшего соперника, — ПРОЖЕКТОР внимания (конкуренция за ограниченный ресурс внутри области — Desimone & Duncan
        1995; воспламенение одного содержания — Dehaene et al. 2003); этажи и области не соперничают: предложение живёт петлёй со своими словами, дольше слова (Lerner et al. 2011; Chaudhuri et al. 2015).
        ПОТОК — по трём синапсам на каждом зерне: «что за чем» `E`, разворот `C` в обе стороны (целое → свои члены, член → целые,
        где он есть: вниз и вверх по этажам) и со-удержание `A`; синапс — в квадрате своей специфичности: вход `k` делится на
        всех, кто в него ведёт, — хаб берёт мало; строка — на единицу. ПЛАСТИЧНОСТЬ — свойство среды (Хебб 1949; STDP — Bi & Poo
        1998): СОБЫТИЕ — вход, что мир предъявил с этого зерна, весом своей неожиданности `1 − x` (чего его собственное
        присутствие до прихода не держало: предсказание — предактивация; ацетилхолин открывает запись пришедшему — Hasselmo
        1999; ожиданное не учит — Rescorla & Wagner 1972);
        «что за чем» — от прошлого события своего этажа к нему (цепь событий — Howard & Kahana 2002: держимое памятью, а не
        миром, событием не было — вещь, что лишь медлит в присутствии, чужого слова не берёт; целое, прозвучав, закрывает цепь
        своих частей — предложение не тянет «что за чем» в следующее, цепь идёт этажом выше); со-удержание — с тем, что
        держится С НИМ, единица на событие, деленная в меру присутствия партнёров (звезда; гетеросинаптическая норма —
        Chistiakova et al. 2014). Своя мысль и тело синапсов не растят — храповика своей ходьбы нет.
        Среда — НАКАЧКА (Игорь 10-08: «мысли в тихой комнате не затухают»): мощность постоянна, одна полная сборка (|H|²/n = 1;
        покой мозга тратит почти всю его энергию — Raichle & Mintun 2006); когерентна её доля s = ΣJ²/(ΣJ² + J0²) —
        нормировка с полунасыщением на полу слышимости (Carandini & Heeger 2012: J0 — тяга сборки на полу 1/√n по полному
        синапсу), прочее — флуктуация n осцилляторов (шум конечного размера ~1/√N — Mazzucato et al. 2015): тяга ниже пола
        остаётся ниже пола, посев не раздувается, давление сна ослабляет мысль. Вход мира держит резонанс волн своих узлов в
        единице — всех разом, точно — и течёт, пока звучит: соседнее захватывается при резонансе (Nakazawa et al. 2002;
        Neely 1977); принимать слышимое не может. → фокус потока: строка, где присутствие растёт и держится (только что
        услышанное тает — это эхо, не мысль) и куда течёт подача, не тише σ | −1. Зерно — запись (`house.device`): до входа
        мира и после — два графа на строение среды (`_flow` их сбрасывает); вход мира и случайные фазы флуктуации кладутся
        между ними — их число и зерно меняются чаще строения. → (до, после)."""
        from house.device import capture
        torch, dev = torch_device()
        cap = self.x.shape[0]
        a = SimpleNamespace(free=torch.zeros(cap, dtype=self.x.dtype, device=dev), aff=torch.zeros(cap, dtype=self.x.dtype,
                            device=dev), aff_at=(), p=torch.zeros((), dtype=torch.float64, device=dev),
                            rand=torch.zeros(self.n, dtype=torch.float64, device=dev), out=None, graph=None)
        b = SimpleNamespace(H=torch.zeros_like(self.H), alpha=torch.zeros(cap, dtype=self.x.dtype, device=dev), out=None,
                            graph=None)

        def before(io):
            x0 = self.x.clone()
            keep = float(np.exp(-GRAIN_S / TAU_S))
            geo = self._geo
            S = self.E + self.A + geo.V + geo.V.T
            w = S * S / S.sum(0).clamp_min(1e-12)[None, :]
            self.P.copy_(w / w.sum(1, keepdim=True).clamp_min(1e-12))
            awake = 1.0 - (geo.whole.T @ self.f) / geo.whole_n         # бодрость целого, где узел — часть
            out = x0 * ((1.0 - keep) / GRAIN_S) * awake
            floor = self.x_min * (1.0 - keep) / GRAIN_S                # J0: тяга сборки на полу слышимости по полному синапсу
            o = (self.Z.conj() @ self.H).real / self.n
            fm = (self.f * geo.live).sum() / geo.live_n                # гомеостаз популяции: средняя тянет вполовину,
            homeo = torch.where(self.f > 0, fm / (fm + self.f).clamp_min(1e-12), torch.ones_like(self.f))   # отдохнувший — вся
            pull = (((self.P.T @ out) + io.aff * floor * (1.0 - o).clamp(min=0.0)) * io.free * (1.0 - x0)
                    * (1.0 - self.dep) * homeo * awake)
            # прожектор популяции: каждый против сильнейшего соперника своей области своего этажа (мембрана оседает за зерно)
            fi, mine = geo.fi, geo.mine
            J = torch.zeros_like(pull)
            v = torch.zeros_like(pull)
            for _ in range(_M_STEPS):
                top = torch.topk(torch.where(mine, J[None, :], torch.full_like(J, -1.0)[None, :]), 2, dim=1).values
                v = v + 0.25 * ((pull - torch.where(J >= top[fi, 0], top[fi, 1], top[fi, 0]).clamp(min=0.0)) - v)
                J = v.clamp(min=0.0)
            J = J / (1.0 + io.p)
            jj = (J * J).sum()
            s = jj / (jj + floor * floor)
            D = self.Z.T @ (J * GRAIN_S).to(self.Z.dtype)
            kH = self.H * keep
            dd = D.abs().pow(2).sum()
            bb = (kH.conj() * D).real.sum()
            room = self.n * (1.0 - keep * keep)    # подача: столько, сколько отпускает одна полная сборка (|H|²/n = 1)
            g = torch.where(dd > 0, (torch.sqrt(bb * bb + dd * room * s) - bb) / dd.clamp_min(1e-30), torch.zeros_like(dd))
            J = J * g
            # флуктуация — остаток накачки волной случайных фаз
            xi = torch.exp(1j * TWO_PI * io.rand)
            return x0, J, kH + D * g + (xi * torch.sqrt((1.0 - s) * room / self.n).double()).to(self.H.dtype)

        def after(io):
            x0, J, _H = a.out
            self.H.copy_(io.H)
            x = self._presence(io.H)
            xm = self.x_min
            self.x.copy_(x)
            # ресурс сборки: быстрый — депрессия (миг присутствия тратит долю U = ½, восстановление за `TAU_REC_S`);
            #   медленный — один закон узлов мысли и актов тела (`FATIGUE_KEEP` за миг, присутствие копится мигами: отдых
            #   ~20 с); целое тратит каждая его пройденная часть сполна (часть тратит целое — Rabinovich et al. 2014; общий
            #   порог единицы — Russo & Treves 2012); уставшее целое не шлёт и не берёт — ни само, ни его части
            moments = GRAIN_S / MOMENT_S
            self.dep.copy_((self.dep + HALF_SATURATED * x * (1.0 - self.dep) * moments
                            - self.dep * (GRAIN_S / TAU_REC_S)).clamp(0.0, 1.0))
            spent = (x + self._geo.V @ x).clamp(max=1.0)
            self.f.copy_((self.f * FATIGUE_KEEP ** moments + spent * moments * (1.0 - FATIGUE_KEEP)).clamp(max=1.0))
            # пластичность: удивительное появление входа мира — «что за чем» от прошлого события своего этажа; событие сменяет
            #   его в регистре этажа; со-удержание — единица, деленная в меру присутствия партнёров этажа
            alpha = io.alpha * (1.0 - x0).clamp(0.0, 1.0)           # неожиданность: чего присутствие входа до прихода не держало
            born = (x - x0).clamp(min=0.0) * alpha
            same = self._geo.same
            ev = (alpha > 0.0).to(x.dtype)
            self.E.add_(self.last[:, None] * same * alpha[None, :])
            closed = (self._geo.V.T @ ev).clamp(max=1.0)              # целое, прозвучав, закрывает цепь своих частей
            self.last.copy_(torch.where(ev > 0, torch.ones_like(ev),
                                        self.last * (1.0 - (same * ev[None, :]).amax(1)) * (1.0 - closed)))
            co = x[:, None] * same
            dA = co * (born / co.sum(0).clamp_min(1e-12))[None, :]
            self.A.add_(dA + dA.T)
            rise = torch.where((x > x0) & (x >= xm), J, torch.zeros_like(J))
            f = rise.argmax()
            return torch.where(rise.max() * TAU_S >= xm, f, torch.full_like(f, -1))

        a.body, b.body = before, after
        capture(a, before)
        capture(b, after, (self.H, self.u, self.x, self.dep, self.f, self.E, self.A, self.last))
        return a, b

    def follows(self, a, b) -> bool:
        """Течёт ли от `a` к `b` синапс — продолжение мысли."""
        ra, rb = self._row.get(str(a)), self._row.get(str(b))
        return ra is not None and rb is not None and bool(self.P[ra, rb] > 0)

    def live_to(self, t: float, pressure: float = 0.0) -> list:
        """Среда живёт до `t` с мира зёрнами; входы мира держат свои сборки. → [(с мира, ключ фокуса | None)] по зёрнам."""
        torch, dev = torch_device()
        k_to = int(np.floor(float(t) / GRAIN_S + 1e-6))
        if k_to <= self._k:
            return []
        from house.device import replay
        self._flow()
        if self._law is None:
            self._law = self._grain_law()
        before, after = self._law
        before.p.fill_(float(pressure))
        k_first, foci = self._k, []
        while self._k < k_to:
            bounds = [b for s in self._src + self._aff for b in (s[1], s[2]) if self._k < b < k_to]
            k_next = min(bounds, default=k_to)
            clamp = torch.zeros_like(self.live)
            on = [s[0] for s in self._src if s[1] <= self._k < s[2]]
            if on:
                clamp[torch.as_tensor(on, device=dev)] = True
            free = (~clamp & self.live).float()
            ci = clamp.nonzero().flatten()
            Zs = self.Z[ci]                                       # вход мира отрезка: его коды и обратные перекрытия
            starts = {s[0] for s in self._src if s[1] == self._k}
            new = torch.as_tensor([int(r) in starts for r in ci.tolist()], dtype=after.alpha.dtype, device=dev)
            Gi = torch.linalg.pinv((Zs.conj() @ Zs.T).real / self.n, hermitian=True)
            body: dict = {}
            for r, k0, k1, a in self._aff:                     # строку держит громкий из её входов
                if k0 <= self._k < k1:
                    body[r] = max(body[r], a) if r in body else a
            held = tuple(sorted(body.items()))
            if held != before.aff_at:                          # афферент ложится в запись, лишь когда сменился
                v = np.zeros(before.aff.shape[0], dtype=np.float32)
                for r, a in held:
                    v[r] = a
                before.aff.copy_(torch.from_numpy(v))
                before.aff_at = held
            before.free.copy_(free)
            k_seg = self._k
            for k in range(self._k, k_next):
                t_k = (k + 1) * GRAIN_S
                # флуктуация: зерно мира и сид дома задают её фазы (нарезка времени её не меняет)
                gen = torch.Generator(device=dev).manual_seed(self._seed * 1_000_003 + int(round(float(t_k) / GRAIN_S)))
                before.rand.copy_(torch.rand(self.n, generator=gen, device=dev, dtype=torch.float64))
                H = replay(before)[2]
                o = (Zs.conj() @ H).real / self.n                      # вход мира: резонанс своих узлов — единица, всех разом
                after.H.copy_(H + Zs.T @ (Gi @ (1.0 - o)).to(self.Z.dtype))
                after.alpha.zero_()                                     # событие — вход, что мир предъявил с этого зерна
                if k == k_seg:
                    after.alpha[ci] = new
                foci.append(replay(after).clone())
            self._k = k_next
        self._src = [s for s in self._src if s[2] >= self._k]          # кончившийся сейчас ещё продолжим следующим кадром
        self._aff = [s for s in self._aff if s[2] > self._k]
        rows = torch.stack(foci).cpu().tolist()
        out = [((k_first + i + 1) * GRAIN_S, self._key_at[j] if j >= 0 else None) for i, j in enumerate(rows)]
        self._sweep()
        return out

    # ── держимое — чтение среды ──
    def _held_mask(self):
        """Держимое — присутствие, пережившее подавление (`_presence`), выше флуктуации n осцилляторов (1/√n)."""
        return self.live & (self.x >= self.x_min)

    def window(self) -> list:
        """Держимое по убыванию активности (равные — порядком строк): [(ключ, активность)]."""
        rows = self._held_mask().nonzero().flatten().cpu().numpy()
        x = self.x.cpu().numpy()
        return [(self._key_at[r], float(x[r])) for r in rows[np.argsort(-x[rows], kind="stable")]]

    def held_keys(self) -> list:
        """Держимое по убыванию активности."""
        return [k for k, _x in self.window()]

    # ── абстракция ──
    def chunk_members(self, key) -> list:
        """Один уровень разворота по возрастанию `C` (у чанка — порядок); пусто для конкретного."""
        r = self._row.get(str(key))
        if r is None:
            return []
        w = self.C[r].cpu().numpy()
        rows = np.flatnonzero(w > 0)
        return [self._key_at[i] for i in rows[np.argsort(w[rows], kind="stable")]]

    def concrete_members(self, key, _seen=None):
        """Конкретные ключи под чанком на любой глубине, в порядке разворота (вид множества); конкретный отдаёт себя."""
        _seen = set() if _seen is None else _seen
        k = str(key)
        if k in _seen:
            return {}.keys()
        _seen.add(k)
        members = self.chunk_members(k) if k.startswith(("chunk:", "имя:")) else []
        if not members:
            return {k: None}.keys()
        out: dict = {}
        for m in members:
            out.update(dict.fromkeys(self.concrete_members(m, _seen)))
        return out.keys()

    def wrap(self, items) -> "str | None":
        """Абстракция — один закон на всяком этаже: сказанное миром между двумя его ключами (слова предложения — на точке,
        предложения реплики — на её конце) звучит этажу выше суперпозицией членов и ложится тем же законом тождества
        (`recall` среди целых этажа), а раз части целого точны — ещё и в бассейне: подсказка больше чем наполовину его (½ —
        сходимость на один аттрактор; коды частей — против общей оси живых, как у присутствия: общее тождества не несёт, и
        предложение с тремя общими словами — не старое целое; у формы и вида части неточны — им хватает выступить из ряда
        вон): узнано —
        углубляется, сумма копит; нет — вербует целое с разворотом в порядке членов.
        «Что за чем» целых растёт само, когда целое прозвучит (ухо, `Listening`). Меньше двух членов — свёртки нет. Этаж
        целого пишется при рождении (`_floor_over`). → ключ."""
        keys, phs = [], []
        for key, ph in items:
            if str(key) not in keys:
                keys.append(str(key))
                phs.append(np.asarray(ph, dtype=float) % TWO_PI)
        if len(keys) < 2:
            return None
        rows = [self._ensure(k, phs[i]) for i, k in enumerate(keys)]
        lvl = self._floor_over(rows)
        torch, dev = torch_device()
        cue_np = np.sum([np.exp(1j * p) for p in phs], axis=0)
        cue = torch.as_tensor(cue_np, dtype=torch.complex64, device=dev)
        ck, _sc = self.recall(CHUNK, cue, floor=lvl)
        if ck is not None:                                        # целое из точных частей — в бассейне: подсказка больше чем
            live = self.live.to(self.x.dtype)                     #   наполовину его (½ — сходимость на один аттрактор), коды —
            m = (self.Z * live[:, None]).sum(0) / live.sum().clamp_min(1.0)   # против общей оси живых (её тождество не несёт)
            mine_c = (self.Z[torch.as_tensor(rows, device=dev)] - m).sum(0)
            theirs = (self.C[self._row[ck]] > 0).nonzero().flatten()
            theirs_c = (self.Z[theirs] - m).sum(0)
            if float((theirs_c.conj() @ mine_c).real) <= HALF_SATURATED * float(theirs_c.abs().norm() * mine_c.abs().norm()):
                ck = None
        if ck is not None:                                        # узнан: волна и члены стабильны, глубина растёт
            self.depth[self._row[ck]] += _DURABLE_CHUNK_DEEPEN
        else:
            ck = self._recruit("chunk:", np.angle(cue_np) % TWO_PI, _DURABLE_CHUNK_INIT)
            r = self._row[ck]
            self.lvl[r] = lvl
            for i, m in enumerate(rows):
                self.C[r, m] = float(i + 1)                         # номер члена — порядок разворота
        self._lay(self._row[ck], cue)
        self._last[lvl] = ck
        self._stale = True
        return ck

    def chunk_chain(self, depth: int = 24) -> list:
        """Цепь предложений в порядке разговора: от последнего чанка назад по «что за чем»; пройденное не повторяется."""
        cur, out = self._last.get(1), []
        while cur is not None and cur in self._row and cur not in out and len(out) < int(depth):
            out.append(cur)
            cur, _ = self.next_of(cur, backward=True)
        return out[::-1]

    def depth_of(self, key) -> float:
        """Вес долговременного бассейна; 0 для прочих."""
        r = self._row.get(str(key))
        return 0.0 if r is None else float(self.depth[r])

    # ── ночь ──
    def rem_downscale(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Ночь (Tononi SHY): бассейны и связи слабеют законом глубины (`downscaled`: глубокое — медленнее), ниже `floor` —
        атрофия; среда засыпает — активность гаснет. → ушедшее."""
        import torch
        pruned: list = []
        d = self.depth.cpu().numpy().astype(float)
        for r in np.flatnonzero(d > 0):
            nd = float(downscaled(d[r], factor, floor))
            d[r] = nd
            if nd < float(floor):
                key = self._key_at[r]
                d[r] = 0.0
                self.C[r] = 0
                self.lex[r] = 0
                pruned.append(key)
        self.depth.copy_(torch.as_tensor(d, dtype=torch.float32, device=self.depth.device))
        for M, arrow in ((self.E, "→"), (self.A, "↔")):          # связи — тем же законом
            W = M.cpu().numpy().astype(float)
            ij = np.argwhere(W > 0)
            if arrow == "↔":
                ij = ij[ij[:, 0] < ij[:, 1]]
            for i, j in ij:
                w = float(downscaled(W[i, j], factor, floor))
                if w < float(floor):
                    w = 0.0
                    pruned.append(f"{self._key_at[i]}{arrow}{self._key_at[j]}")
                W[i, j] = w
                if arrow == "↔":
                    W[j, i] = w
            M.copy_(torch.as_tensor(W, dtype=torch.float32, device=M.device))
        self.x.zero_()
        self.u.zero_()
        self.f.zero_()
        self.H.zero_()
        self.last.zero_()
        self._stale = True
        self._sweep()
        return pruned

    def mass(self) -> float:
        """Доля ядра в давлении сна: всё, что ночь спускает."""
        return float(self.E.sum() + 0.5 * self.A.sum() + self.depth.sum())

    # ── связка: только стоящее само (`_anchored`); среда оседает заново ──
    def to_dict(self) -> dict:
        anchored = self._anchored().cpu().numpy()
        rows = [r for r, k in enumerate(self._key_at) if k is not None and anchored[r]]
        keep = set(rows)
        ph = np.angle(self.Z.cpu().numpy())
        E, A, C = (m.cpu().numpy() for m in (self.E, self.A, self.C))
        depth = self.depth.cpu().numpy()
        lvl = self.lvl.cpu().numpy()
        lex = self.lex.cpu().numpy()
        key = self._key_at
        return {
            "n_units": self.n, "seed": self._seed,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "edges": [[key[i], key[j], float(E[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "assoc": [[key[i], key[j], float(A[i, j])] for i, j in np.argwhere(A > 0) if i < j and i in keep and j in keep],
            "unfold": [[key[i], key[j], float(C[i, j])] for i, j in np.argwhere(C > 0) if i in keep and j in keep],
            "basins": {key[r]: float(depth[r]) for r in rows if depth[r] > 0},
            "floors": {key[r]: int(lvl[r]) for r in rows if lvl[r] > 0},
            "sums": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows
                     if key[r].startswith(("имя:", "вещь:", "chunk:"))},
            "labels": {k: v for k, v in self._labels.items() if k in self._row and self._row[k] in keep},
            "born": {k: int(v) for k, v in self._born.items()},
            "last": {str(lv): k for lv, k in self._last.items() if k in self._row},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), seed=int(d["seed"]))
        torch, dev = torch_device()
        for k, ph in d["nodes"].items():
            inst._alloc(str(k), ph)
        for name, triples in (("E", d["edges"]), ("A", d["assoc"]), ("C", d["unfold"])):
            M = getattr(inst, name)
            for a, b, w in triples:
                i, j = inst._row[str(a)], inst._row[str(b)]
                M[i, j] = float(w)
                if name == "A":
                    M[j, i] = float(w)
        for k, dep in d["basins"].items():
            inst.depth[inst._row[str(k)]] = float(dep)
        for k, fl in d["floors"].items():
            inst.lvl[inst._row[str(k)]] = float(fl)
        for k, (re, im) in d["sums"].items():
            inst.lex[inst._row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64,
                                                          device=dev)
        inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
        inst._born = {str(k): int(v) for k, v in d["born"].items()}
        inst._last = {int(lv): str(k) for lv, k in d["last"].items()}
        inst._stale = True
        return inst
