"""Поле мысли — СРЕДА (Игорь 10-07: «поле — среда, которую волны звука и зрения возмущают, интерферируют; релаксирует оно
потому, что само такое, а не функциями на нём»; «поле было построено на подавлении, а не на активации»). Состояние — волна
поля `H` (n осцилляторов): вход мира держит резонанс волны своего узла полным, пока длится, и течёт — соседнее
захватывается при резонансе; всё релаксирует за τ; синапс «что за чем» `E` несёт отпущенное к приёмникам, и принятое
входит в волну их волнами; член ↔ чанк `C` (номер члена; у имени — вес формы) — разворот, со-удержание `A` — звезда слова. Узел
(слово, имя, вещь, место, чанк) — сборка с волной `Z`: тождество (звук резонирует с лежащей волной — тот же узел, иначе
новая дорожка) и присутствие — разреженное объяснение волны сборками ПОДАВЛЕНИЕМ (соседи тормозят друг друга в меру
положительного перекрытия волн; что не выступает над шумом суперпозиции — погашено): «кот» читается обоими своими чанками,
кот ⊕ серый разом — одним. Мысль — куда течёт поток; абстракция — один закон на всяком этаже по ключам мира (`wrap`); глубина бассейна, сумма форм
имени `lex`. Адрес узла — ключ органа; текст — метка рта.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import (ADAPTIVE_MIN_SAMPLES, FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, NIGHT_FACTOR, NIGHT_FLOOR,
                        OUT_OF_ORDINARY, TWO_PI, adaptive_resonance_threshold, downscaled)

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
_GATE_BLOCK = 256                # контрольных слов на стопку у ворот имени (память, не физика)

#: области поля — по префиксу ключа органа; прочее — своя область
_AREAS = ("слово:", "имя:", "вещь:", "место:", "chunk:", "тело:")
WORD, NAME, THING, PLACE, CHUNK, BODY, OTHER = range(7)


class BeliefCore:
    def __init__(self, n_units: int = 256, seed: int = 42):
        self.n = int(n_units)
        self._seed = int(seed)
        from house.laws import Projector
        self._projector = Projector(self.n, self._seed)            # вход → N фаз (одна проекция на дом, по сиду)
        self._row: dict[str, int] = {}                             # адрес → строка
        self._key_at: list = []                                    # строка → адрес (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}
        self._n_words = 0
        self._n_names = 0
        self._n_things = 0
        self._n_chunks = 0
        self._chunk_names: dict[str, str] = {}                     # чанк → имя (пускает `name_gate`)
        self._chunk_name_ph: dict[str, np.ndarray] = {}
        self._last: dict[int, str] = {}                            # этаж → последний свёрнутый на нём
        self._k = 0                                                # зёрен прожито: время среды k·GRAIN_S
        self._src: list = []                                       # входы мира: [строка, зерно начала, конца]
        self._aff: list = []                                       # входы тела: [строка, зерно начала, конца, сила]
        self._onsets: list = []                                    # (зерно начала, свой ли голос) — последние входы
        self._stale = True                                         # синапсы сменились — поток заново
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
               "entered": torch.zeros(cap, dtype=torch.float64, device=dev)}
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
        """Новый узел с волной `phases`; вместилище растёт вдвое."""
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
        self.live[r] = True
        self._set_wave(r, phases)
        return r

    def _release(self, rows) -> None:
        """Узлы уходят: строки свободны, метка уходит с волной."""
        rows = [int(r) for r in rows]
        if not rows:
            return
        torch, dev = torch_device()
        ix = torch.as_tensor(rows, device=dev)
        for name in ("Z", "lex", "x", "u", "f", "depth", "lvl", "dep", "entered"):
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
                self._chunk_names.pop(key, None)
                self._chunk_name_ph.pop(key, None)
        self._stale = True

    def _set_wave(self, r: int, phases) -> None:
        torch, dev = torch_device()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        self.Z[r] = torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)
        self._stale = True

    def _z(self, phases):
        """Фазы → единичные фазоры на устройстве."""
        torch, dev = torch_device()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        return torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def project(self, embedding) -> np.ndarray:
        """Вход → N фаз (проектор по сиду: переживает рестарт без сохранения) — вход всякой волны в среду: слово, вид,
        место."""
        return self._projector.project(embedding)

    def prepare(self, size: int) -> None:
        """Проектор входа ширины `size` — строить дорого: вне замка ядра, под ним только читается."""
        self._projector.prepare(int(size))

    @property
    def n_nodes(self) -> int:
        return len(self._row)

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
            k = f"слово:#{self._n_words}"
            self._n_words += 1
            self._alloc(k, phases)
        if label:
            self._labels[k] = str(label)
        return k

    def label(self, key) -> "str | None":
        """Голос: слово — сказанное о нём, имя — весомейшая форма, чанк — заработанное имя, прочее — None."""
        k = str(key)
        if k.startswith("имя:"):
            r = self._row.get(k)
            if r is None:
                return None
            w = self.C[r]
            return self._labels.get(self._key_at[int(w.argmax())]) if bool((w > 0).any()) else None
        if k.startswith("chunk:"):
            return self._chunk_names.get(k)
        return self._labels.get(k)

    # ── сумма членов: имя собирает формы, вещь — виды ──
    def _resonance(self, area: int, cue) -> tuple:
        """Закон суммы: узел области `area` — сумма волн своих членов с модулем (где члены согласны — вес, где расходятся —
        ноль); подсказка `cue` (комплексная, n) читается Re(S̄·cue) / Σ|S|; узлов меньше нормы выборки — ширины нет.
        → (строки области, отклики | None)."""
        rows = (self.live & (self.area == area)).nonzero().flatten()
        if rows.numel() < 1 + ADAPTIVE_MIN_SAMPLES:
            return rows, None
        S = self.lex[rows]
        return rows, ((S.conj() @ cue).real / S.abs().sum(1).clamp_min(1e-12)).cpu().numpy()

    # ── имя — лексема: формы, собранные миром ──
    def lexeme_read(self, phases, sigma_k: float) -> tuple:
        """Имя волны (`_resonance`: основа весит, окончание нет), выступающее из прочих на `sigma_k` (медиана ⊕ MAD); имён
        меньше нормы выборки — «не знаю». → (имя | None, перекрытие)."""
        rows, sc = self._resonance(NAME, self._z(phases))
        if sc is None:
            return None, 0.0
        j = int(np.argmax(sc))
        bar = adaptive_resonance_threshold(np.delete(sc, j), sigma_k=float(sigma_k), robust=True)
        key = self._key_at[int(rows[j])]
        return (key, float(sc[j])) if sc[j] > bar else (None, float(sc[j]))

    def lexeme_learn(self, lex, member: str, phases, weight: float = 1.0) -> str:
        """Форма в имя: волна (весом удержания вещи) — в сумму, форма — член разворота; волна имени — угол суммы; имя —
        долговременный бассейн тем же законом, что чанк; `lex` None — имя рождается. → ключ имени."""
        r = self._row.get(str(lex)) if lex is not None else None
        if r is None or not str(lex).startswith("имя:"):
            lex = f"имя:#{self._n_names}"
            self._n_names += 1
            r = self._alloc(lex, phases)
            self.depth[r] = _DURABLE_CHUNK_INIT - _DURABLE_CHUNK_DEEPEN
        m = self._row.get(str(member))
        if m is None:
            m = self._alloc(str(member), phases)
        self.lex[r] += float(weight) * self._z(phases)
        self.C[r, m] += float(weight)
        self.depth[r] += _DURABLE_CHUNK_DEEPEN
        self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
        self._stale = True
        return str(lex)

    # ── вещь — сумма своих видов ──
    def see(self, lay, write, place: "str | None" = None) -> str:
        """Встреча → вещь ВОРОНКОЙ (Игорь 10-08: «узнал — скатилось, нет — лежит на плато или роет новую яму») тем же
        законом, каким имя собирает формы (`_resonance`): яма вещи — сумма видов её фиксаций против фона (плато — прожитая
        средняя волна, вычтена у органа); где виды согласны — глубина, где расходятся — плоско: яма из несхожего мелеет
        сама и хабом не становится. Тождество — вещь В МЕСТЕ (гиппокамп; модель BIC): место `place`, где тело, вспоминает
        свои вещи (ребро «место → вещь» прежнего визита), и встреча `lay` (сумма её фиксаций против фона — периринальный
        код, прямой путь) скатывается в ту из них, что выступила из всех вещей из ряда вон (`OUT_OF_ORDINARY`); вне своего
        места вещь лишь знакома родом — память разводит контексты (Leutgeb et al. 2005), встреча роет; вещей меньше нормы
        выборки — ширины нет. Не скатилась — роет `вещь:#k` волной `write` (зубчатая пишет — Treves & Rolls 1992);
        встреча ложится в сумму ямы. → ключ."""
        torch, dev = torch_device()
        c = torch.as_tensor(np.asarray(lay), dtype=torch.complex64, device=dev)
        rows, sc = self._resonance(THING, c)
        pr = self._row.get(str(place)) if place is not None else None
        key = None
        if sc is not None and pr is not None:
            here = (self.E[pr, rows] > 0.0).cpu().numpy()
            if here.any():
                j = int(np.flatnonzero(here)[np.argmax(sc[here])])
                if sc[j] > adaptive_resonance_threshold(np.delete(sc, j), sigma_k=OUT_OF_ORDINARY, robust=True):
                    key = self._key_at[int(rows[j])]
        if key is None:
            key = f"вещь:#{self._n_things}"
            self._n_things += 1
            r = self._alloc(key, write)                             # прежде записи: рост вместилища меняет тензоры
            self.depth[r] = _DURABLE_CHUNK_INIT
        else:
            self.depth[self._row[key]] += _DURABLE_CHUNK_DEEPEN     # узнана снова — глубже (LTP), как имя и чанк
        self.lex[self._row[key]] += c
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

    def plant_edge(self, from_phases, to_phases, weight: float = 1.0, durable: "tuple[str, str] | None" = None) -> None:
        """Ребро from→to по ключам `durable` (без них — ничего): повтор углубляет, ночь спускает."""
        if durable is None:
            return
        a = self._ensure(str(durable[0]), from_phases)
        b = self._ensure(str(durable[1]), to_phases)
        self.E[a, b] += float(weight)
        self._stale = True

    def plant_assoc(self, a_phases, b_phases, weight: float = 1.0, durable: "tuple[str, str] | None" = None) -> None:
        """Со-удержание a↔b (звезда слова) по ключам `durable`; закон — как у ребра."""
        if durable is None:
            return
        a = self._ensure(str(durable[0]), a_phases)
        b = self._ensure(str(durable[1]), b_phases)
        self.A[a, b] += float(weight)
        self.A[b, a] += float(weight)
        self._stale = True                                       # со-удержание течёт — поток заново

    def clustering(self, key, among=None) -> float:
        """Доля связанных пар среди соседей по со-удержанию (в `among`); 1 при < 2. Хаб (служебное слово) выдаёт себя
        низкой — топологией, без списка стоп-слов."""
        r = self._row.get(str(key))
        if r is None:
            return 1.0
        nb = self.A[r] > 0
        if among is not None:
            sel = self._mask_keys(among)
            nb = nb & sel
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
    def _carry(self, z, backward: bool):
        """Шаг волны по полю «что за чем»: W z = Σ E_ab z_b (z̄_a·z) / n (назад — Wᴴ)."""
        c = self.Z.conj() @ z
        Et = self.E if backward else self.E.T
        u = Et @ c.real + 1j * (Et @ c.imag)
        return (self.Z.T @ u.to(self.Z.dtype)) / self.n

    def _spec(self, r, backward: bool, own: bool):
        """Специфичность: доля входящего веса из `r` (назад — исходящего в `r`); без ребра от `r` — 0: «что за чем» —
        свойство рёбер, не созвучия кодов. `own` — доля веса `r`, P(имя | вещь)."""
        num = self.E[:, r] if backward else self.E[r]
        if own:
            den = num.sum().expand_as(num)
        else:
            den = self.E.sum(1) if backward else self.E.sum(0)
        return (num / den.clamp_min(1e-12)) * (den > 0)

    def step_from(self, x_from, start: "str | None", kind: "str | None" = None, not_kind: "str | None" = None,
                  keys=None, backward: bool = False, own: bool = False) -> tuple:
        """Единственное чтение «что за чем» — замер структуры, не ход среды: шаг от `x_from`, выбор в популяции по проекции
        × специфичности; `start` и чанк без ребра — не преемники. → (ключ | None, проекция)."""
        r = self._row.get(str(start)) if start is not None else None
        if not self._row or r is None:
            return None, 0.0
        v = self._carry(self._z(x_from), backward)
        o = self._overlaps(v) * self._spec(r, backward, own)
        m = self._mask(kind, not_kind, keys)
        m &= ~((self.area == CHUNK) & ((self.E.sum(0) + self.E.sum(1)) <= 0))
        m[r] = False
        o = o.masked_fill(~m, float("-inf"))
        i = int(o.argmax())
        val = float(o[i])
        if not np.isfinite(val) or val <= 0.0:                    # шага нет
            return None, 0.0
        return self._key_at[i], val

    def _predicted_next(self, from_phases, backward: bool = False) -> tuple:
        """Следствие (назад — причина): ближайший узел, шаг по направленной части (двойник без ребра не перехватит).
        → (фазы, ключ, проекция); пробел — (сырая проекция, None, 0)."""
        z = self._z(from_phases)
        j, _ = self._nearest_row(z, self.live)
        start = self._key_at[j] if j >= 0 else None
        pred = np.angle(self._carry(z, backward).cpu().numpy()).astype(float) % TWO_PI
        k, ov = self.step_from(from_phases, start, not_kind="chunk:", backward=backward)
        if k is None:
            return pred, None, 0.0
        return self.phases(k), k, ov

    def next_of(self, key, backward: bool = False) -> tuple:
        """Шаг от узла в своей популяции (чанк среди чанков, прочее среди прочих). → (ключ | None, проекция)."""
        xi = self.phases(key)
        if xi is None:
            return None, 0.0
        if str(key).startswith("chunk:"):
            return self.step_from(xi, str(key), kind="chunk:", backward=backward)
        return self.step_from(xi, str(key), not_kind="chunk:", backward=backward)

    def causal_completion(self, phases, bar: float = 0.5) -> dict:
        """Причина и следствие высказывания; пустая сторона — зерно вопроса («почему?» / «к чему?»). `bar` постоянный:
        одно перекрытие против одного аттрактора."""
        j, _ = self._nearest_row(self._z(phases), self.live) if self._row else (-1, -1.0)
        here = self._key_at[j] if j >= 0 else None
        _f, fwd_key, fwd_ov = self._predicted_next(phases, backward=False)
        _b, bwd_key, bwd_ov = self._predicted_next(phases, backward=True)
        effect = (fwd_key, fwd_ov) if (fwd_key != here and fwd_ov > bar) else None
        cause = (bwd_key, bwd_ov) if (bwd_key != here and bwd_ov > bar) else None
        return {"here": here, "cause": cause, "effect": effect, "cause_ov": float(bwd_ov), "effect_ov": float(fwd_ov)}

    def surprise(self, from_phases, actual_to_phases) -> float:
        """Причинная ошибка ∈ [0, 1]: предсказанное против последовавшего."""
        predicted, _, _ = self._predicted_next(from_phases)
        actual = np.asarray(actual_to_phases, dtype=float) % TWO_PI
        return float((1.0 - np.cos(actual - predicted).mean()) / 2.0)

    def superpose(self, keys, weights=None):
        """Σ wₖ·e^{iξₖ} → (фазы, амплитуда); неизвестные ключи пропускаются."""
        keys = list(keys)
        weights = [1.0] * len(keys) if weights is None else list(weights)
        rows = [(self._row[str(k)], float(w)) for k, w in zip(keys, weights) if str(k) in self._row]
        composite = np.zeros(self.n, dtype=complex)
        for r, w in rows:
            composite += w * self.Z[r].cpu().numpy()
        return np.angle(composite) % TWO_PI, np.abs(composite)

    # ── среда: входы мира и закон ──
    @property
    def x_min(self) -> float:
        """Пол слышимости сборки: флуктуация n осцилляторов в покое, 1/√n."""
        return 1.0 / float(np.sqrt(self.n))

    def sound(self, key: str, phases, t0: float, t1: float, own: bool = False) -> None:
        """Вход мира — сила во времени: сборка `key` полна с `t0` до `t1` (с мира, на зерне уха; не раньше прожитого);
        продолжение того же входа длит его, не начинает заново. `own` — свой голос."""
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
        self._onsets = (self._onsets + [(k0, bool(own))])[-64:]

    def afferent(self, key: str, phases, t0: float, t1: float, a: float) -> None:
        """Вход тела (`body/heart`): сборка `key` тянет подачу с `t0` до `t1` (с мира) афферентной силой в `a` раз громче
        пола среды (J0 — её собственная флуктуация, `_step`), `a` ∈ [0, √n]: на √n — как отпуск полной сборки, весь размах
        среды; в меру неожиданности своей волны; резонанс не держит, как вход мира, — тонет в мысли, что тянет громче, и
        слышна в тишине (Petzschner et al. 2019; Feinstein et al. 2018)."""
        r = self._row.get(str(key))
        if r is None:
            r = self._alloc(str(key), phases)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        a = min(float(np.sqrt(self.n)), max(0.0, float(a)))
        self._aff.append([r, k0, max(k0 + 1, int(round(float(t1) / GRAIN_S))), a])

    def sense(self, items, t0: float, t1: float) -> None:
        """Чувство держит видимое на время кадра: (ключ, фазы) — волна узла та, с которой вошёл."""
        for key, ph in items:
            r = self._row.get(str(key))
            if r is not None:
                self._set_wave(r, ph)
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

    def own_last(self, t: float) -> bool:
        """Последний вход мира до `t` — свой голос?"""
        k = int(round(float(t) / GRAIN_S))
        past = [(k0, o) for k0, o in self._onsets if k0 <= k]
        return bool(past) and max(past, key=lambda p: p[0])[1]

    def _flow(self) -> None:
        """Синапсы → поток (на смене синапсов): P[a, k] — доля отпущенного сборкой `a`, что течёт к `k`, по трём синапсам —
        «что за чем» `E` (от слова к слову, от свёрнутого к свёрнутому на его этаже), разворот `C` в обе стороны (чанк → свои
        члены, член → чанки, где он есть: вниз и вверх по этажам) и со-удержание `A` (слова одной фразы — симметричный Хебб,
        `W_sym` старого ядра). Синапс — в квадрате своей специфичности: вход `k` делится на всех, кто в него ведёт, — хаб
        берёт мало; строка — на единицу. Этаж узла (`_level`) — здесь же: подавление читает внутри этажа. Здесь же —
        СТРОЕНИЕ среды, что живёт до следующей смены узлов и синапсов (`_geo`): живые, общая ось и перекрытия кодов своего
        этажа, целые и их части, этажи прожектора."""
        if not self._stale:
            return
        torch, _dev = torch_device()
        V = (self.C > 0).to(self.E.dtype)
        S = self.E + self.A + V + V.T
        w = S * S / S.sum(0).clamp_min(1e-12)[None, :]
        self.P.copy_(w / w.sum(1, keepdim=True).clamp_min(1e-12))
        # этаж (`_level`) разом: целое — на один выше старшей части (чанк над словами, имя над формами), до неподвижной точки
        held = (self.C > 0).cpu().numpy()
        whole = held.any(axis=1)
        lv = np.zeros(whole.shape[0])
        while True:
            nxt = np.where(whole, 1.0 + np.where(held, lv[None, :], 0.0).max(axis=1), 0.0)
            if np.array_equal(nxt, lv):
                break
            lv = nxt
        lv = torch.as_tensor(lv, dtype=self.lvl.dtype, device=self.lvl.device) * self.live
        lv[self.area == BODY] = -1.0                             # тело — свой этаж, слов не гасит
        self.lvl.copy_(lv)
        live = self.live.to(self.x.dtype)
        cnt = live.sum()
        m = (self.Z * live[:, None]).sum(0) / cnt.clamp_min(1.0) * (cnt >= ADAPTIVE_MIN_SAMPLES)
        Zc = self.Z - m[None, :]
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0) * (self.lvl[:, None] == self.lvl[None, :])
        G.fill_diagonal_(0.0)
        whole = V + torch.diag(V.amax(1))                          # целое — и само часть своего целого
        floors = torch.unique(self.lvl)
        fi = torch.searchsorted(floors, self.lvl)
        geo = dict(live=live, live_n=cnt.clamp_min(1.0), Zc=Zc, G=G, V=V, whole=whole, whole_n=whole.sum(0).clamp_min(1.0),
                   fi=fi, mine=fi[None, :] == torch.arange(floors.numel(), device=fi.device)[:, None])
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
        соревнуются за подачу внутри своего этажа, каждый против сильнейшего соперника, — ПРОЖЕКТОР внимания (конкуренция за
        ограниченный ресурс — Desimone & Duncan 1995; воспламенение одного содержания — Dehaene et al. 2003); этажи не
        соперничают: предложение живёт петлёй со своими словами, дольше слова (Lerner et al. 2011; Chaudhuri et al. 2015).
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
                            device=dev), p=torch.zeros((), dtype=torch.float64, device=dev),
                            rand=torch.zeros(self.n, dtype=torch.float64, device=dev), out=None, graph=None)
        b = SimpleNamespace(H=torch.zeros_like(self.H), t=torch.zeros((), dtype=torch.float64, device=dev), out=None,
                            graph=None)

        def before(io):
            x0 = self.x.clone()
            keep = float(np.exp(-GRAIN_S / TAU_S))
            geo = self._geo
            awake = 1.0 - (geo.whole.T @ self.f) / geo.whole_n         # бодрость целого, где узел — часть
            out = x0 * ((1.0 - keep) / GRAIN_S) * awake
            floor = self.x_min * (1.0 - keep) / GRAIN_S                # J0: тяга сборки на полу слышимости по полному синапсу
            o = (self.Z.conj() @ self.H).real / self.n
            fm = (self.f * geo.live).sum() / geo.live_n                # гомеостаз популяции: средняя тянет вполовину,
            homeo = torch.where(self.f > 0, fm / (fm + self.f).clamp_min(1e-12), torch.ones_like(self.f))   # отдохнувший — вся
            pull = (((self.P.T @ out) + io.aff * floor * (1.0 - o).clamp(min=0.0)) * io.free * (1.0 - x0)
                    * (1.0 - self.dep) * homeo * awake)
            # прожектор этажа: каждый против сильнейшего соперника своего этажа (мембрана оседает за зерно)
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
            self.entered.copy_(torch.where((x >= xm) & (x0 < xm), io.t, self.entered))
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
            rise = torch.where((x > x0) & (x >= xm), J, torch.zeros_like(J))
            f = rise.argmax()
            return torch.where(rise.max() * TAU_S >= xm, f, torch.full_like(f, -1))

        a.body, b.body = before, after
        capture(a, before)
        capture(b, after, (self.H, self.u, self.entered, self.x, self.dep, self.f))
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
            Zs = self.Z[clamp.nonzero().flatten()]                # вход мира отрезка: его коды и обратные перекрытия
            Gi = torch.linalg.pinv((Zs.conj() @ Zs.T).real / self.n, hermitian=True)
            aff = torch.zeros_like(self.x)
            body: dict = {}
            for r, k0, k1, a in self._aff:                     # строку держит громкий из её входов
                if k0 <= self._k < k1:
                    body[r] = max(body[r], a) if r in body else a
            if body:
                aff[torch.as_tensor(list(body), device=dev)] = torch.as_tensor(list(body.values()), dtype=aff.dtype,
                                                                               device=dev)
            before.free.copy_(free)
            before.aff.copy_(aff)
            for k in range(self._k, k_next):
                t_k = (k + 1) * GRAIN_S
                # флуктуация: зерно мира и сид дома задают её фазы (нарезка времени её не меняет)
                gen = torch.Generator(device=dev).manual_seed(self._seed * 1_000_003 + int(round(float(t_k) / GRAIN_S)))
                before.rand.copy_(torch.rand(self.n, generator=gen, device=dev, dtype=torch.float64))
                H = replay(before)[2]
                o = (Zs.conj() @ H).real / self.n                      # вход мира: резонанс своих узлов — единица, всех разом
                after.H.copy_(H + Zs.T @ (Gi @ (1.0 - o)).to(self.Z.dtype))
                after.t.fill_(t_k)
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

    def held_keys(self) -> list:
        """Держимое по убыванию активности."""
        rows = self._held_mask().nonzero().flatten().cpu().numpy()
        x = self.x.cpu().numpy()
        return [self._key_at[r] for r in rows[np.argsort(-x[rows], kind="stable")]]

    def window(self) -> list:
        """Держимое в порядке входа: [(ключ, активность)]."""
        rows = self._held_mask().nonzero().flatten().cpu().numpy()
        x, e = self.x.cpu().numpy(), self.entered.cpu().numpy()
        return [(self._key_at[r], float(x[r])) for r in rows[np.argsort(e[rows], kind="stable")]]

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

    def _level(self, key) -> int:
        """Этаж: целое — на один выше старшей части (чанк над словами, имя над своими формами: лемма над словоформой —
        Levelt, Roelofs & Meyer 1999), без частей — 0."""
        parts = self.chunk_members(key)
        return 1 + max(self._level(m) for m in parts) if parts else 0

    def wrap(self, items) -> "str | None":
        """Абстракция — один закон на всяком этаже: сказанное миром между двумя его ключами (слова предложения — на точке,
        предложения реплики — на её конце) ложится одним узлом, суперпозицией членов в порядке разворота; тот же набор
        членов (Jaccard > ½, не созвучие) — тот же узел, он углубляется; от прошлого свёрнутого на этом этаже — ребро «что
        за чем». Меньше двух членов — свёртки нет. → ключ."""
        keys, phs = [], []
        for key, ph in items:
            if str(key) not in keys:
                keys.append(str(key))
                phs.append(np.asarray(ph, dtype=float) % TWO_PI)
        if len(keys) < 2:
            return None
        lvl = 1 + max(self._level(k) for k in keys)
        mine = set(keys)
        best, best_j = None, 0.5
        for r in (self.live & (self.area == CHUNK) & (self.depth > 0)).nonzero().flatten().tolist():
            theirs = set(self.chunk_members(self._key_at[r]))
            j = len(mine & theirs) / len(mine | theirs) if theirs else 0.0
            if j > best_j:
                best, best_j = self._key_at[r], j
        if best is not None:                                      # узнан: волна и члены стабильны, глубина растёт
            ck = best
            self.depth[self._row[ck]] += _DURABLE_CHUNK_DEEPEN
        else:
            ck = f"chunk:#{self._n_chunks}"
            self._n_chunks += 1
            r = self._alloc(ck, np.angle(np.sum([np.exp(1j * p) for p in phs], axis=0)) % TWO_PI)
            for i, k in enumerate(keys):
                m = self._ensure(k, phs[i])                         # прежде записи: рост вместилища меняет тензоры
                self.C[r, m] = float(i + 1)                         # номер члена — порядок разворота
            self.depth[r] = _DURABLE_CHUNK_INIT
        prev = self._last.get(lvl)
        if prev is not None and prev != ck and prev in self._row:
            self.E[self._row[prev], self._row[ck]] += 1.0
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

    def chunk_name(self, key: str) -> "str | None":
        """Имя, заработанное чанком, или None."""
        return self._chunk_names.get(str(key))

    def unnamed_held_chunks(self) -> list:
        """Долговременные чанки в держимом без имени — кого назвать."""
        return [k for k in self.held_keys() if str(k).startswith("chunk:") and k not in self._chunk_names
                and float(self.depth[self._row[k]]) > 0.0]

    def name_gate(self, chunk_key: str, name_phases) -> "tuple[bool, float, float]":
        """Ворота имени от S2: резонанс с членами чанка (не с суперпозицией) выше бара (медиана ⊕ `OUT_OF_ORDINARY`
        MAD) по прочим стоящим узлам; контрольных меньше нормы выборки — «нет». → (принято, резонанс, бар)."""
        members = self.chunk_members(chunk_key)
        if not members:
            return False, 0.0, 0.0
        # названный подчанк — фазами имени, прочий член — своей волной
        MP = np.stack([np.asarray(self._chunk_name_ph.get(str(m), self.phases(m)), dtype=float) for m in members])
        nph = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI

        def fit(ph):                                          # `ph` — (n,) или стопка (k, n)
            ph = np.asarray(ph, dtype=float)
            if ph.ndim == 1:
                return float(np.cos(ph - MP).mean(axis=-1).mean())
            return np.concatenate([np.cos(ph[s:s + _GATE_BLOCK, None, :] - MP).mean(axis=-1).mean(axis=-1)
                                   for s in range(0, len(ph), _GATE_BLOCK)])

        res = fit(nph)
        excluded = self.concrete_members(str(chunk_key)) | set(members)
        anchored = self._anchored().cpu().numpy()
        ctrl = [r for r, k in enumerate(self._key_at) if k is not None and anchored[r] and k not in excluded]
        if len(ctrl) < ADAPTIVE_MIN_SAMPLES:
            return False, res, float("inf")
        bar = adaptive_resonance_threshold(fit(np.angle(self.Z[ctrl].cpu().numpy()) % TWO_PI), sigma_k=OUT_OF_ORDINARY,
                                           robust=True)
        return res > bar and res > 0.0, res, bar

    def name_chunk(self, key: str, name: str, name_phases) -> bool:
        """Имя чанку через `name_gate`; ключ остаётся адресом. → принято ли."""
        fits, _res, _bar = self.name_gate(key, name_phases)
        r = self._row.get(str(key))
        if fits and r is not None and float(self.depth[r]) > 0.0:
            self._chunk_names[str(key)] = name
            self._chunk_name_ph[str(key)] = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI
        return fits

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
                self._chunk_names.pop(key, None)
                self._chunk_name_ph.pop(key, None)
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
        self._stale = True
        self._sweep()
        return pruned

    def forget(self, keys) -> None:
        """Узлы ушли из мира: их рёбра уходят, ничем больше не стоящее — тоже."""
        rows = [self._row[str(k)] for k in keys if str(k) in self._row]
        for r in rows:
            self.E[r] = 0
            self.E[:, r] = 0
        self._stale = True
        self._sweep()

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
        lex = self.lex.cpu().numpy()
        key = self._key_at
        return {
            "n_units": self.n, "seed": self._seed,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "edges": [[key[i], key[j], float(E[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "assoc": [[key[i], key[j], float(A[i, j])] for i, j in np.argwhere(A > 0) if i < j and i in keep and j in keep],
            "unfold": [[key[i], key[j], float(C[i, j])] for i, j in np.argwhere(C > 0) if i in keep and j in keep],
            "basins": {key[r]: float(depth[r]) for r in rows if depth[r] > 0},
            "names": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows
                      if key[r].startswith(("имя:", "вещь:"))},
            "labels": {k: v for k, v in self._labels.items() if k in self._row and self._row[k] in keep},
            "chunk_names": dict(self._chunk_names),
            "chunk_name_ph": {k: np.asarray(v).tolist() for k, v in self._chunk_name_ph.items()},
            "counters": [int(self._n_words), int(self._n_names), int(self._n_chunks), int(self._n_things)],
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
        for k, (re, im) in d["names"].items():
            inst.lex[inst._row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64,
                                                          device=dev)
        inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
        inst._chunk_names = {str(k): str(v) for k, v in d["chunk_names"].items() if str(k) in inst._row}
        inst._chunk_name_ph = {str(k): np.asarray(v, dtype=float) for k, v in d["chunk_name_ph"].items()
                               if str(k) in inst._row}
        inst._n_words, inst._n_names, inst._n_chunks, inst._n_things = (int(x) for x in d["counters"])
        inst._last = {int(lv): str(k) for lv, k in d["last"].items()}
        inst._stale = True
        return inst
