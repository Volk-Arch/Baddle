"""Поле мысли — ядро дома: узлы (слово, имя, вещь, место, чанк) волнами `Z` (n единичных фазоров), веса «что за
чем» `E`, со-удержания `A`, разворота `C` (у чанка — номер члена, у имени — вес формы); окно (удержание, усталость,
заряд, миг входа), глубина бассейна, сумма форм имени `lex` — тензоры на устройстве. Каждый факт — в одном носителе:
поле «что за чем» не хранится, а выводится, W = Σ E_ab z_b z̄_aᵀ / n. Миг мысли — одна неветвящаяся функция
(`_moment_body`), граф устройства (`house.device`); события мира пишут в те же буферы между мигами. Адрес узла — ключ
органа; текст — метка рта, тождества не решает.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device

from house.laws import (ADAPTIVE_MIN_SAMPLES, FATIGUE_KEEP, HALF_SATURATED, MERGE_K, NIGHT_FACTOR, NIGHT_FLOOR, TWO_PI,
                             adaptive_resonance_threshold, downscaled)
from house.swallow import swallowed

#: держимое ниже этого окно забывает — и мысль от него не идёт
HOLD_FLOOR = 0.2

# предел вместилища — употребление: узнанный чанк углубляется, ночь (`rem_downscale`) спускает непрожитое
_DURABLE_CHUNK_DEEPEN = 0.5      # узнан снова → глубина += (LTP)
_DURABLE_CHUNK_INIT = 1.0        # глубина свежего чанка
_GATE_BLOCK = 256                # контрольных слов на стопку у ворот имени (память, не физика)

#: области поля — по префиксу ключа органа; прочее — своя область
_AREAS = ("слово:", "имя:", "вещь:", "место:", "chunk:")
WORD, NAME, THING, PLACE, CHUNK, OTHER = range(6)


class BeliefCore:
    def __init__(self, n_units: int = 256, gain: float = 0.1, seed: int = 42):
        self.n = int(n_units)
        self.gain = float(gain)
        self._seed = int(seed)
        from house.laws import Projector
        self._projector = Projector(self.n, self._seed)            # вход → N фаз (одна проекция на дом, по сиду)
        self._row: dict[str, int] = {}                             # адрес → строка
        self._key_at: list = []                                    # строка → адрес (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}
        self._n_words = 0
        self._n_names = 0
        self._n_chunks = 0
        self._chunk_names: dict[str, str] = {}                     # чанк → имя (пускает `name_gate`)
        self._chunk_name_ph: dict[str, np.ndarray] = {}
        self._last_chunk: "str | None" = None                     # чанк последнего предложения
        self._clock = 0.0                                          # счёт входов в окно
        self._closure_stale = True
        self._io = None                                            # запись мига (граф устройства)
        self.Z = None
        self._alloc_tensors(64)

    # ── вместилище ──
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = torch_device()
        old = self.Z
        k = 0 if old is None else old.shape[0]
        n = self.n
        new = {"Z": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "lex": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "area": torch.full((cap,), OTHER, dtype=torch.int64, device=dev),
               "live": torch.zeros(cap, dtype=torch.bool, device=dev)}
        for name in ("hold", "fat", "charge", "entered", "depth"):
            new[name] = torch.zeros(cap, dtype=torch.float32, device=dev)
        for name in ("E", "A", "C", "Cstar"):
            new[name] = torch.zeros((cap, cap), dtype=torch.float32, device=dev)
        if old is not None:
            for name, t in new.items():
                src = getattr(self, name)
                if t.dim() == 2 and name in ("E", "A", "C", "Cstar"):
                    t[:k, :k] = src
                else:
                    t[:k] = src
        for name, t in new.items():
            setattr(self, name, t)
        self._io = None                                            # буферы сменились — запись мига заново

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
        for name in ("Z", "lex"):
            getattr(self, name)[ix] = 0
        for name in ("hold", "fat", "charge", "entered", "depth"):
            getattr(self, name)[ix] = 0
        for name in ("E", "A", "C", "Cstar"):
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
        self._closure_stale = True

    def _set_wave(self, r: int, phases) -> None:
        torch, dev = torch_device()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        self.Z[r] = torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def _z(self, phases):
        """Фазы → единичные фазоры на устройстве."""
        torch, dev = torch_device()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        return torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def _project(self, embedding) -> np.ndarray:
        """Вход → N фаз (проектор по сиду: переживает рестарт без сохранения)."""
        return self._projector.project(embedding)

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
        """Стоит сам, не окном: ребро, со-удержание, бассейн или член долговременного разворота."""
        held_by = (self.C * (self.depth > 0)[:, None]).sum(0) > 0
        return ((self.E.sum(0) + self.E.sum(1) + self.A.sum(1)) > 0) | (self.depth > 0) | held_by

    def standing(self, key) -> "np.ndarray | None":
        """Волна узла, стоящего сам (`_anchored`); иначе None."""
        r = self._row.get(str(key))
        if r is None or not bool(self._anchored()[r]):
            return None
        return self.phases(key)

    def _sweep(self) -> None:
        """Отпущенное окном и ничем не стоящее уходит."""
        gone = (self.live & (self.hold <= 0) & ~self._anchored()).nonzero().flatten().tolist()
        self._release(gone)

    def _closure(self):
        """Cstar[c, m]: `m` под `c` на любой глубине разворота."""
        if self._closure_stale:
            M = (self.C > 0).float()
            S = M.clone()
            for _ in range(8):                                     # этажей разворота немного
                nxt = ((S + S @ M) > 0).float()
                if bool((nxt == S).all()):
                    break
                S = nxt
            self.Cstar.copy_(S)
            self._closure_stale = False
        return self.Cstar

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

    # ── имя — лексема: формы, собранные миром ──
    def lexeme_read(self, phases, sigma_k: float) -> tuple:
        """Имя волны: Re(S̄·z) / Σ|S| по сумме форм (основа весит, окончание нет), выступающее из прочих на `sigma_k`
        (медиана ⊕ MAD); имён меньше нормы выборки — «не знаю». → (имя | None, перекрытие)."""
        rows = (self.live & (self.area == NAME)).nonzero().flatten()
        if rows.numel() < 1 + ADAPTIVE_MIN_SAMPLES:
            return None, 0.0
        S = self.lex[rows]
        sc = ((S.conj() @ self._z(phases)).real / S.abs().sum(1).clamp_min(1e-12)).cpu().numpy()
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
        self._closure_stale = True
        return str(lex)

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

    def plant_assoc(self, a_phases, b_phases, weight: float = 1.0, durable: "tuple[str, str] | None" = None) -> None:
        """Со-удержание a↔b (звезда слова) по ключам `durable`; закон — как у ребра."""
        if durable is None:
            return
        a = self._ensure(str(durable[0]), a_phases)
        b = self._ensure(str(durable[1]), b_phases)
        self.A[a, b] += float(weight)
        self.A[b, a] += float(weight)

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
    def _awake(self):
        """Бодрость ∈ [HALF_SATURATED, 1] — подавление повтора."""
        f = self.fat
        return HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - f / (f.max() + 1e-12))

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
                  keys=None, backward: bool = False, adapt: bool = False, own: bool = False) -> tuple:
        """Единственное чтение «что за чем»: шаг от `x_from`, выбор в популяции по проекции × бодрость × специфичность;
        `start` и чанк без ребра — не преемники; `adapt` — победитель устаёт. → (ключ | None, проекция)."""
        r = self._row.get(str(start)) if start is not None else None
        if not self._row or r is None:
            return None, 0.0
        v = self._carry(self._z(x_from), backward)
        o = self._overlaps(v) * self._awake() * self._spec(r, backward, own)
        m = self._mask(kind, not_kind, keys)
        m &= ~((self.area == CHUNK) & ((self.E.sum(0) + self.E.sum(1)) <= 0))
        m[r] = False
        o = o.masked_fill(~m, float("-inf"))
        i = int(o.argmax())
        val = float(o[i])
        if not np.isfinite(val) or val <= 0.0:                    # шага нет
            return None, 0.0
        if adapt:
            self.fat.mul_(FATIGUE_KEEP)
            self.fat[i] += 1.0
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

    def next_of(self, key, backward: bool = False, adapt: bool = True) -> tuple:
        """Шаг от узла в своей популяции (чанк среди чанков, прочее среди прочих). → (ключ | None, проекция)."""
        xi = self.phases(key)
        if xi is None:
            return None, 0.0
        if str(key).startswith("chunk:"):
            return self.step_from(xi, str(key), kind="chunk:", backward=backward, adapt=adapt)
        return self.step_from(xi, str(key), not_kind="chunk:", backward=backward, adapt=adapt)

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

    # ── окно ──
    def held_keys(self) -> list:
        """Держимое окна по убыванию удержания."""
        h = self.hold.cpu().numpy()
        rows = np.flatnonzero(h > 0)
        return [self._key_at[r] for r in rows[np.argsort(-h[rows], kind="stable")]]

    def window(self) -> list:
        """Держимое в порядке входа: [(ключ, удержание)]."""
        h = self.hold.cpu().numpy()
        e = self.entered.cpu().numpy()
        rows = np.flatnonzero(h > 0)
        return [(self._key_at[r], float(h[r])) for r in rows[np.argsort(e[rows], kind="stable")]]

    def _hold_row(self, r: int, w: float) -> None:
        """Удержание до `w`; вошедшее заново получает миг входа."""
        if float(self.hold[r]) <= 0.0:
            self._clock += 1.0
            self.entered[r] = self._clock
        self.hold[r] = max(float(self.hold[r]), float(w))

    def touch(self, key: str) -> bool:
        """Продолжение перцепта: удержание до полного, без входа; False — узла в окне нет."""
        r = self._row.get(str(key))
        if r is None or float(self.hold[r]) <= 0.0:
            return False
        self.hold[r] = 1.0
        return True

    def accrete_window(self, items, fray: float = 1.0, decay: float = 0.85, drop: float = HOLD_FLOOR,
                       capacity: int = 7, chunk_min: int = 3, charge: float = 0.0) -> None:
        """Рабочая память копит портрет: держимое × decay^(fray · доля нового), ниже `drop` — забыто; избыток сверх
        `capacity` — в чанк (широта — абстракцией, не отбрасыванием); волна узла — та, с которой вошёл; `charge`
        заряжает портрет в меру удержания. `items` — (ключ, фазы[, удержание])."""
        if not items:
            return
        rows = []
        for it in items:
            key = str(it[0])
            r = self._row.get(key)
            rows.append(r if r is not None else self._alloc(key, it[1]))
        new = sum(1 for r in rows if float(self.hold[r]) <= 0.0)
        f = max(0.0, float(fray)) * new / len(items)
        if f > 0.0:
            self.hold.mul_(float(decay) ** f)
        for it, r in zip(items, rows):
            self._set_wave(r, it[1])
            self._hold_row(r, float(it[2]) if len(it) > 2 else 1.0)   # энергия переносится по ребру, не создаётся им
        self.hold.masked_fill_((self.hold > 0) & (self.hold < float(drop)), 0.0)
        if float(charge) > 0.0:
            self.charge.add_(float(charge) * self.hold)
        self._chunk_aged(capacity, chunk_min)
        self._sweep()

    def _held(self) -> dict:
        """{ключ: удержание} окна."""
        h = self.hold.cpu().numpy()
        return {self._key_at[r]: float(h[r]) for r in np.flatnonzero(h > 0)}

    def _drop(self, key: str) -> None:
        r = self._row.get(str(key))
        if r is not None:
            self.hold[r] = 0.0

    # ── чанки ──
    def chunk_members(self, key) -> list:
        """Один уровень разворота по возрастанию `C` (у чанка — порядок предложения); пусто для конкретного."""
        r = self._row.get(str(key))
        if r is None:
            return []
        w = self.C[r].cpu().numpy()
        rows = np.flatnonzero(w > 0)
        return [self._key_at[i] for i in rows[np.argsort(w[rows], kind="stable")]]

    def concrete_members(self, key, _seen=None) -> set:
        """Конкретные ключи под чанком на любой глубине; конкретный отдаёт себя."""
        _seen = set() if _seen is None else _seen
        k = str(key)
        if k in _seen:
            return set()
        _seen.add(k)
        members = self.chunk_members(k) if k.startswith(("chunk:", "имя:")) else []
        if not members:
            return {k}
        out: set = set()
        for m in members:
            out |= self.concrete_members(m, _seen)
        return out

    def _chunk_aged(self, capacity: int, chunk_min: int) -> None:
        """Избыток окна сверх `capacity` — в чанк; отбор — само со-удержание (пережившее остывание вместе)."""
        if chunk_min <= 0:
            return
        assoc = bool((self.A > 0).any())
        for _ in range(self.n):
            held = self._held()
            concretes = sorted(((w, k) for k, w in held.items()), reverse=True)
            if len(concretes) <= capacity:
                return
            aged = [k for _, k in concretes[capacity:]]
            if len(aged) < chunk_min:
                return
            if len(aged) == 1 and str(aged[0]).startswith("chunk:"):
                return                                           # чанк из одного чанка ничего не абстрагирует
            if assoc:
                # чужой чанк входит, лишь если его члены рядом с новыми словами
                held_chunks = [k for k in held if str(k).startswith("chunk:")]
                aged_c = [k for k in aged if not str(k).startswith("chunk:")]
                covered_all: set = set()
                for ck in held_chunks:
                    mem = self.concrete_members(ck)
                    again = [k for k in aged_c if k in mem]
                    if again and len(again) >= 0.5 * len(mem):
                        # повтор держит чанк, члены отпускаются без углубления
                        self.hold[self._row[ck]] = max(held[ck], max(held[k] for k in again))
                    covered_all |= set(again)
                if covered_all:
                    for k in sorted(covered_all):
                        self._drop(k)
                    continue
                fresh_c = [k for k in aged if not str(k).startswith("chunk:")]
                # хаб стоит рядом со всем: связь — только между не-хабами
                cl = {k: self.clustering(k) for k in fresh_c}
                bar = float(np.mean(list(cl.values()))) if cl else 1.0
                fresh_nh = [k for k in fresh_c if cl[k] >= bar]
                kept = []
                for k in aged:
                    if str(k).startswith("chunk:"):
                        members = [m for m in self.concrete_members(k) if self.clustering(m) >= bar]
                        if not any(self._assoc_between(m, c) for m in members for c in fresh_nh):
                            continue
                    kept.append(k)
                aged = kept
                if len(fresh_c) < chunk_min:
                    return
            # покрытое чанком хвоста отпускается
            covered: set = set()
            for k in aged:
                if str(k).startswith("chunk:"):
                    covered |= self.concrete_members(k)
            redundant = [k for k in aged if not str(k).startswith("chunk:") and k in covered]
            if redundant:
                for k in redundant:
                    self._drop(k)
                continue
            self._lay_chunk(aged, [self.phases(k) for k in aged])

    def _assoc_between(self, a, b) -> bool:
        ra, rb = self._row.get(str(a)), self._row.get(str(b))
        return ra is not None and rb is not None and float(self.A[ra, rb]) > 0.0

    def _lay_chunk(self, mkeys, phs) -> str:
        """Чанк-суперпозиция в окно весом сильнейшего члена. Тождество — Jaccard конкретных членов > 0.5, не созвучие;
        узнанный углубляется. → ключ чанка."""
        held = self._held()
        chunk_w = max(held.get(str(k), 0.0) for k in mkeys)
        mine: set = set()
        for k in mkeys:
            mine |= self.concrete_members(k)
        for k in mkeys:
            self._drop(k)
        best, best_res = None, 0.5
        for r in (self.live & (self.area == CHUNK) & (self.depth > 0)).nonzero().flatten().tolist():
            theirs = {m for m in self.chunk_members(self._key_at[r]) if not str(m).startswith("chunk:")}
            if not theirs or not mine:
                continue
            j = len(mine & theirs) / len(mine | theirs)
            if j > best_res:
                best, best_res = self._key_at[r], j
        if best is not None:
            # волна и члены узнанного стабильны (иначе копится вложенность)
            r = self._row[best]
            self.depth[r] += _DURABLE_CHUNK_DEEPEN
            self._hold_row(r, chunk_w)
            return best
        composite = np.sum([np.exp(1j * np.asarray(p, dtype=float)) for p in phs], axis=0)
        ck = f"chunk:#{self._n_chunks}"
        self._n_chunks += 1
        r = self._alloc(ck, np.angle(composite) % TWO_PI)
        for i, k in enumerate(mkeys):
            m = self._row.get(str(k))
            if m is None:
                m = self._alloc(str(k), phs[i])
            self.C[r, m] = float(i + 1)                           # номер члена — порядок разворота
        self.depth[r] = _DURABLE_CHUNK_INIT
        self._hold_row(r, chunk_w)
        self._closure_stale = True
        return ck

    def close_sentence(self, items) -> "str | None":
        """Точка кладёт предложение чанком (≥ 2 слов); от прошлого чанка — ребро «что за чем» тем же законом, что меж
        словами (`chunk_chain`)."""
        keys, phs = [], []
        for key, ph in items:
            key = str(key)
            if key in keys:
                continue
            keys.append(key)
            phs.append(np.asarray(ph, dtype=float) % TWO_PI)
        if len(keys) < 2:
            return None
        ck = self._lay_chunk(keys, phs)
        for key in keys:                                         # внутренность остаётся горячей
            self._hold_row(self._row[key], 1.0)
        prev = self._last_chunk
        if prev is not None and prev != ck and prev in self._row:
            self.E[self._row[prev], self._row[ck]] += 1.0
        self._last_chunk = ck
        return ck

    def chunk_chain(self, depth: int = 24) -> list:
        """Цепь предложений в порядке разговора; усталость — только внутри чтения (обход обеих ветвей повтора)."""
        saved = self.fat.clone()
        self.fat.zero_()
        cur, out = self._last_chunk, []
        while cur is not None and cur in self._row and len(out) < int(depth):
            out.append(cur)
            cur, _ = self.next_of(cur, backward=True, adapt=True)
        self.fat.copy_(saved)
        seen: set = set()
        chain = []
        for c in reversed(out):
            if c not in seen:
                seen.add(c)
                chain.append(c)
        return chain

    def depth_of(self, key) -> float:
        """Вес долговременного бассейна; 0 для прочих."""
        r = self._row.get(str(key))
        return 0.0 if r is None else float(self.depth[r])

    def chunk_name(self, key: str) -> "str | None":
        """Имя, заработанное чанком, или None."""
        return self._chunk_names.get(str(key))

    def unnamed_held_chunks(self) -> list:
        """Долговременные чанки в окне без имени — кого назвать."""
        held = set(self.held_keys())
        return [k for k in held if str(k).startswith("chunk:") and k not in self._chunk_names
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

        from house.laws import OUT_OF_ORDINARY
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

    # ── миг мысли ──
    def _moment_body(self, io):
        """Миг без ветвлений («шага нет» — множитель ноль): вбок или по ярусу — решает бодрость (проекция и перекрытие —
        разные единицы); в тупике — выброс рядом с держимым (глубокое первым). Энергия = удержание курсора × decay /
        (1 + давление сна). → [строка | −1, энергия, забыто ли что-то]."""
        import torch
        args = io.args
        cur = args[0].long()
        open_ = args[1] > 0
        decay = args[2].float()
        pressure = args[3].float()
        cap = self.Z.shape[0]
        ar = io.ar
        valid = open_ & (cur >= 0)
        c = cur.clamp(min=0)
        at = lambda t, i: t.index_select(0, i.view(1)).squeeze(0)   # индекс на устройстве — без остановки хоста
        h = torch.where(valid, at(self.hold, c), torch.zeros_like(self.hold[0]))
        go = h >= HOLD_FLOOR
        awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - self.fat / (self.fat.max() + 1e-12))
        z = at(self.Z, c)
        area_c = at(self.area, c)
        is_cont = (area_c == CHUNK) | (area_c == NAME)
        in_w, out_w = self.E.sum(0), self.E.sum(1)
        neg = torch.full((cap,), float("-inf"), device=self.Z.device)
        # вбок — по полю «что за чем»
        cz = self.Z.conj() @ z
        u = self.E.T @ cz.real + 1j * (self.E.T @ cz.imag)
        v = (self.Z.T @ u.to(self.Z.dtype)) / self.n
        proj = (self.Z.conj() @ v).real / self.n
        spec = torch.where(in_w > 0, at(self.E, c) / in_w.clamp_min(1e-12), torch.zeros_like(in_w))
        pop = torch.where(area_c == CHUNK, self.area == CHUNK, self.area != CHUNK)
        m_lat = self.live & pop & ~((self.area == CHUNK) & ((in_w + out_w) <= 0)) & (ar != c)
        s_lat = torch.where(m_lat, proj * awake * spec, neg)
        lat = s_lat.argmax()
        lat_ok = at(s_lat, lat) > 0
        # вниз — среди членов; вверх — среди контейнеров на любой глубине
        ov = (self.Z.conj() @ z).real / self.n * awake
        m_ver = self.live & torch.where(is_cont, at(self.C, c) > 0, at(self.Cstar.T, c) > 0)
        s_ver = torch.where(m_ver, ov, neg)
        ver = s_ver.argmax()
        ver_ok = at(s_ver, ver) > 0
        take_lat = lat_ok & (~ver_ok | (at(awake, lat) >= at(awake, ver)))
        take_ver = ~take_lat & ver_ok
        # в тупике — что лежит рядом с держимым
        kinds = (self.area == WORD) | (self.area == NAME) | (self.area == CHUNK)
        held_k = self.live & (self.hold > 0) & kinds
        cue_sum = (self.Z * held_k[:, None]).sum(0)
        cue = cue_sum / cue_sum.abs().clamp_min(1e-12)
        o = (self.Z.conj() @ cue).real / self.n
        keep = self.live & ~held_k
        cnt = keep.sum()
        ok_v = torch.where(keep, o, torch.full_like(o, float("nan")))
        med = torch.nanmedian(ok_v)
        mad = torch.nanmedian((ok_v - med).abs())
        bar = torch.where(cnt >= ADAPTIVE_MIN_SAMPLES, med + mad, torch.zeros_like(med))
        rank = torch.where(keep & (o >= bar), o * (1.0 + torch.log1p(self.depth)), neg)
        top_v, top_i = torch.topk(rank, 5)
        elig = torch.isfinite(top_v) & kinds[top_i]
        pick = torch.argmax(elig.float() * torch.arange(5, 0, -1, device=self.Z.device, dtype=torch.float32))
        rem = at(top_i, pick)
        rem_ok = elig.any() & held_k.any()
        minus = torch.full_like(cur, -1)
        nxt = torch.where(go & take_lat, lat, torch.where(go & take_ver, ver, torch.where(go & rem_ok, rem, minus)))
        stepped = nxt >= 0
        hit = (ar == nxt) & stepped
        # пройденный устаёт, всякая усталость отдыхает
        self.fat.mul_(FATIGUE_KEEP).add_(hit.float())
        energy = torch.where(stepped, h * decay / (1.0 + pressure), torch.zeros_like(h))
        # окно остывает мигом; шаг входит в окно своей энергией
        self.hold.mul_(decay)
        fresh = hit & (self.hold <= 0)
        self.entered.copy_(torch.where(fresh, io.clock, self.entered))
        self.hold.copy_(torch.where(hit, torch.maximum(self.hold, energy), self.hold))
        dropped = (self.hold > 0) & (self.hold < HOLD_FLOOR)
        self.hold.masked_fill_(dropped, 0.0)
        return torch.stack([nxt.float(), energy.float(), dropped.any().float()])

    def moment(self, cursor: "str | None", open_: bool, decay: float, pressure: float) -> tuple:
        """Повтор записи мига (`house.device`); без видеокарты — тот же шаг прямо. → (ключ | None, энергия)."""
        torch, dev = torch_device()
        self._closure()
        io = self._io
        if io is None:
            from house.device import capture
            cuda = dev.type == "cuda"
            io = SimpleNamespace(args=torch.zeros(4, dtype=torch.float64, device=dev),
                                 host=torch.zeros(4, dtype=torch.float64, pin_memory=cuda),
                                 clock=torch.zeros((), dtype=torch.float32, device=dev),
                                 ar=torch.arange(self.Z.shape[0], device=dev), out=None, graph=None,
                                 body=self._moment_body)
            capture(io, self._moment_body, (self.fat, self.hold, self.entered))
            self._io = io
        r = self._row.get(str(cursor)) if cursor is not None else None
        io.host.numpy()[:] = (-1 if r is None else r, 1.0 if open_ else 0.0, float(decay), float(pressure))
        io.args.copy_(io.host, non_blocking=True)
        self._clock += 1.0
        io.clock.fill_(self._clock)
        from house.device import replay
        got = replay(io).cpu().numpy()
        nxt = int(got[0])
        if got[2] > 0:
            self._sweep()
        return (self._key_at[nxt] if nxt >= 0 else None), float(got[1])

    # ── ночь ──
    def rem_downscale(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Ночь (Tononi SHY): бассейны и связи слабеют законом глубины (`downscaled`: глубокое — медленнее), заряженное
        добирает у порога, заряд тает; ниже `floor` — атрофия. → ушедшее."""
        import torch
        pruned: list = []
        fl = max(float(floor), 1e-9)
        d = self.depth.cpu().numpy().astype(float)
        q = self.charge.cpu().numpy().astype(float)
        for r in np.flatnonzero(d > 0):
            nd = float(downscaled(d[r], factor, floor))
            if q[r] > 0.0:
                nd += q[r] * fl * max(0.0, 1.0 - abs(nd - fl) / fl)   # добор пиком у порога, не «чем слабее, тем больше»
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
        self.charge.mul_(float(factor))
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
        self._closure_stale = True
        self._sweep()
        return pruned

    def forget(self, keys) -> None:
        """Узлы ушли из мира: их рёбра уходят, ничем больше не стоящее — тоже."""
        rows = [self._row[str(k)] for k in keys if str(k) in self._row]
        for r in rows:
            self.E[r] = 0
            self.E[:, r] = 0
        self._sweep()

    def mass(self) -> float:
        """Доля ядра в давлении сна: всё, что ночь спускает."""
        return float(self.E.sum() + 0.5 * self.A.sum() + self.depth.sum())

    # ── связка: только стоящее само (`_anchored`) ──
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
            "n_units": self.n, "gain": self.gain, "seed": self._seed,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "edges": [[key[i], key[j], float(E[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "assoc": [[key[i], key[j], float(A[i, j])] for i, j in np.argwhere(A > 0) if i < j and i in keep and j in keep],
            "unfold": [[key[i], key[j], float(C[i, j])] for i, j in np.argwhere(C > 0) if i in keep and j in keep],
            "basins": {key[r]: float(depth[r]) for r in rows if depth[r] > 0},
            "names": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if key[r].startswith("имя:")},
            "labels": {k: v for k, v in self._labels.items() if k in self._row and self._row[k] in keep},
            "chunk_names": dict(self._chunk_names),
            "chunk_name_ph": {k: np.asarray(v).tolist() for k, v in self._chunk_name_ph.items()},
            "counters": [int(self._n_words), int(self._n_names), int(self._n_chunks)],
            "last_chunk": self._last_chunk if self._last_chunk in self._row else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), gain=float(d["gain"]), seed=int(d["seed"]))
        try:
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
            inst._n_words, inst._n_names, inst._n_chunks = (int(x) for x in d["counters"])
            inst._last_chunk = d["last_chunk"]
            inst._closure_stale = True
        except Exception:
            swallowed()                                          # битая или старая связка → пустое ядро, учится заново
            return cls(n_units=int(d["n_units"]), gain=float(d["gain"]), seed=int(d["seed"]))
        return inst

