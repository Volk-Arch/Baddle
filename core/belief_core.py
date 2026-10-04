"""Общее ядро дома — вместилище узлов (слово, имя, место, вещь, чанк) и их связей.

Узел — член вместилища `core.belief.Belief`: строка [cos ξ; sin ξ]/√n, узнавание — ближайший член по среднему cos. В поле ВОЛНЫ,
не текст: слово — волна своего звука, узнаётся резонансом (та же волна — тот же узел, иначе новая дорожка `слово:#k`), а текст —
метка рта (`label`), тождества не решающая. ИМЯ (`имя:#k`) — лексема: суперпозиция форм, которые мир собрал при одной вещи.
«Что за чем» — стоячее поле `W_asym` из долговременных рёбер (читает `step_from`); со-удержание в предложении — звезда в
словарях (`company`, `clustering`); окно — веса удержания над узлами. Всё правится на месте: посадка меняет строку, ребро
входит дельтой ранга 1; поле и члены целиком пересобираются только при загрузке и после ночи (`_rebuild`).
"""
from __future__ import annotations

import numpy as np

from core.belief import Belief
from core.phase_memory import _ADAPTIVE_MIN_SAMPLES, adaptive_resonance_threshold
from core.primitives import downscaled
from core.suppression_posterior import HALF_SATURATED
from utils.swallow import swallowed

TWO_PI = 2 * np.pi
#: УСТАЛОСТЬ ПРОЙДЕННОГО — что остаётся от неё за миг (`Runtime.MOMENT_S`); присутствие за миг прибавляет единицу. Один закон
#:   на узлы мысли (`_tire_row`) и на акты тела (`process.wheel.Wheel`: ожидание)
FATIGUE_KEEP = 0.99

# Чанк, сложившийся снова, углубляет свой бассейн; ночь спускает непрожитое (`rem_downscale`) — единственный предел
# вместилища есть употребление.
_DURABLE_CHUNK_DEEPEN = 0.5      # узнан снова → глубина += (LTP)
_DURABLE_CHUNK_INIT = 1.0        # глубина свежего чанка
_DURABLE_REM_FACTOR = 0.7        # ночное ослабление (Tononi SHY), мягкое: углублённое днём переживает ночь
_DURABLE_REM_FLOOR = 0.6         # ниже после ослабления — атрофия (разовый день тонет, прожитое дважды держится)

_DURABLE_ACCEPT_MEMORY = 12      # сколько принятых невязок помнит бассейн; его ширина — их среднее − σ
_DURABLE_OUTLIER_K = 5.0         # строго: ошибочное слияние двух памятей не исправить, ошибочное разделение — можно
_EDGE_BLOCK = 2048               # рёбер на одно произведение при пересборке поля (память, не физика)
_GATE_BLOCK = 256                # контрольных слов на одну стопку у ворот имени (память, не физика)


class BeliefCore(Belief):
    def __init__(self, n_units: int = 256, gain: float = 0.1, seed: int = 42,
                 merge_by: str = "resonance"):
        Belief.__init__(self, 2 * int(n_units), dtype=np.float64)
        self.n = int(n_units)
        self.gain = float(gain)
        self._seed = int(seed)
        # что считать «тем же» чанком: "resonance" — тема, встреченная в другом составе, сливается и копится;
        # "identity" — словарь, где «кот» и «ток» созвучны, но это два слова
        self.merge_by = str(merge_by)
        from core.primitives import Projector
        self._projector = Projector(self.n, self._seed)            # вход → N фаз (одна проекция на дом, по сиду)
        self.phases = np.random.default_rng(seed).uniform(0, TWO_PI, self.n)
        self.W_asym = np.zeros((self.n, self.n), dtype=complex)   # стоячее поле «что за чем»: Σ w·z_to z̄_fromᵀ / n
        # члены: узел → фазы, строка вместилища и то, что читает шаг по полю, — всё по строке
        self._nodes: dict[str, np.ndarray] = {}
        self._row: dict[str, int] = {}
        self._key_at: list[str] = []
        self._k = 0
        self._V = np.zeros((0, 2 * self.n))
        self._wells = np.zeros(0, dtype=np.int64)
        self._kind = np.zeros(0, dtype=np.int32)                  # род узла — префикс ключа (`слово:`, `место:`, `chunk:` …)
        self._linked = np.zeros(0, dtype=bool)                    # у узла есть долговременная связь
        self._inw = np.zeros(0)                                   # сумма весов входящих рёбер
        self._outw = np.zeros(0)                                  # …исходящих
        self._fat = np.zeros(0)                                   # присутствие: пройденный узел устаёт, отдых его спускает
        self._kinds: dict[str, int] = {}
        # окно: удержание и фазы держимого; тронутые ключи догоняют члены на конце накопления (`_sync_window`)
        self._hold: dict[str, float] = {}
        self._hold_phases: dict[str, np.ndarray] = {}
        self._dirty: dict[str, None] = {}
        # заряд — сколько узел был активен в моменты, которые субстрат пометил значимыми: по нему ночь отличает
        # слабое, но прожитое от слабого шума
        self._charge: dict[str, float] = {}
        self._chunk_src: dict[str, list] = {}                     # чанк → [(член, фазы)] — рекурсивный «разворот»
        self._src_ver = 0                                         # растёт, когда меняется состав какого-то чанка
        self._cont: dict[str, list] = {}                          # узел → чанки над ним на любой глубине (`_containers`)
        self._cont_ver = -1
        self._last_chunk: "str | None" = None                    # чанк последнего предложения — конец цепи «что за чем»
        self._durable_chunks: dict[str, list] = {}                # чанк → [фазы, глубина, члены, ширина, принятые невязки]
        self._chunk_names: dict[str, str] = {}                    # долговременный чанк → имя (S2 предлагает, `name_gate` пускает)
        self._chunk_name_ph: dict[str, np.ndarray] = {}           # …и фазы имени (ярус выше сверяет имена с именами)
        # долговременные связи: рёбра «что за чем», со-удержание в предложении и их концы
        self._durable_edges: dict[tuple[str, str], float] = {}
        self._durable_assoc: dict[tuple[str, str], float] = {}     # (a, b), a < b
        self._assoc_nb: dict[str, set] = {}
        self._link_nodes: dict[str, np.ndarray] = {}
        self._in_tot: dict[str, float] = {}
        self._out_tot: dict[str, float] = {}
        self._succ: dict[str, dict[str, float]] = {}
        self._pred: dict[str, dict[str, float]] = {}
        # ВОЛНЫ, НЕ ТЕКСТ: адрес слова — номер дорожки, проложенной его волной; метка — чем его зовёт рот (читает только язык)
        self._labels: dict[str, str] = {}
        self._n_words = 0
        # ИМЕНА — лексемы: комплексная сумма форм, услышанных при одной вещи (амплитуда высока там, где формы согласны, — у
        #   основы), и сколько раз каждая форма легла в имя
        self._n_names = 0
        self._lex_sum: dict[str, np.ndarray] = {}
        self._lex_forms: dict[str, dict[str, float]] = {}

    def _project(self, embedding) -> np.ndarray:
        """Вход → N фаз — проектор дома (`core.primitives.Projector`, по сиду ядра; переживает рестарт без сохранения)."""
        return self._projector.project(embedding)

    # ── члены вместилища ──────────────────────────────────────────────────────
    def _kind_of(self, key: str) -> int:
        i = key.find(":")
        return self._kinds.setdefault(key[: i + 1] if i >= 0 else "", len(self._kinds))

    def _grow(self, need: int) -> None:
        cap = self._V.shape[0]
        if need <= cap:
            return
        cap = max(16, 2 * cap, need)                             # запас вдвое — учёт, не физика
        k = self._k
        V = np.zeros((cap, 2 * self.n))
        V[:k] = self._V[:k]
        self._V = V
        for name, dt in (("_kind", np.int32), ("_linked", bool), ("_inw", float), ("_outw", float), ("_fat", float)):
            a = np.zeros(cap, dtype=dt)
            a[:k] = getattr(self, name)[:k]
            setattr(self, name, a)
        self._wells = np.arange(cap, dtype=np.int64)

    def _set_member(self, key: str, phases) -> None:
        """Узел — член вместилища с этими фазами: новая строка или правка своей на месте."""
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        r = self._row.get(key)
        if r is None:
            r = self._k
            self._grow(r + 1)
            self._row[key] = r
            self._key_at.append(key)
            self._kind[r] = self._kind_of(key)
            self._linked[r] = key in self._link_nodes
            self._inw[r] = self._in_tot.get(key, 0.0)
            self._outw[r] = self._out_tot.get(key, 0.0)
            self._fat[r] = 0.0
            self._k = r + 1
        else:
            old = self._nodes[key]
            if old.shape == xi.shape and np.array_equal(old, xi):
                return
        self._nodes[key] = xi.copy()
        s = np.sqrt(self.n)
        self._V[r, : self.n] = np.cos(xi) / s
        self._V[r, self.n:] = np.sin(xi) / s
        self._buf = (self._V, self._wells, self._k)

    def _drop_member(self, key: str) -> None:
        """Узел уходит из вместилища: на его строку встаёт последняя."""
        r = self._row.pop(key, None)
        if r is None:
            return
        last = self._k - 1
        if r != last:
            moved = self._key_at[last]
            for a in (self._V, self._kind, self._linked, self._inw, self._outw, self._fat):
                a[r] = a[last]
            self._key_at[r] = moved
            self._row[moved] = r
        self._key_at.pop()
        self._k = last
        del self._nodes[key]
        self._buf = (self._V, self._wells, self._k)

    def _base_phases(self, key: str):
        """Стоячие фазы узла — долговременного чанка или конца связи; None — узел живёт только в окне."""
        e = self._durable_chunks.get(key)
        if e is not None:
            return np.asarray(e[0], dtype=float)[: self.n] % TWO_PI
        return self._link_nodes.get(key)

    def _link(self, key: str, phases: np.ndarray) -> None:
        """У узла появилась долговременная связь: он стоит в вместилище и читается сразу (держимый — со своими фазами)."""
        self._link_nodes.setdefault(key, phases.copy())
        r = self._row.get(key)
        if r is None:
            self._set_member(key, self._base_phases(key))
        else:
            self._linked[r] = True

    def _add_edge_weight(self, a: str, b: str, w: float) -> None:
        self._out_tot[a] = self._out_tot.get(a, 0.0) + w
        self._in_tot[b] = self._in_tot.get(b, 0.0) + w
        sa = self._succ.setdefault(a, {})
        sa[b] = sa.get(b, 0.0) + w
        pb = self._pred.setdefault(b, {})
        pb[a] = pb.get(a, 0.0) + w
        ra, rb = self._row.get(a), self._row.get(b)
        if ra is not None:
            self._outw[ra] = self._out_tot[a]
        if rb is not None:
            self._inw[rb] = self._in_tot[b]

    def _hold_set(self, key: str, phases: np.ndarray, w: float) -> None:
        self._hold_phases[key] = phases
        self._hold[key] = w
        self._dirty[key] = None

    def _hold_drop(self, key: str, forget: bool = False) -> None:
        self._hold.pop(key, None)
        self._hold_phases.pop(key, None)
        if forget:
            self._pop_src(key)                                    # забытый чанк теряет и разворот
        self._dirty[key] = None

    def _set_src(self, ck: str, src: list) -> None:
        old = self._chunk_src.get(ck)
        if old is None or [m for m, _ in old] != [m for m, _ in src]:
            self._src_ver += 1
        self._chunk_src[ck] = src

    def _pop_src(self, ck: str) -> None:
        if self._chunk_src.pop(ck, None) is not None:
            self._src_ver += 1

    def _containers(self) -> dict:
        """Узел → чанки, под которыми он стоит на любой глубине, — обратный разворот; пересобирается, только когда
        меняется состав какого-то чанка."""
        if self._cont_ver != self._src_ver:
            idx: dict[str, list] = {}
            for ck in self._chunk_src:
                for m in self._chunk_concrete_keys(ck):
                    idx.setdefault(m, []).append(ck)
            self._cont, self._cont_ver = idx, self._src_ver
        return self._cont

    def _sync_window(self) -> None:
        """Члены догоняют окно — только тронутые ключи: держимое стоит со своими фазами, отпущенное — со стоячими
        (долговременный чанк получает назад свой разворот) или уходит."""
        for k in self._dirty:
            ph = self._hold_phases.get(k)
            if ph is None:
                ph = self._base_phases(k)
                if k in self._durable_chunks:
                    self._set_src(k, list(self._durable_chunks[k][2]))
            if ph is None:
                self._drop_member(k)
            else:
                self._set_member(k, ph)
        self._dirty.clear()

    def _rebuild(self) -> None:
        """Стоячее поле и члены заново из долговременного — при загрузке и после ночи, не на каждом шаге."""
        n = self.n
        self._in_tot, self._out_tot, self._succ, self._pred = {}, {}, {}, {}
        for (a, b), w in self._durable_edges.items():
            self._add_edge_weight(a, b, float(w))
        self.W_asym = np.zeros((n, n), dtype=complex)
        ab = list(self._durable_edges)
        for s in range(0, len(ab), _EDGE_BLOCK):
            blk = ab[s:s + _EDGE_BLOCK]
            za = np.exp(1j * np.stack([self._base_phases(a) for a, _ in blk]))
            zb = np.exp(1j * np.stack([self._base_phases(b) for _, b in blk]))
            w = np.array([float(self._durable_edges[e]) for e in blk])
            self.W_asym += (zb * w[:, None]).T @ za.conj() / n
        np.fill_diagonal(self.W_asym, 0)
        fat = {k: float(self._fat[r]) for k, r in self._row.items()}
        self._nodes, self._row, self._key_at, self._k = {}, {}, [], 0
        for ck in self._durable_chunks:
            self._set_member(ck, self._base_phases(ck))
        for k in self._link_nodes:
            if k not in self._row:
                self._set_member(k, self._base_phases(k))
        for k, ph in self._hold_phases.items():
            self._set_member(k, ph)
        for k, r in self._row.items():
            self._fat[r] = fat.get(k, 0.0)                         # усталость узла переживает пересборку
        for ck, e in self._durable_chunks.items():
            if ck not in self._hold_phases:
                self._set_src(ck, list(e[2]))
        self._dirty.clear()
        self._buf = (self._V, self._wells, self._k)

    def _rows_where(self, kind=None, not_kind=None, keys=None) -> np.ndarray:
        """Маска строк: род `kind`, не род `not_kind`, среди `keys`."""
        k = self._k
        m = np.ones(k, dtype=bool)
        if kind is not None:
            m &= self._kind[:k] == self._kinds.get(kind, -1)
        if not_kind is not None:
            m &= self._kind[:k] != self._kinds.get(not_kind, -1)
        if keys is not None:
            sel = np.zeros(k, dtype=bool)
            sel[[self._row[x] for x in keys if x in self._row]] = True
            m &= sel
        return m

    @property
    def n_nodes(self) -> int:
        return self._k

    # ── посадка ───────────────────────────────────────────────────────────────
    def plant_node(self, key: str, phases: np.ndarray) -> None:
        """Посадить узел членом вместилища. Не держимый и не стоячий уходит на следующем накоплении окна."""
        self._set_member(str(key), phases)
        self._dirty[str(key)] = None

    # ── слово — волна: резонанс или новая дорожка ─────────────────────────────────────
    def _same_wave(self) -> float:
        """Та же волна — перекрытие, отличимое от полного лишь шумом поля: средний cos двух несвязанных узоров на n
        осцилляторах разбросан на 1/√(2n); ближе к единице, чем этот разброс, — одна волна."""
        return 1.0 - 1.0 / np.sqrt(2.0 * self.n)

    def word_at(self, phases) -> "str | None":
        """Чьей волной звучит это слово — чтение, ничего не прокладывающее: член поля слов, с которым волна совпадает до шума
        поля (`_same_wave`); иначе None."""
        if self._k == 0:
            return None
        sel = self._rows_where(kind="слово:")
        if not sel.any():
            return None
        j, o = self.nearest(self._phasor(np.asarray(phases, dtype=float)[: self.n] % TWO_PI), sel)
        return self._key_at[j] if j >= 0 and o >= self._same_wave() else None

    def hear(self, phases, label: "str | None" = None) -> str:
        """Слово-волна входит в поле слов: та же волна, что уже лежит, — тот же узел (резонанс); иначе волна прокладывает новую
        дорожку `слово:#k` и стоит членом сразу (второе такое же слово того же предложения её найдёт). Метка — что сказал рот,
        тождества не решает. → ключ-адрес."""
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        k = self.word_at(xi)
        if k is None:
            k = f"слово:#{self._n_words}"
            self._n_words += 1
            self.plant_node(k, xi)
        if label:
            self._labels[k] = str(label)
        return k

    def label(self, key) -> "str | None":
        """Чем узел зовёт рот: слово — тем, что о нём сказано; имя — своей самой частой формой; чанк — именем, если заработал;
        место и вещь слов не имеют (None). Тождества метка не решает — это голос."""
        k = str(key)
        if k.startswith("имя:"):
            forms = self._lex_forms.get(k)
            return self._labels.get(max(forms, key=forms.get)) if forms else None
        if k.startswith("chunk:"):
            return self._chunk_names.get(k)
        return self._labels.get(k)

    # ── имя — лексема: формы, собранные миром ──────────────────────────────────────────
    def lexeme_read(self, phases, sigma_k: float) -> tuple:
        """Какому имени принадлежит волна — чтение С АМПЛИТУДОЙ: перекрытие с суммой форм каждого имени, взвешенное её
        амплитудой (где формы согласны — основа — там и вес; где расходятся — окончание — веса нет). Имя — если оно выступает
        из перекрытий прочих имён на `sigma_k` (бар дома: медиана ⊕ MAD); имён меньше нормы распределения — честное «не знаю».
        → (имя | None, перекрытие)."""
        keys = list(self._lex_sum)
        if len(keys) < 1 + _ADAPTIVE_MIN_SAMPLES:
            return None, 0.0
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        S = np.stack([self._lex_sum[k] for k in keys])
        amp = np.abs(S)
        sc = (amp * np.cos(xi[None, :] - np.angle(S))).sum(axis=1) / np.maximum(amp.sum(axis=1), 1e-12)
        j = int(np.argmax(sc))
        bar = adaptive_resonance_threshold(np.delete(sc, j), sigma_k=float(sigma_k), robust=True)
        return (keys[j], float(sc[j])) if sc[j] > bar else (None, float(sc[j]))

    def lexeme_learn(self, lex, member: str, phases, weight: float = 1.0) -> str:
        """Мир кладёт форму в имя: волна формы прибавляется к сумме имени (весом удержания вещи), форма становится членом его
        разворота и стоит в поле долговременно; `lex` None — имя рождается. Имя стоит долговременным бассейном (ночь спускает
        непрожитое тем же законом, что чанки); его стоячие фазы — угол суммы, и рёбра, посаженные на прежний угол, переходят на
        новый (`_rephase`). → ключ имени."""
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        lex = None if lex is None else str(lex)
        fresh = lex is None or lex not in self._lex_sum
        if fresh:
            lex = f"имя:#{self._n_names}"
            self._n_names += 1
            self._lex_sum[lex] = np.zeros(self.n, dtype=complex)
            self._lex_forms[lex] = {}
            self._durable_chunks[lex] = [xi.copy(), _DURABLE_CHUNK_INIT - _DURABLE_CHUNK_DEEPEN, [], 0.0, []]
        old = None if fresh else self._base_phases(lex)
        self._lex_sum[lex] = self._lex_sum[lex] + float(weight) * np.exp(1j * xi)
        forms = self._lex_forms[lex]
        forms[str(member)] = forms.get(str(member), 0.0) + float(weight)
        self._link(str(member), xi)
        src = [(m, self._link_nodes[m]) for m in forms if m in self._link_nodes]
        entry = self._durable_chunks[lex]
        entry[0] = np.angle(self._lex_sum[lex]) % TWO_PI
        entry[1] += _DURABLE_CHUNK_DEEPEN
        entry[2] = src
        self._set_src(lex, src)
        if old is not None:
            self._rephase(lex, old, entry[0])
        if lex not in self._hold_phases:
            self._set_member(lex, entry[0])
        return lex

    def lexeme_of(self, key) -> "str | None":
        """Имя, в разворот которого форма уже легла (собрал мир), — то, где она весит больше; None — форма ничьей не стала."""
        k = str(key)
        best, bw = None, 0.0
        for lex in self._containers().get(k, ()):
            w = self._lex_forms.get(lex, {}).get(k, 0.0)
            if str(lex).startswith("имя:") and w > bw:
                best, bw = lex, w
        return best

    def _rephase(self, key: str, old: np.ndarray, new: np.ndarray) -> None:
        """Стоячие фазы узла сменились — его рёбра в `W_asym` переходят с прежнего узора на новый дельтой (иначе поле читало бы
        узел, которого больше нет, до первой пересборки)."""
        dz = np.exp(1j * np.asarray(new, dtype=float)) - np.exp(1j * np.asarray(old, dtype=float))
        for a, w in self._pred.get(key, {}).items():
            za = np.exp(1j * self._base_phases(a)) if a != key else None
            if za is not None:
                self.W_asym += w * np.outer(dz, za.conj()) / self.n
        for b, w in self._succ.get(key, {}).items():
            zb = np.exp(1j * self._base_phases(b)) if b != key else None
            if zb is not None:
                self.W_asym += w * np.outer(zb, dz.conj()) / self.n
        np.fill_diagonal(self.W_asym, 0)

    @staticmethod
    def _phasor(theta) -> np.ndarray:
        """Фазы → единичный вектор вместилища [cos θ; sin θ]/√n: скалярное произведение двух таких = средний cos разности."""
        t = np.asarray(theta, dtype=float)
        return np.concatenate([np.cos(t), np.sin(t)]) / np.sqrt(t.size)

    @staticmethod
    def _phasor_c(v) -> np.ndarray:
        """Комплексный вектор → тот же единичный формат ([Re v; Im v]/√n): Re(z̄_k · v) = [cos ξ_k; sin ξ_k]·[Re v; Im v]."""
        v = np.asarray(v)
        return np.concatenate([np.real(v), np.imag(v)]) / np.sqrt(v.size)

    def plant_edge(self, from_phases: np.ndarray, to_phases: np.ndarray, weight: float = 1.0,
                   durable: "tuple[str, str] | None" = None) -> None:
        """Ребро from→to («что за чем») — долговременное, по ключам `durable=(from, to)`: повтор пары углубляет его, ночь
        спускает. Входит в `W_asym` дельтой ранга 1 на стоячих фазах концов; концы становятся членами. Без `durable`
        ничего не пишется."""
        if durable is None:
            return
        a, b, w = str(durable[0]), str(durable[1]), float(weight)
        self._link(a, np.asarray(from_phases, dtype=float)[: self.n] % TWO_PI)
        self._link(b, np.asarray(to_phases, dtype=float)[: self.n] % TWO_PI)
        self._durable_edges[(a, b)] = self._durable_edges.get((a, b), 0.0) + w
        self._add_edge_weight(a, b, w)
        za, zb = np.exp(1j * self._base_phases(a)), np.exp(1j * self._base_phases(b))
        self.W_asym += w * np.outer(zb, za.conj()) / self.n
        np.fill_diagonal(self.W_asym, 0)

    def plant_assoc(self, a_phases: np.ndarray, b_phases: np.ndarray, weight: float = 1.0,
                    durable: "tuple[str, str] | None" = None) -> None:
        """Со-удержание a↔b — звезда слова: слова одного предложения знают друг друга весами пар; `company` читает её
        по весам, `clustering` выдаёт хаб по топологии. Долговременно, по ключам `durable=(a, b)`: повтор углубляет, ночь
        спускает тем же законом, что рёбра. Без `durable` ничего не пишется."""
        if durable is None:
            return
        xa = np.asarray(a_phases, dtype=float)[: self.n] % TWO_PI
        xb = np.asarray(b_phases, dtype=float)[: self.n] % TWO_PI
        ka, kb = str(durable[0]), str(durable[1])
        if kb < ka:
            ka, kb, xa, xb = kb, ka, xb, xa
        self._link(ka, xa)
        self._link(kb, xb)
        self._durable_assoc[(ka, kb)] = self._durable_assoc.get((ka, kb), 0.0) + float(weight)
        self._assoc_nb.setdefault(ka, set()).add(kb)
        self._assoc_nb.setdefault(kb, set()).add(ka)

    def _assoc_between(self, a, b) -> bool:
        a, b = str(a), str(b)
        return ((a, b) if a < b else (b, a)) in self._durable_assoc

    def company(self, key, top_k: int = 6) -> list:
        """С кем узел держался вместе — его звезда по весам со-удержания. [(ключ, вес)] по убыванию."""
        k = str(key)
        out = [(nb, float(self._durable_assoc[(k, nb) if k < nb else (nb, k)])) for nb in self._assoc_nb.get(k, ())]
        out.sort(key=lambda t: (-t[1], t[0]))
        return out[:top_k]

    def clustering(self, key, among=None) -> float:
        """Доля связанных пар среди соседей узла по со-удержанию (в `among`, если дано); 1 при менее чем двух.
        Служебное слово стоит в каждом предложении, и его соседи друг с другом не встречаются (низкая); содержательное
        живёт в своей звезде (высокая) — хаб выдаёт себя топологией, без списка стоп-слов."""
        k = str(key)
        nb = self._assoc_nb.get(k, set())
        ns = nb if among is None else (nb & set(among))
        n = len(ns)
        if n < 2:
            return 1.0
        # связанные пары среди соседей — пересечения их звёзд с соседями: пара видна с обоих концов, петля узла — не пара
        linked = sum(len(ns & self._assoc_nb[a]) - (a in self._assoc_nb[a]) for a in ns) // 2
        return linked / (n * (n - 1) // 2)

    # ── усталость узлов ───────────────────────────────────────────────────────
    def _awake(self) -> np.ndarray:
        """Бодрость узла ∈ [HALF_SATURATED, 1] — подавление повтора: самый уставший тянет вполовину, нетронутый целиком."""
        f = self._fat[: self._k]
        if not f.size:
            return f
        return HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - f / (f.max() + 1e-12))

    def _tire_row(self, r: int) -> None:
        self._fat[: self._k] *= FATIGUE_KEEP
        self._fat[r] += 1.0

    def tire(self, key) -> None:
        """Шаг сделан — пройденный узел устаёт (присутствие утомляет; чтение без шага — нет)."""
        r = self._row.get(str(key))
        if r is not None:
            self._tire_row(r)

    def rest(self) -> None:
        """Шага нет — усталость спадает тем же законом (×`FATIGUE_KEEP`)."""
        self._fat[: self._k] *= FATIGUE_KEEP

    def freshness(self, key) -> float:
        """Бодрость узла — та же, что входит в чтение; 1 для узла вне вместилища."""
        r = self._row.get(str(key))
        if r is None:
            return 1.0
        f = self._fat[: self._k]
        return float(HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - f[r] / (f.max() + 1e-12)))

    # ── чтение ────────────────────────────────────────────────────────────────
    def _nearest(self, theta: np.ndarray, among=None) -> tuple[str | None, float]:
        """Плотное чтение: ближайший узел по среднему cos(θ − ξ) → (ключ | None, перекрытие). `among` — читать среди
        одной популяции (чанк не прочесть там, где рядом посажены его члены: их суперпозиция ближе к членам)."""
        if self._k == 0:
            return None, -1.0
        sel = None
        if among is not None:
            sel = self._rows_where(keys=among)
            if not sel.any():
                return None, -1.0
        j, o = self.nearest(self._phasor(theta), sel)
        return (self._key_at[j], o) if j >= 0 else (None, -1.0)

    def recognize(self, phases: np.ndarray) -> tuple[str | None, float]:
        """Узнавание = плотное чтение вместилища: ближайший узел к `phases` и перекрытие (средний cos)."""
        return self._nearest(np.asarray(phases, dtype=float) % TWO_PI)

    def _spec(self, start, backward: bool, own: bool = False) -> np.ndarray:
        """Ребро несёт информацию, а не вес: вперёд — доля входящего веса узла, пришедшая из `start`; назад — доля
        исходящего, ведущая в `start`. Хаб делится на свою звезду. Узел без ребра от `start` — 0, и узел без единой
        связи — тоже 0: «что за чем» есть свойство рёбер, не созвучия кодов (узел без рёбер со специфичностью 1
        давал мысли под ездой пинг-понг между взглядами по случайному отклику поля — 205 шагов за круг, 0 без него).
        `own` — доля собственного веса `start`: так читается ИМЯ, P(слово | вещь) — из того, как эту вещь называли, каким
        словом. У мысли хаб делится; имя не делят ни речь, где слово звучит (каждое предложение со словом растит его
        входящий вес), ни вторая вещь того же слова — «дом» для двух домов остаётся именем каждого."""
        k = self._k
        spec = np.zeros(k)
        if start is None:
            return spec
        s = str(start)
        tot = (self._outw if backward else self._inw)[:k]
        mine = (self._in_tot if backward else self._out_tot).get(s, 0.0)
        for key, w in (self._pred if backward else self._succ).get(s, {}).items():
            r = self._row.get(key)
            t = mine if own else (tot[r] if r is not None else 0.0)
            if r is not None and t > 0.0:
                spec[r] = w / t
        return spec

    def step_from(self, x_from, start: "str | None", kind: "str | None" = None, not_kind: "str | None" = None,
                  keys=None, backward: bool = False, adapt: bool = False, own: bool = False) -> tuple:
        """Один направленный шаг по `W_asym` от узора `x_from` и чтение среди популяции — рода `kind`, не рода
        `not_kind`, среди `keys`: единственное чтение «что за чем» в доме (слово → слово, чанк → чанк, причина и
        следствие, место → место, вещь ↔ слово). Проекция Re(z_k† W z)/n × бодрость × специфичность ребра; сам `start` и
        чанк без ребра порядка — не преемники. `adapt` — победитель устаёт (шаг мысли); `own` — специфичность долей
        собственного веса `start` (имя, `_spec`). → (ключ | None, проекция)."""
        k = self._k
        if k == 0:
            return None, 0.0
        z = np.exp(1j * (np.asarray(x_from, dtype=float)[: self.n] % TWO_PI))
        v = (self.W_asym.conj().T if backward else self.W_asym) @ z
        o = self.sims(self._phasor_c(v)) * self._awake() * self._spec(start, backward, own)
        m = self._rows_where(kind, not_kind, keys)
        m &= ~((self._kind[:k] == self._kinds.get("chunk:", -1)) & ~self._linked[:k])
        r = self._row.get(str(start)) if start is not None else None
        if r is not None:
            m[r] = False
        o = np.where(m, o, -np.inf)
        i = int(np.argmax(o))
        if not np.isfinite(o[i]) or o[i] <= 0.0:                 # ни одно ребро не несёт ничего — шага нет
            return None, 0.0
        if adapt:
            self._tire_row(i)
        return self._key_at[i], float(o[i])

    def _predicted_next(self, from_phases: np.ndarray, backward: bool = False) -> tuple[np.ndarray, str | None, float]:
        """Следующий узел (вперёд — следствие, назад — причина): где вход (плотное чтение), затем шаг по `W_asym` (назад —
        `W_asymᵀ`). Читается только направленная часть — фазовый двойник без ребра причинный ответ не перехватит.
        → (фазы, ключ, проекция): фазы прочитанного узла или сырая проекция с ключом None и нулём — пробел."""
        raw = np.asarray(from_phases, dtype=float) % TWO_PI
        start, _ov0 = self._nearest(raw)
        v = (self.W_asym.conj().T if backward else self.W_asym) @ np.exp(1j * raw)
        pred = np.angle(v) % TWO_PI
        k, ov = self.step_from(raw, start, not_kind="chunk:", backward=backward)   # у чанка своих рёбер слов нет
        if k is None:
            return pred, None, 0.0
        return self._nodes[k] % TWO_PI, k, ov

    def next_of(self, key, backward: bool = False, adapt: bool = True) -> tuple:
        """Что обычно следует за известным узлом (`backward` — что ему предшествует): шаг от его собственных фаз среди
        своей популяции — слово среди слов, чанк среди чанков. `adapt` — шаг мысли утомляет победителя; чтение (тема) —
        нет. → (ключ | None, проекция)."""
        xi = self._nodes.get(str(key))
        if xi is None:
            return None, 0.0
        if str(key).startswith("chunk:"):
            return self.step_from(xi, str(key), kind="chunk:", backward=backward, adapt=adapt)
        return self.step_from(xi, str(key), not_kind="chunk:", backward=backward, adapt=adapt)

    def causal_completion(self, phases: np.ndarray, bar: float = 0.5) -> dict:
        """Причина (назад по рёбрам) и следствие (вперёд) высказывания → {'here', 'cause': (ключ, перекрытие) | None,
        'effect': … | None, 'cause_ov', 'effect_ov'}. Пустая сторона — зерно вопроса: нет причины → «почему?», нет
        следствия → «к чему?». `bar` постоянный: одно перекрытие против одного достигнутого аттрактора."""
        here, _ = self.recognize(phases)
        fwd_theta, fwd_key, fwd_ov = self._predicted_next(phases, backward=False)
        bwd_theta, bwd_key, bwd_ov = self._predicted_next(phases, backward=True)
        effect = (fwd_key, fwd_ov) if (fwd_key != here and fwd_ov > bar) else None
        cause = (bwd_key, bwd_ov) if (bwd_key != here and bwd_ov > bar) else None
        # сырые перекрытия тоже: резкость пробела — контраст известной стороны и пустой
        return {"here": here, "cause": cause, "effect": effect,
                "cause_ov": float(bwd_ov), "effect_ov": float(fwd_ov)}

    def predict(self, phases: np.ndarray) -> tuple[str | None, float]:
        """Узел, к которому ведут рёбра отсюда (`_predicted_next`)."""
        _theta, k, o = self._predicted_next(phases)
        return k, o

    def surprise(self, from_phases: np.ndarray, actual_to_phases: np.ndarray) -> float:
        """Причинная ошибка ∈ [0, 1]: предсказанное от `from_phases` против того, что последовало."""
        predicted, _, _ = self._predicted_next(from_phases)
        actual = np.asarray(actual_to_phases, dtype=float) % TWO_PI
        return float((1.0 - np.cos(actual - predicted).mean()) / 2.0)

    # ── сложение — суперпозиция (A и B разом) и связывание FHRR (A⊛B, новый узел) ──
    def superpose(self, keys, weights=None):
        """Суперпозиция Σ wₖ·e^{iξₖ} → (фазы, амплитуда); амплитуда ≈ 0, где узлы гасят друг друга. Неизвестные
        ключи пропускаются."""
        keys = list(keys)
        if weights is None:
            weights = [1.0] * len(keys)
        got = [(self._nodes[k], float(w)) for k, w in zip(keys, weights) if k in self._nodes]
        composite = np.zeros(self.n, dtype=complex)
        if got:
            composite += (np.array([w for _, w in got])[:, None] * np.exp(1j * np.stack([x for x, _ in got]))).sum(axis=0)
        return np.angle(composite) % TWO_PI, np.abs(composite)

    def bind(self, key_a, key_b):
        """Связывание FHRR (Plate): ξ_C = (ξ_A + ξ_B) mod 2π — новый узел, ни на кого не похожий и точно обратимый
        (`unbind`). None без ключа."""
        za, zb = self._nodes.get(key_a), self._nodes.get(key_b)
        if za is None or zb is None:
            return None
        return (za + zb) % TWO_PI

    def unbind(self, bound_phases, key_b):
        """A из C = A⊛B: ξ_A = (ξ_C − ξ_B) mod 2π. None без ключа."""
        zb = self._nodes.get(key_b)
        if zb is None:
            return None
        return (np.asarray(bound_phases, dtype=float) - zb) % TWO_PI

    def decode(self, phases, bar: float = 0.25):
        """Какие узлы несёт фазовое поле — перекрытие выше `bar`. → {ключ: перекрытие} по убыванию."""
        if self._k == 0:
            return {}
        o = self.sims(self._phasor(phases))
        order = np.argsort(-o)
        return {self._key_at[i]: round(float(o[i]), 3) for i in order[o[order] > bar]}

    def related(self, cue, top_k: int = 5, sigma_k: float = 1.0) -> list:
        """Что рядом с `cue` — ключом (его окрестность), списком ключей (их суперпозиция: что рядом со всеми) или
        вложением (спроецированным). Родственные — выбросы над собственным распределением перекрытий (медиана + MAD),
        порядок — перекрытие, приподнятое глубиной бассейна. → [(ключ, перекрытие)], без самих cue, не больше `top_k`;
        [] при менее чем трёх узлах."""
        if isinstance(cue, str):
            xi, exclude = self._nodes.get(cue), {cue}
            if xi is None:
                return []
        elif isinstance(cue, (list, tuple)) and cue and all(isinstance(c, str) for c in cue):
            xi, exclude = self.superpose(cue)[0], set(cue)
        else:
            xi, exclude = self._project(np.asarray(cue, dtype=float)) % TWO_PI, set()
        if self._k < 3:
            return []
        o = self.sims(self._phasor(xi))
        keep = np.ones(self._k, dtype=bool)
        for c in exclude:
            r = self._row.get(c)
            if r is not None:
                keep[r] = False
        if not keep.any():
            return []
        bar = adaptive_resonance_threshold(o[keep], sigma_k=sigma_k, robust=True)
        rel = [(self._key_at[i], float(o[i])) for i in np.flatnonzero(keep & (o >= bar))]
        # бар — по сырому перекрытию; глубина только переставляет прошедших: прожитое чаще приходит на ум первым
        rel.sort(key=lambda t: -t[1] * (1.0 + np.log1p(self._depth(t[0]))))
        return [(k, round(o, 3)) for k, o in rel][:top_k]

    def _depth(self, key) -> float:
        """Глубина узла — сколько его проживали: вес долговременного чанка, 0 для слова."""
        e = self._durable_chunks.get(str(key))
        return float(e[1]) if e else 0.0

    # ── чанки: абстракция — суперпозиция членов, читается разворотом к ним ──
    def _expand_chunk(self, key, _seen=None) -> "list | None":
        """Чанк → фазы его конкретных членов рекурсивно (чанк чанков → … → конкретные); None, если это не чанк.
        Сравнение идёт по конкретным членам, не по размытой верхней суперпозиции; `_seen` обрывает цикл."""
        src = self._chunk_src.get(key)
        if not src:
            return None
        if _seen is None:
            _seen = set()
        if key in _seen:
            return None
        _seen.add(key)
        out = []
        for mkey, mph in src:
            sub = self._expand_chunk(mkey, _seen)
            out.extend(sub if sub is not None else [mph])
        return out

    def _chunk_concrete_keys(self, key, _seen=None) -> set:
        """Конкретные ключи под чанком (рекурсивно; конкретный отдаёт себя) — чтобы уже свёрнутое не сворачивать снова."""
        if _seen is None:
            _seen = set()
        if key in _seen:
            return set()
        _seen.add(key)
        src = self._chunk_src.get(key)
        if not src:
            return {key}
        out: set = set()
        for mk, _ in src:
            out |= self._chunk_concrete_keys(mk, _seen)
        return out

    def held_portrait(self):
        """Портрет окна — суперпозиция держимого → (фазы, амплитуда, что из неё читается)."""
        keys = [k for k in self.held_keys() if k in self._nodes]
        if not keys:
            return None
        phases, amp = self.superpose(keys)
        return phases, amp, self.decode(phases, bar=0.0)

    # ── окно ──────────────────────────────────────────────────────────────────
    def touch(self, key: str) -> bool:
        """Восприятие держит узел в окне: удержание — до полного, без пересадки, углубления и заряда (продолжение того же
        перцепта, не вход). False — узла в окне нет: нужен вход (`accrete_window`)."""
        k = str(key)
        if k not in self._hold:
            return False
        self._hold[k] = 1.0
        return True

    def accrete_window(self, items, fray: float = 1.0, decay: float = 0.85, drop: float = 0.2,
                       capacity: int = 7, chunk_min: int = 3, charge: float = 0.0) -> None:
        """Рабочая память копит портрет, а не сбрасывается на вход. `items` — (ключ, фазы[, удержание]): вход освежает
        удержание до полного, шаг мысли несёт энергию, с которой пришёл. Новое вытесняет держимое — × decay^(fray · доля
        нового во входе): связное продолжение почти не осыпает, скачок темы — быстро; уже держимое вход только освежает,
        и вещь, видимая кадр за кадром, окна не старит. Остывает окно мигом (`age`). Ниже `drop` — забыто.
        Состарившийся связный избыток сверх `capacity` сворачивается в чанк — широта держится абстракцией, а не
        отбрасыванием. `charge` — значимость момента (событие мира): заряжает весь портрет в меру удержания."""
        new = sum(1 for it in items if str(it[0]) not in self._hold)
        f = max(0.0, float(fray)) * new / len(items) if items else 0.0
        if f > 0.0:
            for k in list(self._hold):
                self._hold[k] *= decay ** f
        for it in items:
            key = str(it[0])
            w = float(it[2]) if len(it) > 2 else 1.0              # энергия переносится по ребру, не создаётся им
            self._hold_set(key, np.asarray(it[1], dtype=float) % TWO_PI, max(self._hold.get(key, 0.0), w))
        for k in [k for k, w in self._hold.items() if w < drop]:
            self._hold_drop(k, forget=True)
        _mc = float(charge)
        if _mc > 0.0:
            for _k, _w in self._hold.items():
                self._charge[_k] = self._charge.get(_k, 0.0) + _mc * float(_w)
        self._chunk_aged(capacity, chunk_min)
        self._sync_window()

    def age(self, decay: float) -> None:
        """Миг остывания окна — собственный темп поля (`Runtime._moment`): всё держимое × `decay`; забытое ниже порога
        снимает следующий `accrete_window`."""
        for k in list(self._hold):
            self._hold[k] *= decay

    def _chunk_aged(self, capacity: int, chunk_min: int) -> None:
        """Состарившийся избыток окна (сверх `capacity` по удержанию) сворачивается в чанк-суперпозицию; чанк сам может
        войти в следующий — абстракция над абстракцией. Отбор — само со-удержание: что пережило остывание вместе, то и
        есть со-активный набор."""
        if chunk_min <= 0:
            return                                               # окно без абстракции: держится и осыпается, не сворачивается
        for _ in range(self.n):
            concretes = sorted(((self._hold.get(k, 0.0), k) for k in self._hold_phases), reverse=True)
            if len(concretes) <= capacity:
                return
            aged = [k for _, k in concretes[capacity:]]
            if len(aged) < chunk_min:
                return
            if len(aged) == 1 and str(aged[0]).startswith("chunk:"):
                return                                           # чанк из одного чанка ничего не абстрагирует
            if self._durable_assoc:
                # у органа со-удержания хвост — слова последнего предложения и прежние чанки: чужой чанк входит в новую
                # абстракцию, только если его члены стоят рядом с новыми словами
                held_chunks = [k for k in self._hold_phases if str(k).startswith("chunk:")]
                aged_c = [k for k in aged if not str(k).startswith("chunk:")]
                covered_all: set = set()
                for ck in held_chunks:
                    mem = self._chunk_concrete_keys(ck)
                    again = [k for k in aged_c if k in mem]
                    if again and len(again) >= 0.5 * len(mem):
                        # повтор держит чанк, а состарившиеся члены отпускаются без углубления: повтор узнаётся на точке
                        self._hold[ck] = max(self._hold.get(ck, 0.0), max(self._hold.get(k, 0.0) for k in again))
                    covered_all |= set(again)
                if covered_all:
                    for k in sorted(covered_all):
                        self._hold_drop(k)
                    continue
                fresh_c = [k for k in aged if not str(k).startswith("chunk:")]
                # хаб (служебное слово) стоит рядом со всем: связь считается только между не-хабами
                cl = {k: self.clustering(k) for k in fresh_c}
                bar = float(np.mean(list(cl.values()))) if cl else 1.0
                fresh_nh = [k for k in fresh_c if cl[k] >= bar]
                kept = []
                for k in aged:
                    if str(k).startswith("chunk:"):
                        members = [m for m in self._chunk_concrete_keys(k) if self.clustering(m) >= bar]
                        if not any(self._assoc_between(m, c) for m in members for c in fresh_nh):
                            continue
                    kept.append(k)
                aged = kept
                if len(fresh_c) < chunk_min:
                    return
            phs = [self._hold_phases[k] for k in aged]
            mkeys = list(aged)
            # конкретное, уже покрытое чанком того же хвоста, избыточно — отпускается, а не заворачивается ещё раз
            covered: set = set()
            for k in mkeys:
                if str(k).startswith("chunk:"):
                    covered |= self._chunk_concrete_keys(k)
            redundant = [k for k in mkeys if not str(k).startswith("chunk:") and k in covered]
            if redundant:
                for k in redundant:
                    self._hold_drop(k)
                continue
            self._lay_chunk(mkeys, phs)

    def _lay_chunk(self, mkeys, phs) -> str:
        """Положить чанк — суперпозицию членов — в окно (члены уходят из удержания, чанк держит их весом сильнейшего) с
        разворотом и долговременной консолидацией. Один закон для хвоста окна, точки предложения и чанка из чанков.
        → ключ долговременного чанка — свой или тот, в который слился."""
        composite = np.zeros(self.n, dtype=complex)
        for ph in phs:
            composite += np.exp(1j * ph)
        chunk_key = "chunk:" + "|".join(sorted(str(k) for k in mkeys))
        chunk_w = max(self._hold.get(k, 0.0) for k in mkeys)
        member_phases = [ph.copy() for ph in phs]
        for k in mkeys:
            self._hold_drop(k)
        self._hold_set(chunk_key, np.angle(composite) % TWO_PI, chunk_w)
        self._set_src(chunk_key, list(zip(mkeys, member_phases)))
        # узнать среди долговременных: бар — собственная ширина бассейна (как тесно на нём сидят принятые), ⊕
        # однозначный выброс среди долговременных — возврат, которого бассейн ещё не выучил
        cph = self._hold_phases[chunk_key]
        own = min(float(np.cos(cph - np.asarray(p)).mean())
                  for _, p in self._chunk_src[chunk_key])
        best_k, best_res = None, own
        # сравнение только внутри яруса: чанк чанков — не возврат чанка, который он суперпонирует
        cand_l2 = any(str(mk).startswith("chunk:") for mk, _ in self._chunk_src[chunk_key])
        dks = [d for d, e in self._durable_chunks.items()
               if str(d).startswith("chunk:") and any(str(mk).startswith("chunk:") for mk, _ in e[2]) == cand_l2]
        if self.merge_by == "identity":
            # словарь: тот же набор с точностью до случайного слова — доля общих членов, не созвучие суперпозиций
            dks = []
            if chunk_key in self._durable_chunks:
                best_k, best_res = chunk_key, 1.0
            else:
                mine = set(self._chunk_concrete_keys(chunk_key))
                for dk, entry in self._durable_chunks.items():
                    if not str(dk).startswith("chunk:"):
                        continue                                 # имя — не предложение
                    theirs = {m for m, _ in entry[2] if not str(m).startswith("chunk:")}
                    if not theirs or not mine:
                        continue
                    j = len(mine & theirs) / len(mine | theirs)
                    if j > 0.5 and j > best_res:
                        best_k, best_res = dk, j
        if dks:
            sims = np.cos(cph - np.stack([self._durable_chunks[d][0] for d in dks])).mean(axis=1)
            bi = int(sims.argmax())
            rest = np.delete(sims, bi)
            matched = sims[bi] >= self._durable_chunks[dks[bi]][3]
            if not matched and rest.size >= _ADAPTIVE_MIN_SAMPLES:
                # hard_floor — пол возвращаемого бара, не запасной путь: молодой набор решает ширина
                matched = sims[bi] >= adaptive_resonance_threshold(
                    rest, sigma_k=_DURABLE_OUTLIER_K, hard_floor=0.0, robust=True)
            if matched:
                best_k, best_res = dks[bi], float(sims[bi])
        if best_k is not None:
            # узнан → бассейн углубляется; фазы и члены стабильны (иначе копится вложенность), ширина — среднее − σ
            # принятых невязок: хорошие слияния стягивают её, одиночный выброс не раскрывает навсегда
            self._durable_chunks[best_k][1] += _DURABLE_CHUNK_DEEPEN
            acc = self._durable_chunks[best_k][4]
            acc.append(best_res)
            if len(acc) > _DURABLE_ACCEPT_MEMORY:
                acc.pop(0)
            a = np.asarray(acc, dtype=float)
            self._durable_chunks[best_k][3] = float(a.mean() - a.std())
        else:
            self._durable_chunks[chunk_key] = [cph.copy(), _DURABLE_CHUNK_INIT,
                                               list(self._chunk_src[chunk_key]), own, [own]]
        return best_k if best_k is not None else chunk_key

    def close_sentence(self, items) -> "str | None":
        """Точка кладёт предложение чанком — суперпозицией его слов — тут же: слова остаются в окне, чанк держит их сверху.
        От чанка прошлого предложения к этому ложится «что за чем» тем же законом, что между словами — по нему мысль ходит
        между предложениями и читается тема разговора (`chunk_chain`). Одно слово чанком не бывает."""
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
        for key, ph in zip(keys, phs):                          # внутренность остаётся горячей
            self._hold_set(key, ph, 1.0)
        held_key = "chunk:" + "|".join(sorted(keys))
        self.plant_node(held_key, self._hold_phases[held_key])
        prev = self._last_chunk
        if prev is not None and prev != ck:
            pp, cp = self._chunk_phases(prev), self._chunk_phases(ck)
            if pp is not None and cp is not None:
                self.plant_edge(pp, cp, durable=(prev, ck))
        self._last_chunk = ck
        return ck

    def _chunk_phases(self, key):
        """Фазы чанка по ключу: долговременные, держимые или конца связи — где он ещё есть."""
        entry = self._durable_chunks.get(str(key))
        if entry is not None:
            return np.asarray(entry[0], dtype=float)
        ph = self._hold_phases.get(str(key))
        if ph is None:
            ph = self._link_nodes.get(str(key))
        return None if ph is None else np.asarray(ph, dtype=float)

    def chunk_chain(self, depth: int = 24) -> list:
        """Цепь предложений — от последнего чанка назад по «что за чем» среди чанков, в порядке разговора. Чтение, не
        ход: начинается со свежего поля и усталости после себя не оставляет, но внутри чтения пройденное устаёт — от
        повторённого чанка назад ведут два ребра, и обход достаёт обе ветви."""
        k = self._k
        saved = self._fat[:k].copy()
        self._fat[:k] = 0.0
        cur, out = self._last_chunk, []
        while cur is not None and len(out) < int(depth):
            out.append(cur)
            cur, _ = self.next_of(cur, backward=True, adapt=True)
        self._fat[:k] = saved
        seen: set = set()
        chain = []
        for c in reversed(out):
            if c not in seen:
                seen.add(c)
                chain.append(c)
        return chain

    def _read_among(self, theta, cands, adapt: bool = True) -> tuple:
        """Чтение среди `cands`: перекрытие × бодрость; `adapt` — победитель устаёт (ход), иначе чтение."""
        if self._k == 0 or not cands:
            return None, 0.0
        o = self.sims(self._phasor(theta)) * self._awake()
        o = np.where(self._rows_where(keys=cands), o, -np.inf)
        i = int(np.argmax(o))
        if not np.isfinite(o[i]) or o[i] <= 0.0:
            return None, 0.0
        if adapt:
            self._tire_row(i)
        return self._key_at[i], float(o[i])

    def container_of(self, key, adapt: bool = True) -> tuple:
        """Вверх: чанк, внутри которого стоит узел, — чтение среди чанков-контейнеров (слово в трёх предложениях — три
        контейнера, выбирает свежее)."""
        xi = self._nodes.get(str(key))
        if xi is None:
            return None, 0.0
        return self._read_among(xi, self._containers().get(str(key), ()), adapt=adapt)

    def member_of(self, key, adapt: bool = True) -> tuple:
        """Вниз: свежий член чанка — чтение среди его членов от фаз суперпозиции."""
        xi = self._nodes.get(str(key))
        if xi is None:
            return None, 0.0
        cands = [m for m, _ in (self._chunk_src.get(str(key)) or []) if m in self._nodes]
        return self._read_among(xi, cands, adapt=adapt)

    def chunk_members(self, key: str) -> list:
        """Ключи, свёрнутые в чанк, — один уровень разворота; пусто для конкретного."""
        src = self._chunk_src.get(str(key))
        return [mk for mk, _ in src] if src else []

    def chunk_name(self, key: str) -> "str | None":
        """Имя, заработанное долговременным чанком, или None: названный чанк входит в суперпозицию яруса выше одним
        словом (`docs/wave-operations.ru.md`, «Абстракция и иерархия»)."""
        return self._chunk_names.get(str(key))

    def name_gate(self, chunk_key: str, name_phases: np.ndarray, sigma_k: float = 1.5,
                  n_rand: int = 48) -> "tuple[bool, float, float]":
        """Волновые ворота имени, предложенного S2: имя принимается, если оно ложится на членов чанка выше, чем типичное
        знакомое слово (бар — среднее + kσ по контрольным словам поля без членов этого чанка на любой глубине; случайные
        фазы — лишь на холодном старте). Резонанс — с членами, не с размытой суперпозицией. → (принято, резонанс, бар)."""
        src = self._chunk_src.get(str(chunk_key))
        if not src:
            return False, 0.0, 0.0
        # член представлен тем, что он есть в поле: названный подчанк — фазами имени, прочий — своими фазами
        MP = np.stack([np.asarray(self._chunk_name_ph.get(str(mk), np.asarray(mp, dtype=float)), dtype=float)
                       for mk, mp in src])
        nph = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI

        def fit(ph):                                          # средний резонанс с членами; `ph` — (n,) или стопка (k, n)
            ph = np.asarray(ph, dtype=float)
            if ph.ndim == 1:
                return float(np.cos(ph - MP).mean(axis=-1).mean())
            return np.concatenate([np.cos(ph[s:s + _GATE_BLOCK, None, :] - MP).mean(axis=-1).mean(axis=-1)
                                   for s in range(0, len(ph), _GATE_BLOCK)])

        res = fit(nph)
        excluded = self._chunk_concrete_keys(str(chunk_key)) | {str(mk) for mk, _ in src}
        ctrl = [np.asarray(v, dtype=float) for k, v in self._link_nodes.items() if str(k) not in excluded]
        if len(ctrl) >= 3:
            a = fit(np.stack(ctrl))
        else:
            a = fit(np.random.default_rng(self._seed).uniform(0, TWO_PI, (n_rand, self.n)))
        bar = float(a.mean() + sigma_k * a.std())
        return res > bar and res > 0.0, res, bar

    def name_chunk(self, key: str, name: str, name_phases: np.ndarray,
                   sigma_k: float = 1.0) -> bool:
        """Дать долговременному чанку имя, если оно проходит `name_gate`; имя — прочитанная метка, ключ чанка остаётся
        адресом членов. → принято ли."""
        fits, _res, _bar = self.name_gate(key, name_phases, sigma_k=sigma_k)
        if fits and str(key) in self._durable_chunks:
            self._chunk_names[str(key)] = name
            self._chunk_name_ph[str(key)] = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI
        return fits

    # ── ночь ──────────────────────────────────────────────────────────────────
    def rem_downscale(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """Ночь (Tononi SHY): каждый долговременный бассейн и каждая связь слабеют законом глубины (`downscaled`:
        глубокое распадается медленнее); заряженное у порога добирается (решает исход ровно у порога), ниже `floor` —
        атрофия. После ночи поле и члены пересобираются. → ключи ушедшего."""
        pruned: list = []
        for store in (self._durable_chunks,):
            for k in list(store):
                store[k][1] = downscaled(store[k][1], factor, floor)
                q = float(self._charge.get(k, 0.0))
                if q > 0.0:
                    _f = max(float(floor), 1e-9)
                    near = max(0.0, 1.0 - abs(store[k][1] - _f) / _f)   # добор пиком у порога, не «чем слабее, тем больше»
                    store[k][1] += q * _f * near
                    self._charge[k] = q * float(factor)           # заряд и сам тает за ночь
                if store[k][1] < float(floor):
                    del store[k]
                    self._chunk_names.pop(k, None)               # ушедший чанк теряет имя
                    self._chunk_name_ph.pop(k, None)
                    self._lex_sum.pop(k, None)                   # ушедшее имя теряет свои формы
                    self._lex_forms.pop(k, None)
                    pruned.append(k)
        for links, arrow in ((self._durable_edges, "→"), (self._durable_assoc, "↔")):   # связи — тем же законом
            for e in list(links):
                w = downscaled(links[e], factor, floor)
                if w < float(floor):
                    del links[e]
                    pruned.append(f"{e[0]}{arrow}{e[1]}")
                else:
                    links[e] = w
        alive = {k for e in list(self._durable_edges) + list(self._durable_assoc) for k in e}
        alive |= {m for forms in self._lex_forms.values() for m in forms}   # форма живёт, пока живо её имя
        for k in [k for k in self._link_nodes if k not in alive]:   # узел без единой связи уходит из стоячих
            del self._link_nodes[k]
        for k in [k for k in self._labels if k not in alive and k not in self._hold]:
            del self._labels[k]                                  # у ушедшей волны нет и голоса
        self._assoc_nb = {}
        for a, b in self._durable_assoc:
            self._assoc_nb.setdefault(a, set()).add(b)
            self._assoc_nb.setdefault(b, set()).add(a)
        self._rebuild()
        return pruned

    def forget(self, keys) -> None:
        """Узлы ушли из мира (умерла яма места): их долговременные рёбра уходят с ними, связанные только ими концы — тоже;
        поле пересобирается."""
        dead = {str(k) for k in keys}
        for e in [e for e in self._durable_edges if e[0] in dead or e[1] in dead]:
            del self._durable_edges[e]
        alive = {k for e in list(self._durable_edges) + list(self._durable_assoc) for k in e}
        alive |= {m for forms in self._lex_forms.values() for m in forms}   # форма живёт, пока живо её имя
        for k in dead:
            if k not in alive:
                self._link_nodes.pop(k, None)
        self._rebuild()

    def held_keys(self) -> list:
        """Держимое окна по убыванию удержания («что держится в уме»)."""
        return [k for k, _ in sorted(self._hold.items(), key=lambda t: -t[1])]

    def mass(self) -> float:
        """Сумма всего, что ночь спускает: рёбра, звёзды, чанки — доля ядра в давлении сна."""
        return float(sum(self._durable_edges.values()) + sum(self._durable_assoc.values())
                     + sum(float(e[1]) for e in self._durable_chunks.values()))

    # ── связка: сохраняется долговременное (концы связей, рёбра, звёзды, чанки с именами); поле и члены — пересборка
    def to_dict(self) -> dict:
        return {
            "n_units": self.n,
            "gain": self.gain,
            "seed": self._seed,
            "link_nodes": {k: np.asarray(v).tolist() for k, v in self._link_nodes.items()},
            "durable_edges": [[a, b, float(w)] for (a, b), w in self._durable_edges.items()],
            "durable_assoc": [[a, b, float(w)] for (a, b), w in self._durable_assoc.items()],
            "durable_chunks": {
                k: [np.asarray(v[0]).tolist(), float(v[1]),
                    [[str(mk), np.asarray(mp).tolist()] for mk, mp in v[2]],
                    float(v[3]), [float(x) for x in v[4]]]
                for k, v in self._durable_chunks.items()
            },
            "chunk_names": dict(self._chunk_names),
            "chunk_name_ph": {k: np.asarray(v).tolist() for k, v in self._chunk_name_ph.items()},
            "last_chunk": self._last_chunk,
            "merge_by": self.merge_by,
            "labels": dict(self._labels),
            "n_words": int(self._n_words),
            "n_names": int(self._n_names),
            "lex_sum": {k: [np.real(v).tolist(), np.imag(v).tolist()] for k, v in self._lex_sum.items()},
            "lex_forms": {k: dict(v) for k, v in self._lex_forms.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), gain=float(d["gain"]), seed=int(d["seed"]), merge_by=str(d["merge_by"]))
        try:
            inst._link_nodes = {str(k): np.asarray(v, dtype=float) for k, v in d.get("link_nodes", {}).items()}
            inst._durable_edges = {(str(a), str(b)): float(w) for a, b, w in d.get("durable_edges", [])}
            inst._durable_assoc = {(str(a), str(b)): float(w) for a, b, w in d.get("durable_assoc", [])}
            for a, b in inst._durable_assoc:
                inst._assoc_nb.setdefault(a, set()).add(b)
                inst._assoc_nb.setdefault(b, set()).add(a)
            inst._durable_chunks = {
                k: [np.asarray(v[0], dtype=float), float(v[1]),
                    [(str(mk), np.asarray(mp, dtype=float)) for mk, mp in v[2]],
                    float(v[3]), [float(x) for x in v[4]]]
                for k, v in d.get("durable_chunks", {}).items()
            }
            # имена — только у чанков, что загрузились (у имени без тела читателя нет)
            inst._chunk_names = {str(k): str(v) for k, v in d.get("chunk_names", {}).items()
                                 if str(k) in inst._durable_chunks}
            inst._chunk_name_ph = {str(k): np.asarray(v, dtype=float)
                                   for k, v in d.get("chunk_name_ph", {}).items()
                                   if str(k) in inst._durable_chunks}
            inst._last_chunk = d["last_chunk"]
            inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
            inst._n_words, inst._n_names = int(d["n_words"]), int(d["n_names"])
            inst._lex_sum = {str(k): np.asarray(v[0], dtype=float) + 1j * np.asarray(v[1], dtype=float)
                             for k, v in d["lex_sum"].items() if str(k) in inst._durable_chunks}
            inst._lex_forms = {str(k): {str(m): float(w) for m, w in v.items()}
                               for k, v in d["lex_forms"].items() if str(k) in inst._lex_sum}
            inst._rebuild()
        except Exception:
            swallowed()                                          # битая или старая связка → пустое ядро, учится заново
        return inst
