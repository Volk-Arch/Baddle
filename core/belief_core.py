"""BeliefCore — the wave form of the neocortex: relational/causal memory as an oscillatory attractor net.

A node = a planted phase attractor (a word coded by the movement of its own sound, a place, a thing); a causal
edge = an asymmetric transition between attractors (`W_asym`, «what follows what»); co-holding in one sentence =
a symmetric star in the durable dicts (⊗ 09-16: the `W_sym` matrix went with the descent). Nothing teaches it from outside any more (⊗ 09-12: the symbolic graph is gone):
what is lived often enough crystallises here, the night downscales what is not.

It is the STABLE predictive structure: it recognises a state (pattern completion onto the nearest
attractor) and predicts the next (asymmetric edge), i.e. a generative world-model in phase space. The
GLOBAL coherence of the MOMENT («has a thought settled now») is read off THIS field too (`coherence`) —
⊗ 09-15: the second belief beside it, a 64-unit Kuramoto resonator with its own STDP, is gone: a random
dense W + EMA-to-cos has one global basin and could not hold structure (scripts/causal_mechanism_probe).

Mechanism (phase form — Hoppensteadt-Izhikevich):
  · node:   ξ — a member of the ONE store of the house (`core.belief.Belief`: [cos ξ; sin ξ]/√n, a unit vector);
            RECOGNITION is the store's dense read — the nearest member by mean cos (09-16: the SECOND way, a
            Hopfield descent `_settle` over `W_sym` with lateral inhibition, fatigue, the ε axis and a
            precision-weighted prior, went — it served only the mouth's tone and the causal anchor, and one
            law of recognition for words, places and things is worth more than its +3.4% on letters);
  · edge:   W_asym += z_to z_from^†         (drives toward `to` when the field sits at `from`) — «что за чем»
            is read as ONE directed projection (`step_from`), hub-divided (38), fatigued, chunk-gated (41);
  · star:   co-holding in a sentence — the durable assoc dicts (`company`, `clustering`), no matrix.

The `bar` (decode floor 0.25, the causal/thing-word 0.5) is fixed by design — it tests ONE overlap against a
single reached attractor, with no candidate distribution to take mean+kσ over (unlike recall/resonance sites,
which ARE substrate-relative). A fixed floor, not a magic recall cutoff.
"""
from __future__ import annotations

import numpy as np

from core.belief import Belief
from core.phase_memory import _ADAPTIVE_MIN_SAMPLES, adaptive_resonance_threshold
from core.primitives import downscaled
from utils.swallow import swallowed

TWO_PI = 2 * np.pi

# Chunk consolidation (Igor 2026-07-17) — a chunk that RE-FORMS (its theme is abstracted again = recognised)
# CRYSTALLISES: its basin deepens and it survives the working-window reset, exactly as phase_memory's
# «repeated patterns accumulate weight → resist eviction naturally» (the hippocampal pattern, ported to the
# neocortex). Bounded like Miller's budget; the weakest atrophy. This is the wave-native «what is lived often
# enough crystallises here» from the docstring — no graph replay_touches, no LLM verbalize.
# ⊘ THE QUOTA IS GONE. A ceiling of two dozen consolidated abstractions per organ was a number where a
# RHYTHM belongs: it bounded a lifetime's memory (a driven route offers ~92 places; the store held 24 and
# evicted the rest at once), and it stood in for a night that four of the five wave organs never had.
# Now they sleep (`sleep_wave_organs`): day diverges, night weakens what was not re-lived and takes it —
# so what bounds the store is USE, which is the only bound a memory should have.
_DURABLE_CHUNK_DEEPEN = 0.5      # re-recognised → basin depth += this (LTP — «2 дня подряд → устойчивее»)
_DURABLE_CHUNK_INIT = 1.0        # a freshly-formed chunk enters at this depth
#                                  re-abstracted (plant-then-match) → deepen it, not register a near-duplicate
_DURABLE_REM_FACTOR = 0.7        # NIGHT synaptic downscale (Tononi SHY, Igor «связи ослабевают при сне») —
#                                  gentle, «не терять сильно»: day-deepened survive, rarely-recognised sink
_DURABLE_REM_FLOOR = 0.6         # below this AFTER a downscale → atrophied (a one-off day sinks; 2+ days last)

# ⊗ 09-16: the RESIDENT self-core (`_durable_concepts` deepened +0.3 by every hold — every thought step
#   too, so walking made words «resident»; `consolidate_wave_resident` copying the night's survivors into
#   `_resident_nodes` and the base) went: a second law for «what survives the window swap» beside the one
#   that already holds — a node with a durable edge or star lives in the base (`_link_nodes`).
_DURABLE_ACCEPT_MEMORY = 12      # how many accepted residuals a basin keeps — its own width is read
#                                  from their mean − σ, so the width RECOVERS instead of ratcheting open
_DURABLE_OUTLIER_K = 5.0         # strictness of the «is this durable an unambiguous winner» clause.
#                                  STRICTER than the 2.5 `vision_concepts.recognize` uses for the same
#                                  shape of question, and deliberately: naming an object wrong is cheap
#                                  and correctable, MERGING TWO MEMORIES is not — the view that gets
#                                  absorbed is gone. Swept on both regimes (driven route ⊕ static
#                                  scenes): below 5 the route's recognitions start landing far from
#                                  where the view was laid (67-91% within 10 m instead of 100%), above
#                                  it recall falls with nothing bought back.


class BeliefCore(Belief):
    def __init__(self, n_units: int = 256, gain: float = 0.1, seed: int = 42,
                 merge_by: str = "resonance"):
        Belief.__init__(self, 2 * int(n_units), dtype=np.float64)   # члены — узлы как [cos ξ; sin ξ]/√n
        self.n = int(n_units)
        self.gain = float(gain)
        self._seed = int(seed)
        # ⊙⊙ THE CEILING BELONGS TO THE ORGAN, not to the class. 24 is a working-memory number — how
        # many abstractions a thought juggles — and it is right where this core holds THEMES. A core
        # that holds a VOCABULARY is a different organ on the same machinery: a reader knows tens of
        # thousands of words and forgets none of them to make room for the next line. Leaving one
        # ceiling for both silently capped reading at 24 words, which is why a taught page came back
        # as real words in the wrong places — 133 taught, 24 kept, the rest evicted.
        # ⊙⊙ WHAT COUNTS AS «THE SAME» — and the organ has to say, because the two answers are
        # opposite. For THEMES, sameness is RESEMBLANCE: «животные» met again in a different mix is
        # the same theme re-abstracted, and merging by resonance is what makes an abstraction
        # accumulate instead of fragmenting. For a VOCABULARY, sameness is IDENTITY: «кот» and «ток»
        # resonate strongly and are not two sightings of one word. Measured on a taught page — under
        # resonance-merging 40 shown words kept only 26 addresses, 14 collapsed into neighbours, and
        # reading came back as real words in the wrong places. Same machinery, one honest question:
        # is this thing a variation, or another thing?
        self.merge_by = str(merge_by)
        self.W_asym = np.zeros((self.n, self.n), dtype=complex)   # directed causal edges
        self._nodes: dict[str, np.ndarray] = {}                   # key → ξ (to name what's recognised)
        from core.primitives import Projector
        self._projector = Projector(self.n, self._seed)            # вход → N фаз (одна проекция на дом, по сиду)
        self.phases = np.random.default_rng(seed).uniform(0, TWO_PI, self.n)
        self._hold: dict[str, float] = {}                         # working-memory hold weight per concept
        self._edge_w: "tuple | None" = None                        # суммы весов долговременных рёбер по узлу (лениво; 38)
        # ⊙ ЧТО БЫЛО ПРОЖИТО, а не только повторено. Вес бассейна растёт от ПОВТОРА, и по нему одному
        # «слабое, но настоящее» неотличимо от слабого шума — поэтому ночь и не могла тратиться у порога
        # (мерено: из десяти следов гибнут все шесть ниже 0.7, а консолидация идёт вершине, которой она
        # не нужна). Заряд копится, когда узел был активен в момент, который субстрат САМ пометил
        # значимым («из ряда вон» на восприятии, разрыв собственного акта) — та же метка, которой
        # `_ground_consequence` заземляет слово о предмете, на этаж выше.
        self._charge: dict[str, float] = {}
        self._hold_phases: dict[str, np.ndarray] = {}             # held concept's phases (for re-planting)
        self._chunk_src: dict[str, list] = {}                     # chunk key → [(member key, phases)] (recursive «разворот»)
        self._last_chunk: "str | None" = None                    # чанк последнего предложения — конец цепи «что за чем» (41)
        self._durable_chunks: dict[str, list] = {}                # chunk key → [phases, weight, src] — CONSOLIDATED, survives reset
        self._chunk_names: dict[str, str] = {}                    # durable chunk key → its NAME (a word read OFF the metawell, S2-proposed + wave-gated) — the spiral's rung
        self._chunk_name_ph: dict[str, np.ndarray] = {}           # durable chunk key → its name's phase (so an upper rung matches word-against-word with the names below it)
        # ⊙⊙ WHAT DOES NOT CHANGE PER FIXATION IS NOT REBUILT PER FIXATION. The standing part of `W_asym`
        # (every durable edge) is held assembled and only DELTAS are applied to it (a new edge); `reset()`
        # copies it instead of re-planting O(vocabulary) outer products per accreted unit (measured 43 ms at
        # one word against 736 ms at ninety before this). Exact arithmetic, not an approximation.
        self._base_asym: np.ndarray | None = None
        # ЗАРАБОТАННЫЕ ДОЛГОВРЕМЕННЫЕ РЁБРА — парная ассоциация (периринальная/энторинальная кора):
        # «вещь → слово» пережившее свап окна. Узлы-концы входят в базу вместе с ребром.
        self._durable_edges: dict[tuple[str, str], float] = {}     # (from, to) → вес: «что за чем», хеббовское
        self._durable_assoc: dict[tuple[str, str], float] = {}     # (a, b), a < b → вес: со-удержание в одном предложении
        self._assoc_nb: dict[str, set] = {}                        # узел → соседи по со-удержанию (звезда, читается прямо)
        self._link_nodes: dict[str, np.ndarray] = {}               # фазы концов рёбер и ассоциаций — по разу на узел
        self._base_nodes: dict[str, np.ndarray] = {}              # what the assembled base has planted
        self._node_mat = None                                     # члены вместилища собраны из узлов (readout)
        self._node_mat_keys = None                                # …и множество узлов, для которого они собраны (42)
        self._adapt = None                                        # per-node awakeness (relay's repetition suppression)
        self._adapt_f = None
        self._base_w: dict[str, float] = {}                       # chunk key → the DEPTH it is planted at

    # ── embedding projection (the organ is its own adapter: embedding → N phases) ──
    def _project(self, embedding) -> np.ndarray:
        """Вход → N фаз — проектор дома (`core.primitives.Projector`, по сиду ядра; переживает рестарт без сохранения)."""
        return self._projector.project(embedding)

    # ── planting (the graph teaches) ────────────────────────────────────────
    def plant_node(self, key: str, phases: np.ndarray) -> None:
        """Plant a concept as a member of the store — its phases are the attractor the dense read settles to.
        ⊗ 09-16: the Hebbian outer product into `W_sym` (basin depth = hold weight) went with the descent."""
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        old = self._nodes.get(key)
        if old is None or old.shape != xi.shape or not np.array_equal(old, xi):
            self._node_mat = None                                 # узел новый или его фазы сменились → члены устарели
        self._nodes[key] = xi.copy()                              # (42: пересадка тех же фаз матрицу не рушит — рушила каждый кадр)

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
        """Plant a directed causal edge from→to (asymmetric: from→to ≠ to→from).
        `durable=(from_key, to_key)` — заработанная парная ассоциация: ребро и оба его узла входят в
        стоячую базу и переживают свап окна (`reset`), как рёбра я-ядра."""
        xf = np.asarray(from_phases, dtype=float)[: self.n] % TWO_PI
        xt = np.asarray(to_phases, dtype=float)[: self.n] % TWO_PI
        zf, zt = np.exp(1j * xf), np.exp(1j * xt)
        if durable is not None:
            a, b = str(durable[0]), str(durable[1])
            # хеббовское: повтор той же пары углубляет ребро на ту же долю — «что за чем» по словам
            # копится частотой, как след в гиппокампе, и ночь его же и спускает (`rem_downscale`)
            self._link_nodes.setdefault(a, xf.copy())
            self._link_nodes.setdefault(b, xt.copy())
            self._durable_edges[(a, b)] = self._durable_edges.get((a, b), 0.0) + float(weight)
            self._edge_w = None
            self._base_link_plant((a, b), float(weight), symmetric=False)
        self.W_asym += weight * np.outer(zt, zf.conj()) / self.n
        np.fill_diagonal(self.W_asym, 0)

    def plant_assoc(self, a_phases: np.ndarray, b_phases: np.ndarray, weight: float = 1.0,
                    durable: "tuple[str, str] | None" = None) -> None:
        """СО-УДЕРЖАНИЕ a↔b — звезда слова: слова, стоявшие в одном предложении, знают друг друга (центр ↔
        периферия, папа ↔ {мама, сын}), и звезда живёт в самом поле весами пар (`_durable_assoc`, `_assoc_nb`):
        `company` читает её по весам, `clustering` выдаёт хаб по её топологии, тема окна — по тому, что выступает
        из привычной компании. `durable=(ka, kb)` — долговременно, весом: повтор пары углубляет, ночь спускает тем
        же законом, что рёбра. ⊗ 09-16: симметричный перекрёстный член в матрице спуска ушёл вместе со спуском."""
        xa = np.asarray(a_phases, dtype=float)[: self.n] % TWO_PI
        xb = np.asarray(b_phases, dtype=float)[: self.n] % TWO_PI
        za, zb = np.exp(1j * xa), np.exp(1j * xb)
        if durable is not None:
            ka, kb = str(durable[0]), str(durable[1])
            if kb < ka:
                ka, kb, xa, xb = kb, ka, xb, xa
            self._link_nodes.setdefault(ka, xa.copy())
            self._link_nodes.setdefault(kb, xb.copy())
            self._durable_assoc[(ka, kb)] = self._durable_assoc.get((ka, kb), 0.0) + float(weight)
            self._assoc_nb.setdefault(ka, set()).add(kb)
            self._assoc_nb.setdefault(kb, set()).add(ka)
            self._base_link_plant((ka, kb), float(weight), symmetric=True)
        # ⊗ 09-16: the symmetric cross-term into `W_sym` went with the descent — the star lives in the dicts above

    def _assoc_between(self, a, b) -> bool:
        a, b = str(a), str(b)
        return ((a, b) if a < b else (b, a)) in self._durable_assoc

    def company(self, key, top_k: int = 6) -> list:
        """С кем узел держался вместе — его звезда по весам со-удержания, читается прямо. [(ключ, вес)] по убыванию."""
        k = str(key)
        out = []
        for (a, b), w in self._durable_assoc.items():
            if a == k:
                out.append((b, float(w)))
            elif b == k:
                out.append((a, float(w)))
        out.sort(key=lambda t: -t[1])
        return out[:top_k]

    def clustering(self, key, among=None) -> float:
        """Сколько соседей узла по со-удержанию знают друг друга — доля связанных пар среди соседей (в `among`,
        если дано). Служебное слово стоит в каждом предложении, и его соседи друг с другом не встречаются
        (низкая кластеризация); содержательное живёт в своей звезде (высокая). Это гейт салиентности старого
        `star` (06-23), выросший в поле: хаб выдаёт себя своей топологией, без списка стоп-слов."""
        k = str(key)
        nb = self._assoc_nb.get(k, set())
        ns = sorted(nb if among is None else (nb & set(among)))
        if len(ns) < 2:
            return 1.0
        pairs = [(a, b) if a < b else (b, a) for i, a in enumerate(ns) for b in ns[i + 1:]]
        return float(np.mean([1.0 if p in self._durable_assoc else 0.0 for p in pairs]))

    def _base_link_plant(self, pair: tuple, w: float, symmetric: bool) -> None:
        """Заработанная связь входит в стоячее поле ДЕЛЬТОЙ (ранг 1), с концами, если их там ещё нет —
        не пересборкой базы, которая при словаре в тысячи слов стоила бы O(V·n²) на каждое предложение."""
        if self._base_asym is None:
            return                                               # база не собрана — соберётся целиком, со связью
        a, b = pair
        for k in (a, b):
            if k not in self._base_nodes:
                xi = self._link_nodes[k]
                self._base_nodes[k] = xi.copy()
                if k not in self._nodes:                         # и читается сразу, не после свапа
                    self._nodes[k] = xi.copy()
                    self._node_mat = None
        if not symmetric:                                        # звезда — в словарях; ребро — в `W_asym`
            za, zb = np.exp(1j * self._base_nodes[a]), np.exp(1j * self._base_nodes[b])
            self._base_asym += w * np.outer(zb, za.conj()) / self.n
            np.fill_diagonal(self._base_asym, 0)

    # ── the store's members — nodes as unit vectors; the descent that stood here is gone (09-16) ──
    # ⊗ `_settle` — a Hopfield descent over `W_sym` with lateral inhibition against the strongest rival, node
    #   fatigue in the comparison, the ε axis of «how many paths survive» and the precision-weighted top-down
    #   prior (33 letters × 15 seeds, +3.4% paired) — was the SECOND way of recognition beside the dense read
    #   that places, things and every directed read already used. Its consumers were the mouth's tone
    #   (`cycle_completion` → the field's collectedness now) and the causal anchor of an unknown input (the raw
    #   input now). One law of recognition for words, places and things (`core.belief.Belief.read`).

    def _node_matrix(self):
        """The store's members = the planted nodes as [cos ξ; sin ξ]/√n, one row each, in `_nodes` order — rebuilt
        only when the node set changes or a node's phases move (the same lazy-cache shape `phase_memory._shape_group`
        uses). None while nothing is planted. Every dense read (`_nearest`, `decode`, `step_from`, `_read_among`)
        goes through `Belief.sims` over these rows."""
        keys = self._nodes
        if not keys:
            return None
        names = tuple(keys)
        if self._node_mat is None or self._node_mat_keys != names:     # множество узлов сменилось (и по именам, не по счёту)
            X = np.stack([keys[k] for k in keys])
            V = np.concatenate([np.cos(X), np.sin(X)], axis=1) / np.sqrt(self.n)
            self._buf = (V, np.arange(V.shape[0], dtype=np.int64), int(V.shape[0]))
            self._node_mat = V
            self._node_mat_keys = names
        return self._node_mat

    def _node_adapt(self, n_nodes: int):
        """How much of each node's pull is still awake ∈ [HALF_SATURATED, 1] — the relay's repetition
        suppression, per node. 1 = fresh (its presence is changing), 0.5 = adapted (it has been holding
        still). Same constant as the modality version, because it is the same biology (~50%)."""
        ad = self._adapt
        if ad is None or ad.shape[0] != n_nodes:
            ad = self._adapt = np.ones(n_nodes, dtype=float)
        return ad

    def _adapt_nodes(self, a: np.ndarray) -> None:
        """One settle happened — age the nodes by it. What tires a node is BEING PRESENT, so presence
        accumulates and fades: `f ← 0.99·f + a`, the same decaying-scale idiom the relay's attention used for
        a modality's loudest surprise. Awakeness runs between HALF_SATURATED and 1 — the most-tired node
        keeps half its pull, an untouched one keeps all of it.

        ⚠ First version fatigued on how much a node's presence MOVED, and that cannot work: the node
        holding the field and a node absent from it are both perfectly still, so every node adapted to
        0.5 together — and a uniform factor cancels out of a competition (measured: handover unchanged,
        the stream stayed on A for all nine rounds). Fatigue has to fall on the HOLDER specifically."""
        from core.suppression_posterior import HALF_SATURATED
        f = self._adapt_f
        if f is None or f.shape != a.shape:
            f = np.zeros_like(a)
        f = 0.99 * f + a
        self._adapt_f = f
        self._adapt = HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - f / (f.max() + 1e-12))

    # ── readout (this learns / answers) ─────────────────────────────────────
    def _nearest(self, theta: np.ndarray, among=None) -> tuple[str | None, float]:
        """The store's dense read for phases: the nearest node by mean cos(θ − ξ) — `Belief.nearest` over the
        members. `among` — read the field out over ONE POPULATION instead of every planted node.
        ⊙⊙⊙ Without it a rung cannot be read at all where its own members are planted beside it: the
        place a car is in is a chunk over the things held in the window, and the superposition of those
        things sits nearer THEM than the chunk built over them. Measured — asked 985 times, a known
        place came back 108 (11%), and the other 89% named a held object and were thrown away."""
        if self._node_matrix() is None:
            return None, -1.0
        keys = list(self._nodes)
        sel = None
        if among is not None:
            sel = np.array([k in among for k in keys])
            if not sel.any():
                return None, -1.0
        j, o = self.nearest(self._phasor(theta), sel)
        return (keys[j], o) if j >= 0 else (None, -1.0)

    def recognize(self, phases: np.ndarray) -> tuple[str | None, float]:
        """Узнавание = плотное чтение вместилища: ближайший узел к `phases` и перекрытие (средний cos).
        ⊗ 09-16: спуск по энергии (80 шагов, соперничество, усталость, прайор `expect`/`mu`) снят."""
        return self._nearest(np.asarray(phases, dtype=float) % TWO_PI)

    def _edge_weights(self) -> tuple:
        """Суммы весов долговременных рёбер по узлу — входящих и исходящих (лениво, до первой правки рёбер)."""
        if self._edge_w is None:
            inw: dict = {}
            outw: dict = {}
            for (a, b), w in self._durable_edges.items():
                outw[a] = outw.get(a, 0.0) + float(w)
                inw[b] = inw.get(b, 0.0) + float(w)
            self._edge_w = (inw, outw)
        return self._edge_w

    def _edge_specificity(self, start, keys, backward: bool) -> np.ndarray:
        """РЕБРО НЕСЁТ ИНФОРМАЦИЮ, А НЕ ВЕС (38, царь-прогон 09-13: причина и следствие любого слова читались как «и»,
        «не», «у» — 13 чтений из 14, перекрытия 8…20: хаб с сотнями входящих рёбер собирал перекрёстный шум кодов всей
        базы). Вперёд — доля входящего веса узла b, пришедшая из `start` (w(start→b)/in(b)); назад — доля исходящего
        веса b, ведущая в `start` (w(b→start)/out(b)). Хаб, за которым идёт всё и который следует за всем, делится на
        свою же звезду; узел без долговременных рёбер (место, вещь) читается как прежде (1); без ребра от `start` —
        0: «что за чем» есть свойство рёбер, не созвучия кодов. Тот же гейт, что у темы, только по направленной звезде."""
        inw, outw = self._edge_weights()
        s = str(start) if start is not None else None
        spec = np.ones(len(keys))
        for i, k in enumerate(keys):
            k = str(k)
            tot = outw.get(k, 0.0) if backward else inw.get(k, 0.0)
            if tot <= 0.0:
                if k in self._link_nodes:            # слово, к которому не ведёт ни одно ребро (начало предложения),
                    spec[i] = 0.0                    #   преемником не бывает — иначе его сырое перекрытие выигрывало
                continue                             # у настоящих преемников (царь-прогон: «кора» следствием всего)
            w = self._durable_edges.get((k, s) if backward else (s, k), 0.0) if s is not None else 0.0
            spec[i] = float(w) / tot
        return spec

    def _predicted_next(self, from_phases: np.ndarray, backward: bool = False) -> tuple[np.ndarray, str | None, float]:
        """Predict the NEXT node (forward=effect, backward=cause) as a CLEAN read of the DIRECTED topology
        W_asym ALONE — «что за чем» is the asymmetric PROJECTION, not a settle on the blended field. Recognise
        where we are (the store's dense read), then take ONE directed step along the edges (backward → W_asymᵀ = incoming edge =
        cause). Reading the directed part alone is why a phase-twin — an abstraction that merely sits NEAR a
        chain node — cannot intercept the causal answer: it carries no directed edge, so it projects to ~0 here
        even at full basin weight (scratchpad/topology_read_probe). «Рядом» (the members) and «за чем» (W_asym) are the
        symmetric and directed parts of the ONE field W; recognition/drift SUPERPOSE both (settle), a MEASUREMENT
        reads its component cleanly. Returns (predicted_phases, key, overlap): overlap is the normalised
        projection zₖ†(W z)/n — an attractor reached by an edge → ~1, a node with no edge → ~0, so the caller's
        bar reads absence as «no cause/effect» (the gap). Was a settle+_nearest walk that blended the symmetric field in and
        let a phase-neighbour hijack the causal read (the mixing the загадка names)."""
        raw = np.asarray(from_phases, dtype=float) % TWO_PI
        start, _ov0 = self._nearest(raw)      # ⊙ где я — плотным чтением (38: оседание уводило всякий вход в самую глубокую
        #                                        яму, и её преемники читались следствием чего угодно); вход читается КАК ЕСТЬ
        v = (self.W_asym.conj().T if backward else self.W_asym) @ np.exp(1j * raw)            # one DIRECTED step
        pred = np.angle(v) % TWO_PI
        k, ov = self.step_from(raw, start, lambda key: not key.startswith("chunk:"), backward)   # чанк своих рёбер не имеет
        if k is None:
            return pred, None, 0.0
        return self._nodes[k] % TWO_PI, k, ov                # ждало — прочитанный УЗЕЛ, а не сумма всего, куда ведут рёбра

    def step_from(self, x_from, start: "str | None", keep, backward: bool = False, adapt: bool = False) -> tuple:
        """ОДИН НАПРАВЛЕННЫЙ ШАГ ПО `W_asym` ОТ УЗОРА `x_from` И ЧТЕНИЕ СРЕДИ ПОПУЛЯЦИИ `keep(ключ) → bool` — единственное
        чтение «что за чем» в доме (09-15, аудит примитивов): слово → слово и чанк → чанк (`next_of`), причина и следствие
        (`_predicted_next`), место → место (`what_is_ahead`), вещь → слово и обратно (`thing_word`, `thing_of_word`).
        Проекция Re(z_k† W z)/n × усталость узла × специфичность ребра (38: хаб делится на свою звезду); сам `start` —
        не преемник; чанк без единого ребра порядка — не преемник (41). `adapt` — победитель устаёт (шаг мысли).
        → (ключ | None, проекция). ⊗ До этого места читались тремя копиями матвека без специфичности и усталости."""
        M = self._node_matrix()
        if M is None:
            return None, 0.0
        z = np.exp(1j * (np.asarray(x_from, dtype=float)[: self.n] % TWO_PI))
        v = (self.W_asym.conj().T if backward else self.W_asym) @ z
        try:
            keys = [str(k) for k in self._nodes]         # копией — ядро пишет другой поток (конвейер)
        except RuntimeError:
            return None, 0.0
        if len(keys) != M.shape[0]:
            return None, 0.0
        o = self.sims(self._phasor_c(v))                 # Re(z̄_k · v)/n над членами вместилища
        o = o * self._node_adapt(len(keys)) * self._edge_specificity(start, keys, backward)
        s = None if start is None else str(start)
        for i, k in enumerate(keys):
            if k == s or not keep(k) or (k.startswith("chunk:") and k not in self._link_nodes):
                o[i] = -np.inf
        i = int(np.argmax(o))
        if not np.isfinite(o[i]) or o[i] <= 0.0:         # ни одно ребро не несёт ничего — шага нет (38)
            return None, 0.0
        if adapt:
            a = np.zeros(len(keys))                      # шаг есть присутствие: пройденный узел устаёт
            a[i] = 1.0
            self._adapt_nodes(a)
        return keys[i], float(o[i])

    def next_of(self, key, backward: bool = False, adapt: bool = True) -> tuple:
        """Что обычно следует за ИЗВЕСТНЫМ узлом (`backward` — что ему предшествует) — один направленный шаг `W_asym` от
        его собственных фаз, без оседания (узел уже узнан: это он); усталость входит в сравнение. Читается СРЕДИ СВОЕЙ
        ПОПУЛЯЦИИ: слово среди слов, чанк среди чанков (41) — суперпозиция не перехватывает чтение слов, а порядок
        предложений читается тем же законом ярусом выше. `adapt` — шаг мысли утомляет победителя; чтение (тема) — нет.
        (ключ|None, проекция)."""
        xi = self._nodes.get(str(key))
        if xi is None:
            return None, 0.0
        chunk = str(key).startswith("chunk:")
        return self.step_from(xi, str(key), lambda k: k.startswith("chunk:") == chunk, backward, adapt)

    def causal_completion(self, phases: np.ndarray, bar: float = 0.5) -> dict:
        """Complete the causal NEIGHBOURHOOD of a statement: predict its CAUSE (backward along learned
        edges) and its EFFECT (forward). Returns {'here', 'cause': (key, overlap)|None, 'effect': ...|None}.
        A None side = the wave CAN'T complete it — no learned cause/effect → the seed of a question:
        no cause → «почему?», no effect → «к чему / что дальше?». This is «иду по волне причин-следствий,
        не могу дополнить → спрашиваю» (Igor 2026-06-17), the bidirectional form of the consistency line."""
        here, _ = self.recognize(phases)
        fwd_theta, fwd_key, fwd_ov = self._predicted_next(phases, backward=False)
        bwd_theta, bwd_key, bwd_ov = self._predicted_next(phases, backward=True)
        effect = (fwd_key, fwd_ov) if (fwd_key != here and fwd_ov > bar) else None
        cause = (bwd_key, bwd_ov) if (bwd_key != here and bwd_ov > bar) else None
        # raw overlaps too (regardless of bar) — the edge SHARPNESS of a gap is the contrast
        # between the known side and the missing one (present_ov − absent_ov), symmetric in
        # forward/backward, which the bar-thresholded tuples can't express.
        return {"here": here, "cause": cause, "effect": effect,
                "cause_ov": float(bwd_ov), "effect_ov": float(fwd_ov)}

    def predict(self, phases: np.ndarray) -> tuple[str | None, float]:
        """The next node the causal edges lead to from here — the directed W_asym projection (`_predicted_next`)."""
        _theta, k, o = self._predicted_next(phases)
        return k, o

    def surprise(self, from_phases: np.ndarray, actual_to_phases: np.ndarray) -> float:
        """Causal prediction error ∈ [0,1]: predict the next node from `from` (directed W_asym read), compare
        to what ACTUALLY followed. LOW = the transition followed the learned edge; HIGH = a causal violation. The
        honest signal a GLOBAL field's surprise could not be (one coherence number ≠ specifics)."""
        predicted, _, _ = self._predicted_next(from_phases)
        actual = np.asarray(actual_to_phases, dtype=float) % TWO_PI
        return float((1.0 - np.cos(actual - predicted).mean()) / 2.0)

    # ── composition — superposition (A AND B) + binding (A⊛B = a NEW concept) ──────────
    # The «last piece» (Igor 2026, the wave-algebra chat). belief_core already holds each concept as a
    # phase attractor; these are the OPERATIONS over them. SUPERPOSE = linear interference (several
    # concepts active at once). BIND = FHRR phase binding (Fourier HRR, Plate — for unit-phase vectors,
    # ξ_A+ξ_B): a NEW concept that resembles NEITHER parent yet carries their relation, EXACTLY
    # invertible — the wave act of metaphor (огонь ⊛ идея).
    # The two are ORTHOGONAL: superpose keeps A and B both present; bind FUSES them into one new thing.
    # No external composer / turn_on-API (that would be HAVE-algorithm, against the litmus) — these are
    # PRIMITIVES the DRIFT calls when it holds two distant patterns at once; binding emerges from the wave
    # loop, NOT from REM (which is a graph mechanism, not a wave one).

    def superpose(self, keys, weights=None):
        """Linear superposition Σ wₖ·e^{iξₖ} — the interference pattern of several concepts ACTIVE at
        once. Returns (phases, amplitude): amplitude is the per-oscillator forcing strength — a
        destructive node (≈0) frees that oscillator, a constructive peak pins it (the physical
        интерференция the chat described). Unknown keys are skipped."""
        keys = list(keys)
        if weights is None:
            weights = [1.0] * len(keys)
        composite = np.zeros(self.n, dtype=complex)
        for k, w in zip(keys, weights):
            xi = self._nodes.get(k)
            if xi is not None:
                composite += float(w) * np.exp(1j * xi)
        return np.angle(composite) % TWO_PI, np.abs(composite)

    def bind(self, key_a, key_b):
        """FHRR binding (Fourier Holographic Reduced Representations, Plate) — for PHASE vectors, binding
        is element-wise phase ADDITION (= element-wise product of e^{iξ}): ξ_C = (ξ_A + ξ_B) mod 2π. A NEW
        concept resembling NEITHER parent (a random per-oscillator phase offset), yet EXACTLY invertible —
        the canonical wave-algebra binding, simpler and cleaner than spatial circular convolution which
        loses magnitude on a unit-phase substrate. Метафора: огонь ⊛ идея. Missing key → None."""
        za, zb = self._nodes.get(key_a), self._nodes.get(key_b)
        if za is None or zb is None:
            return None
        return (za + zb) % TWO_PI

    def unbind(self, bound_phases, key_b):
        """Recover A from C = A⊛B: ξ_A = (ξ_C − ξ_B) mod 2π — EXACT for FHRR phase binding (subtract B's
        phase). `decode`/`recognize` then names the recovered parent («развязал метафору»). Missing → None."""
        zb = self._nodes.get(key_b)
        if zb is None:
            return None
        return (np.asarray(bound_phases, dtype=float) - zb) % TWO_PI

    def decode(self, phases, bar: float = 0.25):
        """Which planted concepts a phase field carries — overlap (mean cos) with each node above `bar`.
        «Что сейчас в голове»: reads a superposition (both parents present) or a recovered pattern.
        Returns {key: overlap} sorted desc."""
        if self._node_matrix() is None:
            return {}
        o = self.sims(self._phasor(phases))
        keys = list(self._nodes)
        order = np.argsort(-o)
        return {keys[i]: round(float(o[i]), 3) for i in order if o[i] > bar}

    # ── the CONNECTIONS radial — «what is RELATED», the star's third read ──────────────────────────
    # Recognition settles onto the ONE nearest attractor; cause/effect walk the directed edges. This
    # reads the LATERAL neighbourhood — the concepts a cue phase-OVERLAPS, «what comes to mind» beside
    # what caused it and what follows. A READOUT of the members' overlap (the same store the organ already holds), the
    # wave twin of the graph's cosine retrieval: measured, the phase overlap recovers embedding
    # relatedness as an associative GIST — loose by nature (that IS association), sharper as the field's
    # resolution grows. Precise retrieval stays indexed; this is the mind's «что рядом», not exact RAG.
    def related(self, cue, top_k: int = 5, sigma_k: float = 1.0) -> list:
        """The concepts most RELATED to `cue` — the lateral read. `cue` is a planted concept KEY (its
        neighbourhood), a LIST of keys (their SUPERPOSITION — «what is near ALL of these», a multi-cue
        context query the graph's single-vector cosine cannot do; measured to surface the shared region,
        even soft-analogy: {москва,франция}→париж), or a query EMBEDDING (projected in, the cosine twin).
        Substrate-relative: outliers over the field's OWN overlap distribution (robust median+MAD — a few
        related among many unrelated), not a magic cutoff. Returns [(key, overlap)] desc, cue(s) excluded,
        at most `top_k`; [] under 3 concepts (no distribution to speak against).

        (Linear analogy by phase arithmetic — c+b−a — does NOT survive the tanh/phase projection, measured
        0/6; superposition is the wave's combinational query, arithmetic stays on the raw embedding.)"""
        if isinstance(cue, str):
            xi, exclude = self._nodes.get(cue), {cue}
            if xi is None:
                return []
        elif isinstance(cue, (list, tuple)) and cue and all(isinstance(c, str) for c in cue):
            xi, exclude = self.superpose(cue)[0], set(cue)     # SUPERPOSE the cues → their shared region
        else:
            xi, exclude = self._project(np.asarray(cue, dtype=float)) % TWO_PI, set()
        if len(self._nodes) < 3:
            return []
        others = [(k, float(np.cos(xi - x).mean())) for k, x in self._nodes.items() if k not in exclude]
        if not others:
            return []
        bar = adaptive_resonance_threshold(np.array([o for _, o in others]), sigma_k=sigma_k, robust=True)
        rel = [(k, o) for k, o in others if o >= bar]                     # WHICH are related — raw overlap (the bar)
        # …but a FREQUENTLY-lived concept comes to mind FIRST among them (idea 4): lift the RANK by basin
        # DEPTH (grows when a concept is re-planted with weight ~ frequency), a gentle log — not a takeover.
        # The bar above stays on RAW overlap, so depth reorders, never changes membership; `familiarity`
        # (the absolute «have I met this») reads raw overlap too — frequency must not inflate it.
        rel.sort(key=lambda t: -t[1] * (1.0 + np.log1p(self._depth(t[0]))))
        return [(k, round(o, 3)) for k, o in rel][:top_k]

    def _depth(self, key) -> float:
        """Durable depth of a concept — how often it was re-lived: a chunk's consolidated weight, 0 for a bare word
        (⊗ 09-16: was z†W_sym z / n of the descent's matrix). The wave's carrier of frequency."""
        e = self._durable_chunks.get(str(key))
        return float(e[1]) if e else 0.0

    def familiarity(self, cue) -> float:
        """«Have I met this?» — recognition STRENGTH ∈ [0,1], the honest novelty signal (1 − this = novel).
        1 = a known concept: it pattern-completes onto ITS attractor (one overlap ≈ 1, the rest at the
        field's baseline). 0 = a stranger: it settles onto nothing, every overlap sits at that baseline.

        NOT `related()` — that is substrate-RELATIVE and returns the least-unrelated even for a stranger
        («нет распределения → экстремум», measured to fire on every novel input), so it cannot answer an
        ABSOLUTE «is this close to anything». This asks how far the BEST match stands over the input's OWN
        baseline overlap with the field: a stranger's best barely clears its mean (→0), a known concept's
        towers over it (→1). Substrate-relative to the field's SCALE (baseline + a saturated attractor),
        no absolute cutoff. 0 under 3 concepts — no field to recognise against."""
        if isinstance(cue, str):
            xi = self._nodes.get(cue)
            if xi is None:
                return 0.0
        else:
            xi = self._project(np.asarray(cue, dtype=float)) % TWO_PI
        if len(self._nodes) < 3:
            return 0.0
        ov = np.array([float(np.cos(xi - x).mean()) for x in self._nodes.values()])
        o_max = float(ov.max())
        base = float((ov.sum() - o_max) / (len(ov) - 1))     # the input's own baseline overlap with the field
        return float(np.clip((o_max - base) / (1.0 - base + 1e-9), 0.0, 1.0))

    # ── chunks: an abstraction is the superposition of its members, and it is read by UNFOLDING to them ──
    def _expand_chunk(self, key, _seen=None) -> "list | None":
        """Recursively expand a chunk-slot to its CONCRETE member phases (chunk-of-chunks → … → concretes);
        None if `key` is not a chunk. The recursion keeps abstraction-OVER-abstraction sharp: matching unpacks
        every floor down to specifics (Igor 2026-07-17), never against the blurry top superposition. A `_seen`
        path-guard makes a self-referential chunk key terminate (its member phase stands in for the cycle) —
        the theme-read must never recurse without bound on a nested key."""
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
        """The set of CONCRETE member keys a chunk abstracts (recursively; a concrete returns itself). Lets
        chunking RECOGNISE what an abstraction already covers, so a concrete already folded into a chunk of
        the same cluster is not re-abstracted alongside it (the self-wrap runaway, chunk_runaway_probe)."""
        if _seen is None:
            _seen = set()
        if key in _seen:
            return set()
        _seen.add(key)
        src = self._chunk_src.get(key)
        if not src:
            return {key}                                     # a concrete
        out: set = set()
        for mk, _ in src:
            out |= self._chunk_concrete_keys(mk, _seen)
        return out

    def held_portrait(self):
        """The phase PORTRAIT the working window holds — superposition of every active concept («что
        сейчас в голове целиком»). Returns (phases, amplitude, decode): the composite, its per-oscillator
        forcing, and which concepts read out of it. This is the working-memory state the drift/chat works
        with; it grows as concepts are added and frays as coherence drops (the held-portrait layer above)."""
        keys = [k for k in self.held_keys() if k in self._nodes]     # держимое, не весь словарь базы
        if not keys:
            return None
        phases, amp = self.superpose(keys)
        return phases, amp, self.decode(phases, bar=0.0)

    def coherence(self) -> float:
        """СОБРАННОСТЬ ТОГО, ЧТО ДЕРЖИТСЯ СЕЙЧАС — среднее перекрытие каждого держимого узла с их общим
        портретом. Единица — портрет, в котором все узлы стоят в фазе (одна мысль); около нуля — держимое
        рассыпано, суперпозиция гасит сама себя. Это наблюдаемая МИГА, а не структуры: наблюдатель волны
        читает ею фокус и диссонанс (подъём и обвал над собственной недавней базой), а не абсолютным полом.

        0 при менее чем двух держимых узлах: об одном узле «сошлось ли» не спрашивают — перекрытие с самим
        собой равно единице по построению и сказало бы «фокус» о пустом уме.
        ⊗ 09-15: прежде тем же именем звался параметр порядка Курамото 64 юнитов коры — поле, которое
          двигалось своими собственными частотами и потому давало фокус, когда в уме не было ничего."""
        keys = [k for k in self.held_keys() if k in self._nodes]
        if len(keys) < 2:
            return 0.0
        portrait, _amp = self.superpose(keys)
        zp = np.conj(np.exp(1j * np.asarray(portrait, dtype=float)))
        return float(np.mean([float(np.real(np.exp(1j * self._nodes[k]) * zp).mean()) for k in keys]))

    # ⊗ 09-16: `cycle_completion` (the held portrait SETTLED and read against its nearest attractor — the mouth's
    #   tone) went with the descent; the tone reads the same collectedness the observer reads (`coherence`).

    @property
    def n_nodes(self) -> int:
        return len(self._nodes)

    def _assemble_base(self) -> None:
        """Build the STANDING field once — every earned chunk, every node with a durable link, every directed
        edge. Called when it is missing; a single chunk's arrival, deepening or loss is a delta instead
        (`_base_plant` / `_base_unplant`), a new edge a rank-1 delta (`_base_link_plant`)."""
        self._base_asym = np.zeros((self.n, self.n), dtype=complex)
        self._base_nodes, self._base_w = {}, {}
        # ⊗ 09-16: «рёбра между резидентами» (`_resident_edges`) не писал никто с уходом графа; сами резиденты
        #   (`_resident_nodes`) сняты тем же днём — в базе живёт то, у чего есть связь или чанк.
        for ck, entry in self._durable_chunks.items():          # the EARNED durables survive the window swap
            self._base_plant(ck, entry)
        for k, xi in self._link_nodes.items():                    # узлы, у которых есть связи, — в базе
            if k not in self._base_nodes:
                self._base_nodes[k] = xi
        for (a, b), w in self._durable_edges.items():            # «что за чем», весом
            za, zb = np.exp(1j * self._base_nodes[a]), np.exp(1j * self._base_nodes[b])
            self._base_asym += float(w) * np.outer(zb, za.conj()) / self.n
        np.fill_diagonal(self._base_asym, 0)

    def _base_plant(self, ck: str, entry) -> None:
        """A chunk enters the standing field, or deepens in it — its phases and depth are recorded; the member is
        planted on the next swap (`reset`). ⊗ 09-16: the rank-1 basin in `W_sym` went with the descent."""
        if self._base_asym is None:
            return                                               # nothing assembled yet — it will be, whole
        w = min(float(entry[1]), 1.0)
        xi = np.asarray(entry[0], dtype=float)[: self.n] % TWO_PI
        self._base_nodes[ck], self._base_w[ck] = xi.copy(), w

    def _base_unplant(self, ck: str) -> None:
        """A chunk is forgotten — it leaves the standing field."""
        self._base_nodes.pop(ck, None)
        self._base_w.pop(ck, None)

    def reset(self) -> None:
        """Swap OUT the working window (RAM swap); the standing field STAYS: the directed edges are copied from the
        assembled base, the members are the base's nodes, and the held portrait is re-planted by the caller."""
        if self._base_asym is None or len(self._base_w) != len(self._durable_chunks):
            self._assemble_base()                                # first time, or the durables changed unseen
        self.W_asym = self._base_asym.copy()
        self._nodes = dict(self._base_nodes)
        self._node_mat = None
        for ck, entry in self._durable_chunks.items():
            if ck not in self._hold_phases:
                self._chunk_src[ck] = list(entry[2])

    def touch(self, key: str) -> bool:
        """ВОСПРИЯТИЕ ДЕРЖИТ УЗЕЛ В ОКНЕ: удержание освежается до полного без пересадки, углубления и заряда — это не
        событие (вход узла в окно), а продолжение того же перцепта. ⊗ 42: публикация места каждый кадр через
        `accrete_window` осыпала всё окно с частотой кадров, углубляла узел места на +0.3 за кадр стояния, заряжала
        держимое покадрово и рушила матрицу узлов. False — узла в окне нет: нужен вход (`accrete_window`)."""
        k = str(key)
        if k not in self._hold:
            return False
        self._hold[k] = 1.0
        return True

    def accrete_window(self, items, fray: float = 1.0, decay: float = 0.85, drop: float = 0.2,
                       capacity: int = 7, chunk_min: int = 3, charge: float = 0.0) -> None:
        """Working-memory accretion (Igor 2026-06-22) — the window is NO LONGER reset per input; it
        ACCRETES into a held phase PORTRAIT. `items` = (key, phases) currently RESONANT (this input's RAG
        hits): their hold weight refreshes to 1. Everything else DECAYS (× decay^fray): a coherent
        continuation (fray≈1) barely frays the portrait, a hard topic-jump (fray>1) осыпает it fast.
        Concepts whose hold falls below `drop` are FORGOTTEN (drop out → «забыл, о чём говорили»).

        BOUNDED by ABSTRACTION-CHUNKING (Igor 2026-06-22) — when held CONCRETES exceed `capacity` SHARP
        slots, the AGED (low-weight) excess that forms a coherent cluster is COMPRESSED into ONE chunk-slot
        = its superposition (the abstraction). Breadth SURVIVES: the chunk resonates FOR its theme and
        decodes back to its members. Overflow→noise (царь-прогон held 47-122 → the theme read
        collapsed) is closed by ABSTRACTING UP (Miller chunking), NOT by dropping — «положить столько же
        абстракций, прибавка широты». Capacity = Miller sharp budget; the cluster bar is substrate-relative.
        The surviving held set (+ residents) is re-planted into W — working memory, not a per-input reset."""
        f = max(1.0, float(fray))
        for k in list(self._hold):
            self._hold[k] *= decay ** f                          # everything decays…
        for it in items:
            key, phases = str(it[0]), it[1]
            # …an INPUT refreshes to full hold; a step of thought carries the energy it came with — (key, phases, hold):
            #   energy is transported along the edge, never created by it, so a bout of thought drains by the same decay
            #   that frays everything else and stops by itself (09-16: the walk used to refresh its step to 1 and never stopped)
            w = float(it[2]) if len(it) > 2 else 1.0
            self._hold_phases[key] = np.asarray(phases, dtype=float) % TWO_PI
            self._hold[key] = max(self._hold.get(key, 0.0), w)
        for k in [k for k, w in self._hold.items() if w < drop]:
            self._hold.pop(k, None)                               # forgotten — out of the portrait
            self._hold_phases.pop(k, None)
            self._chunk_src.pop(k, None)                          # a forgotten chunk drops its expansion too
        # ⊙⊙⊙ ЗАРЯД ЗНАЧИМОГО МОМЕНТА ИДЁТ ПО ВСЕМУ ПОРТРЕТУ, В МЕРУ УДЕРЖАНИЯ (Igor 07-27, волновая
        # картинка: «текущее — гребень; прошлое — место, через которое гребень прошёл, но до нуля ещё не
        # опустилось; при этом гребень поднимает и будущее постепенно»). Заряд получало только то, что
        # обновилось В ЭТОТ момент, то есть один гребень, — и «помнишь всю минуту ДО того, как чуть не
        # влетел» было невозможно. А эта минута физически ЗДЕСЬ: хвост держится в окне затухающим весом,
        # и длина у него теперь правильная (релаксация читает состояние). Поэтому behavioral tagging —
        # не отдельный механизм: сильный момент заряжает портрет в меру того, насколько что держится.
        # Гребень полной мерой, хвост сколько от него осталось, осыпавшееся — ничего; поднятое впереди
        # по `W_asym` входит в окно на общих правах и заряжается так же.
        _mc = float(charge)                                      # значимость момента говорит вызывающий: событие мира
        if _mc > 0.0:
            for _k, _w in self._hold.items():
                self._charge[_k] = self._charge.get(_k, 0.0) + _mc * float(_w)
        self._chunk_aged(capacity, chunk_min)                    # abstract the aged excess UP into chunk-slots
        self.reset()                                             # the standing field…
        for key, phases in self._hold_phases.items():            # …then the held portrait is planted on top
            self.plant_node(key, phases)

    def _chunk_aged(self, capacity: int, chunk_min: int) -> None:
        """Compress the AGED coherent excess of working memory into chunk-slots (abstractions). Keep the
        top-`capacity` concretes by hold weight SHARP; among the aged tail, repeatedly take the DENSEST
        coherent cluster (mutual resonance > mean+σ — substrate-relative) of size ≥ `chunk_min` and replace
        it with ONE superposition node = its abstraction. Breadth survives (the chunk resonates + decodes to
        members via the graph); held stays bounded by ABSTRACTING UP, not dropping. RECURSIVE — a chunk is
        itself eligible, so an aged cluster of sub-chunks compresses into a chunk-of-chunks (abstraction over
        abstraction, Igor 2026-07-17); `_chunk_src` carries members for the recursive «разворот» to concretes."""
        if chunk_min <= 0:
            return                                               # окно без абстракции: слова держатся и осыпаются, но не сворачиваются
        for _ in range(self.n):                                  # compress until held is back under capacity
            concretes = sorted(
                ((self._hold.get(k, 0.0), k) for k in self._hold_phases),   # chunks included → recursion
                reverse=True)
            if len(concretes) <= capacity:
                return
            aged = [k for _, k in concretes[capacity:]]          # the low-weight tail (out of sharp focus)
            if len(aged) < chunk_min:
                return
            # ⊗⊗⊗⊗ ЧАНК ИЗ ОДНОГО ЧАНКА НИЧЕГО НЕ АБСТРАГИРУЕТ, а `chunk_min=1` его делал. Свежий
            # чанк ложится обратно в `_hold`, на следующем обороте оказывается «состаренным хвостом»
            # сам себе и заворачивается ещё раз: мерено — 66 durables на 33 события, вложенность 2, и
            # при `capacity=0` это уходило до 2177 и роняло процесс `RecursionError`. Обёртка не несёт
            # ни одного нового члена (`_chunk_concrete_keys` у неё те же), то есть это чистая трата.
            # ⊙ Абстракция есть суперпозиция НЕСКОЛЬКИХ; один член — это он сам, и виток спирали от
            #   такого не делается (`docs/wave-operations.ru.md`, «Абстракция и иерархия»).
            if len(aged) == 1 and str(aged[0]).startswith("chunk:"):
                return
            # ⊙ 09-13 (роадмап 37, Игорь: «повтор ⊕ суперпозиция — абстракции из слов должны работать»). У органа с
            # СО-УДЕРЖАНИЕМ (слова) хвост окна — не один со-активный набор: там лежат слова последнего предложения и
            # чанки прежних, и без разбора всё это заворачивалось в чанк-в-чанке на каждом предложении (глубина =
            # числу предложений, чтение — муть). Хебб здесь есть ассоциация, а не соседство по хвосту: чужой чанк
            # входит в новую абстракцию, только если его члены стоят рядом с новыми словами; иначе он держится сам
            # по себе и осыпается. У органов без со-удержания (места, вещи) хвост заворачивается, как прежде.
            if self._durable_assoc:
                held_chunks = [k for k in self._hold_phases if str(k).startswith("chunk:")]
                aged_c = [k for k in aged if not str(k).startswith("chunk:")]
                # ⊙ ПОВТОР УГЛУБЛЯЕТ, А НЕ ЗАВОРАЧИВАЕТ: состарившиеся слова, которые держимый чанк уже покрывает
                # (то же предложение сказано снова, или ход мысли вернул его слова), суть та же звезда, сложившаяся
                # ещё раз — её бассейн углубляется (LTP «2 дня подряд → устойчивее»), слова уходят как избыточные
                covered_all: set = set()
                for ck in held_chunks:
                    mem = self._chunk_concrete_keys(ck)
                    again = [k for k in aged_c if k in mem]
                    if again and len(again) >= 0.5 * len(mem):
                        # ⊙ 09-14: состарившиеся члены отпускаются БЕЗ углубления чанка — старение предложения не есть
                        #   его повтор; повтор узнаётся на точке (`close_sentence` → `_lay_chunk`, тождество набора)
                        self._hold[ck] = max(self._hold.get(ck, 0.0), max(self._hold.get(k, 0.0) for k in again))
                    covered_all |= set(again)
                if covered_all:
                    for k in covered_all:
                        self._hold.pop(k, None)
                        self._hold_phases.pop(k, None)
                    continue                                      # хвост изменился — пересчитать
                old_chunks = [k for k in aged if str(k).startswith("chunk:")]
                fresh_c = [k for k in aged if not str(k).startswith("chunk:")]
                # хаб (служебное слово) стоит рядом со всем и сцепил бы любые два чанка — связь считается только
                # между не-хабами: кластеризация ВСЕЙ звезды слова ниже средней выдаёт хаб (тот же гейт, что у темы)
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
            # ⊙⊙ NO MEMBERSHIP TEST — what survived the decay TOGETHER is already the coactive set.
            # There used to be one: build the tail's mutual-resonance matrix and keep whoever cleared
            # mean+σ. Two things were wrong with it. It asked who is EXCEPTIONAL, which is the wrong
            # question for a cluster (a cluster is who is mutually close), and on a UNIFORM tail —
            # what a still camera produces, every frame a copy — the spread collapses, the bar lands
            # on the mean, and NOBODY clears it: 0 of 20 pairs, so a perfect cluster was rejected for
            # being perfect and a static scene laid no view at all. Asking «who belongs» instead
            # (mean−σ) scores identically to asking nothing, which is the tell: the test was a second
            # filter on a selection the window had already made. Hebb's selection is the coactivity,
            # and `fray` is what decides where one view ends — not a bar over the survivors.
            phs = [self._hold_phases[k] for k in aged]
            mkeys = list(aged)
            # BIOLOGY — recognise, don't re-wrap. A concrete already covered by a CHUNK member of this SAME
            # cluster is REDUNDANT (its abstraction is held) — DROP it, don't re-abstract «chunk:c6|c7» + c6,c7
            # into «chunk:c6|c7|chunk:c6|c7» every accrete (chunk_runaway_probe: _chunk_src grew unbounded,
            # depth ≈ #accretes → theme-read mud). Dropping the dup SHRINKS held (bounded WM), then we re-
            # evaluate the tail; a genuine super-chunk (distinct sub-chunks / fresh concretes) carries no
            # redundancy → compressed as before, so real chunk-of-chunks still forms.
            covered: set = set()
            for k in mkeys:
                if str(k).startswith("chunk:"):
                    covered |= self._chunk_concrete_keys(k)
            redundant = [k for k in mkeys if not str(k).startswith("chunk:") and k in covered]
            if redundant:
                for k in redundant:
                    self._hold.pop(k, None)                       # the abstraction already holds it — let the dup go
                    self._hold_phases.pop(k, None)
                continue                                          # held shrank; re-evaluate the aged excess
            self._lay_chunk(mkeys, phs)

    def _lay_chunk(self, mkeys, phs) -> str:
        """ПОЛОЖИТЬ ЧАНК — суперпозицию членов `mkeys` с фазами `phs` — в окно (члены уходят из удержания, чанк держит их
        весом самого сильного), с «разворотом» (`_chunk_src`) и долговременной консолидацией (тождество набора / резонанс).
        Один закон для трёх писателей: состарившийся хвост (`_chunk_aged`), предложение на точке (`close_sentence`), чанк из
        чанков. Возвращает ключ долговременного чанка — свой или тот, в который слился."""
        composite = np.zeros(self.n, dtype=complex)
        for ph in phs:
            composite += np.exp(1j * ph)                     # the abstraction = superposition of members
        # ⊗⊗ PLANTING THE ABSTRACTION AS A RESIDUAL TOO — built both ways, measured, NOT kept.
        # The symmetry argument is sound (the READ was a residual against the habitual, so the two sides of
        # the comparison live in different representations) and the route's order margin over its
        # shuffle does not care: 1.19× asking-only → 1.08× subtracting the running mean outright
        # (the city collapsed to SIX places, returns 25% → 47%; the bare percentage rose to 82%,
        # which is what a permutation does with six nodes — the control is printed for exactly this)
        # → 1.22× projecting the shared DIRECTION out (scale-free, so it survives the magnitude
        # mismatch between a window of seven weighted members and a composite of ~3 unit ones).
        # 1.19 → 1.22 is nothing, and the composition paid for it: places minted on the last lap
        # 6% → 19%, surviving a lap 95% → 90%. A change that does not move the claim and destabilises
        # what works does not stay.
        # ⊘ What this does NOT close: the read being a residual is a clear gain (37% → 43% against
        # a 36% shuffle). It is the PLANT side that has no honest form yet.
        chunk_key = "chunk:" + "|".join(sorted(str(k) for k in mkeys))
        chunk_w = max(self._hold.get(k, 0.0) for k in mkeys)
        member_phases = [ph.copy() for ph in phs]            # keep the specifics for «разворот»
        for k in mkeys:
            self._hold.pop(k, None)
            self._hold_phases.pop(k, None)
        self._hold[chunk_key] = chunk_w
        self._hold_phases[chunk_key] = np.angle(composite) % TWO_PI
        self._chunk_src[chunk_key] = list(zip(mkeys, member_phases))   # (member key, phases) — recursively expandable
        # CONSOLIDATE — a forming chunk is RECOGNISED by RESONANCE against the durable set (plant-then-
        # match: the SAME theme re-abstracted even if its member set drifted — chunks form from varying
        # aged clusters, so an EXACT key rarely recurs). A resonant match deepens that durable's basin (LTP,
        # «2 дня подряд → устойчивее»); else it's a fresh abstraction → register; evict the weakest over
        # the cap (unimportant отмирает). phase_memory-style weight accretion, ported to the neocortex.
        # The match bar is the basin's OWN WIDTH, not a constant: a chunk IS the superposition of
        # its members, so how tightly they sit on it is the natural «how close counts as the same»
        # — a candidate is that abstraction when it falls inside the basin the members themselves
        # define. The old fixed 0.5 held only while the corpus was text concepts; on a sensory
        # stream two DIFFERENT city streets resonate ~0.53, so the bar sat under the noise, every
        # forming chunk matched the first durable, and ONE view ate a whole route (carla_view_
        # stream_probe: 1 view over 341 m, recognition at chance). Substrate-relative, per the
        # house rule that a threshold comes from the substrate's own distribution.
        # ⊙⊙ THE BASIN WIDENS WITH EXPERIENCE. Its width starts as the spread of the members that
        # built it — but those are CONSECUTIVE samples, ~0.98 apart, while the same scene met again
        # later sits near 0.80: a bar read off frame-jitter is far tighter than how much a thing
        # actually varies between encounters, so nothing is ever re-recognised. A durable therefore
        # REMEMBERS the width at which it has accepted, and every acceptance widens it — the
        # tolerance is learned from meetings, not assumed. (Same shape as phase_memory's weight
        # accretion, which this block already borrows for depth.)
        # Two ways in, and they cover the two regimes:
        #   · INSIDE the learned width — a duplicate, or a variation this basin already admits;
        #   · an unambiguous OUTLIER among the durables — a revisit the basin has NOT learned yet.
        # The outlier clause alone was tried and failed: consecutive chunks are near-duplicates, so
        # half the distribution is the candidate's own siblings and a cluster of duplicates HIDES
        # ITSELF, driving the bar to ~1.0. It works only BECAUSE the width clause keeps the durable
        # set deduplicated. With no distribution yet, the floor disables the outlier clause and the
        # conservative width alone decides — a wrong MERGE is unrecoverable (one view ate a whole
        # route), a wrong SPLIT costs a slot a later meeting can still deepen.
        cph = self._hold_phases[chunk_key]
        own = min(float(np.cos(cph - np.asarray(p)).mean())
                  for _, p in self._chunk_src[chunk_key])
        best_k, best_res = None, own
        # ⊙⊙ MATCH ONLY WITHIN THE SAME HIERARCHY LEVEL. A chunk-of-chunks (its members are chunks) is
        # NOT a re-visit of a floor-1 chunk it superposes: superpose(животные,растения,еда) resonates
        # with «животные» above its width, so the matcher would DEEPEN «животные» and the L2 abstraction
        # «существа» would never crystallise (spiral_recursion_probe: L2 stuck in held over 6 reps, the
        # spiral read but did not climb). A rung and the rung above it are distinct — compare like with
        # like (members-are-chunks vs members-are-concretes).
        cand_l2 = any(str(mk).startswith("chunk:") for mk, _ in self._chunk_src[chunk_key])
        dks = [d for d, e in self._durable_chunks.items()
               if any(str(mk).startswith("chunk:") for mk, _ in e[2]) == cand_l2]
        if self.merge_by == "identity":
            # the SAME members in the same places, or nothing — a lexicon deepens a word it has
            # met before and registers a new one otherwise; it never lets a neighbour absorb it
            dks = []
            if chunk_key in self._durable_chunks:
                best_k, best_res = chunk_key, 1.0
            else:
                # тот же набор с точностью до случайного слова (ход мысли подсовывает в окно слово со стороны):
                # тождество набора есть доля общих членов, не строка ключа — созвучием суперпозиций слов сравнивать
                # нельзя (общий компонент кодов даёт 0.3 между чужими предложениями при баре 0.35)
                mine = set(self._chunk_concrete_keys(chunk_key))
                for dk, entry in self._durable_chunks.items():
                    theirs = {m for m, _ in entry[2] if not str(m).startswith("chunk:")}
                    if not theirs or not mine:
                        continue
                    # ⊗ 37 (09-13 вечер): тождество «новое покрывает старое» (доля СТАРЫХ членов в новом наборе) с
                    #   ростом чанка членами построено и снято: чанк, сцепившийся с любым следующим предложением по
                    #   со-удержанию через реплики, покрывался всегда — первый чанк разговора съедал все дальнейшие
                    #   (тема стала первой репликой, держимые чанки вложились до глубины 3). Тождество — доля ОБЩИХ
                    #   членов в объединении: та же тема, сказанная другими словами, темой не узнаётся — её узнал бы
                    #   повтор СЛОВА, которого без словоформ (39) и «он/она» нет.
                    j = len(mine & theirs) / len(mine | theirs)
                    if j > 0.5 and j > best_res:
                        best_k, best_res = dk, j
        if dks:
            sims = np.array([float(np.cos(cph - self._durable_chunks[d][0]).mean()) for d in dks])
            bi = int(sims.argmax())
            rest = np.delete(sims, bi)
            matched = sims[bi] >= self._durable_chunks[dks[bi]][3]
            if not matched and rest.size >= _ADAPTIVE_MIN_SAMPLES:
                # ⚠ hard_floor is a FLOOR ON THE RETURNED THRESHOLD, not an under-sampled
                # fallback — passing anything high here silently pins the bar above every
                # candidate and the clause never fires (it cost two rounds to notice). The
                # under-sampled case is gated by `rest.size` instead, so a young durable set
                # is judged by the conservative width alone.
                matched = sims[bi] >= adaptive_resonance_threshold(
                    rest, sigma_k=_DURABLE_OUTLIER_K, hard_floor=0.0, robust=True)
            if matched:
                best_k, best_res = dks[bi], float(sims[bi])
        if best_k is not None:
            # RECOGNISED → deepen the basin (LTP). Keep phases + src STABLE: refreshing them to each latest
            # instance accretes nesting (durable maxDepth 16→24 on a long drift — a durable-side runaway).
            # An abstraction is STABLE — recognition strengthens it, it does not restructure it.
            self._durable_chunks[best_k][1] += _DURABLE_CHUNK_DEEPEN
            self._base_plant(best_k, self._durable_chunks[best_k])   # the standing field deepens with it
            # …and re-read the basin's width from the SPREAD of what it has accepted.
            # ⊙⊙ THE COMPARATOR. `best_res` is the residual this merge was accepted at, and the
            # code used to throw it away. It is an error signal: measured against ground-truth
            # position on a driven route, merges that landed on the WRONG place carry a
            # residual 1.7-2.5 pooled sd above the ones that landed right (r = +0.62…+0.75
            # across merge rates). That is CA1's job — compare what was predicted against what
            # arrived — and the quantity was already in hand.
            # ⚠ It replaces a RATCHET. `width = min(width, res)` only ever opened, so ONE
            # distant merge widened the basin permanently and the next distant one widened it
            # again — «one view eats the world» with extra steps, and this project has been
            # bitten by exactly that shape before (a forecast that only moved down → «tired»
            # forever). Mean − σ over the accepted set recovers: a run of good merges pulls the
            # width back in, and a single outlier cannot pry it open for good.
            acc = self._durable_chunks[best_k][4]
            acc.append(best_res)
            if len(acc) > _DURABLE_ACCEPT_MEMORY:
                acc.pop(0)
            a = np.asarray(acc, dtype=float)
            self._durable_chunks[best_k][3] = float(a.mean() - a.std())
        else:
            self._durable_chunks[chunk_key] = [cph.copy(), _DURABLE_CHUNK_INIT,
                                               list(self._chunk_src[chunk_key]), own, [own]]
            self._base_plant(chunk_key, self._durable_chunks[chunk_key])
        return best_k if best_k is not None else chunk_key

    def close_sentence(self, items) -> "str | None":
        """ТОЧКА КЛАДЁТ ПРЕДЛОЖЕНИЕ ЧАНКОМ — суперпозицией его слов — тут же, а не когда оно состарится (09-14, Игорь:
        «предложение кладётся как чанк, внутри него слова»): слова остаются в резком окне, пока держатся, чанк держит их
        сверху. От чанка предыдущего предложения к этому ложится «что за чем» ТЕМ ЖЕ законом, что между словами, —
        несимметричная часть связи `W_asym`, долговременно (ночь спускает, повтор углубляет): по ней мысль ходит между
        предложениями (`next_of` среди чанков) и читается тема разговора (`chunk_chain`). Одно слово чанком не бывает."""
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
            self._hold[key] = 1.0
            self._hold_phases[key] = ph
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
        """Фазы чанка по ключу: долговременные, держимые или узла базы — где он ещё есть."""
        entry = self._durable_chunks.get(str(key))
        if entry is not None:
            return np.asarray(entry[0], dtype=float)
        ph = self._hold_phases.get(str(key))
        if ph is None:
            ph = self._link_nodes.get(str(key))
        return None if ph is None else np.asarray(ph, dtype=float)

    def chunk_chain(self, depth: int = 24) -> list:
        """ЦЕПЬ ПРЕДЛОЖЕНИЙ — от последнего чанка назад по «что за чем» среди чанков, отдана в порядке разговора.
        Чтение, не ход: усталость узлов сохраняется и восстанавливается, но ВНУТРИ чтения ход утомляет пройденное —
        повтор предложения замыкает цепь в кольцо, и от повторённого чанка назад ведут два ребра: уставшая ветвь
        уступает свежей, и обход достаёт обе (переигровка с усталостью — тот же закон, что у хода мысли)."""
        saved = None if self._adapt is None else self._adapt.copy()
        if saved is not None:
            self._adapt = np.ones_like(saved)                     # чтение начинается со свежего поля, не с усталости хода
        cur, out = self._last_chunk, []
        while cur is not None and len(out) < int(depth):
            out.append(cur)
            cur, _ = self.next_of(cur, backward=True, adapt=True)
        if saved is not None and self._adapt is not None and self._adapt.shape == saved.shape:
            self._adapt = saved
        seen: set = set()
        chain = []
        for k in reversed(out):                                   # в порядке разговора, каждый чанк один раз
            if k not in seen:
                seen.add(k)
                chain.append(k)
        return chain

    def freshness(self, key) -> float:
        """Насколько узел ещё не устал ∈ [0.5, 1] — та же величина, что входит в чтение (`_node_adapt`)."""
        keys = list(self._nodes)
        try:
            i = keys.index(str(key))
        except ValueError:
            return 1.0
        return float(self._node_adapt(len(keys))[i])

    def tire(self, key) -> None:
        """Шаг сделан — победитель устаёт (присутствие утомляет; чтение без шага не утомляет)."""
        keys = list(self._nodes)
        try:
            i = keys.index(str(key))
        except ValueError:
            return
        a = np.zeros(len(keys))
        a[i] = 1.0
        self._adapt_nodes(a)

    def _read_among(self, theta, cands, adapt: bool = True) -> tuple:
        """Оседание чтением среди `cands`: перекрытие × свежесть узла; `adapt` — победитель устаёт (ход), иначе чтение."""
        if self._node_matrix() is None or not cands:
            return None, 0.0
        keys = list(self._nodes)
        o = self.sims(self._phasor(theta)) * self._node_adapt(len(keys))
        cs = set(cands)
        o = np.where(np.array([k in cs for k in keys]), o, -np.inf)
        i = int(np.argmax(o))
        if not np.isfinite(o[i]) or o[i] <= 0.0:
            return None, 0.0
        if adapt:
            a = np.zeros(len(keys))
            a[i] = 1.0
            self._adapt_nodes(a)
        return keys[i], float(o[i])

    def container_of(self, key, adapt: bool = True) -> tuple:
        """ВВЕРХ: чанк, внутри которого стоит узел, — оседание среди чанков-контейнеров (перекрытие суперпозиции с членом ×
        свежесть; слово в трёх предложениях — три контейнера, выбирает то, что свежее)."""
        xi = self._nodes.get(str(key))
        if xi is None:
            return None, 0.0
        cands = [c for c in self._nodes if str(c).startswith("chunk:") and str(key) in self._chunk_concrete_keys(c)]
        return self._read_among(xi, cands, adapt=adapt)

    def member_of(self, key, adapt: bool = True) -> tuple:
        """ВНИЗ: свежий член чанка — оседание среди его членов от фаз суперпозиции."""
        xi = self._nodes.get(str(key))
        if xi is None:
            return None, 0.0
        cands = [m for m, _ in (self._chunk_src.get(str(key)) or []) if m in self._nodes]
        return self._read_among(xi, cands, adapt=adapt)

    def chunk_members(self, key: str) -> list:
        """The member keys folded into a chunk-slot — ONE level of «разворот». Empty for a concrete. For a
        chunk-of-chunks these are sub-chunk keys (recurse for deeper, or `_expand_chunk` straight to the
        concrete phases). Reads `_chunk_src` — the exact membership the chunk was built from."""
        src = self._chunk_src.get(str(key))
        return [mk for mk, _ in src] if src else []

    def chunk_name(self, key: str) -> "str | None":
        """The NAME a durable chunk has earned, or None while it is still a nameless metawell. A named
        chunk is a rung on the spiral: it reads out as ONE word instead of a member list, so it can enter
        the next floor's superposition as an element (docs/wave-operations.ru.md, «Абстракция и иерархия»)."""
        return self._chunk_names.get(str(key))

    def name_gate(self, chunk_key: str, name_phases: np.ndarray, sigma_k: float = 1.5,
                  n_rand: int = 48) -> "tuple[bool, float, float]":
        """The WAVE GATE on an S2-PROPOSED name (name_resonance_probe: S2 generates, the wave gates). A
        name is accepted only when it fits the metawell above how a TYPICAL known word does — honest-by-
        construction, the place_says_itself rule made mechanical: the word is read OFF the result, never
        asserted into it. Its job is to catch an S2 MISFIRE, not to judge aesthetics.

        Two design choices the probes forced:
          · SHARP, not blurry — resonance is measured against the members (the unfolded concretes), NOT
            the superposition-metawell. Averaging phases is «муть» (wave-operations); a name resonates
            with the SPECIFICS it names. Mean over members = sharp matching.
          · a REAL-WORD control, not random phases — an unrelated WORD resonates ~0.1-0.18 (embeddings
            share structure), while random phases resonate ~0 and scale as 1/√n, so a random-phase bar
            collapses in a large belief and lets any word through (measured: bar +0.056 at n=256). The
            control is the field's OTHER known concepts — how a typical word sits on these members — with
            this chunk's own members excluded (a member fits trivially: the ceiling, not a control). Bar =
            mean+kσ. Random phases are only the cold-start fallback (< 3 other concepts known).
        Returns (fits, resonance, bar)."""
        src = self._chunk_src.get(str(chunk_key))
        if not src:
            return False, 0.0, 0.0
        # a member is represented by what it IS in the field: a NAMED sub-chunk by its NAME-phase (so an L2
        # name matches word-against-word with the floor-1 names, exactly as the read-out climbs through the
        # rungs), an unnamed member by its own phase. Without this an L2 name is matched against the blurry
        # superpose-of-superposes and the signal vanishes (measured: right and control names both ~0.13).
        member_phs = [self._chunk_name_ph.get(str(mk), np.asarray(mp, dtype=float)) for mk, mp in src]
        nph = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI

        def fit(ph):                                          # SHARP: mean resonance with the members
            return float(np.mean([float(np.cos(ph - np.asarray(mp)).mean()) for mp in member_phs]))

        res = fit(nph)
        # exclude EVERYTHING under this chunk from the control, RECURSIVELY — its direct members AND, for a
        # chunk-of-chunks, the concretes of its sub-chunks. Else a sub-chunk's own members (собака under the
        # «животные» rung of an L2) sit in the control, resonate high with the metawell, and inflate the bar
        # so no abstract L2 name can pass (measured: bar +0.279, every candidate rejected). A name is judged
        # against words OUTSIDE the abstraction, never against its own parts at any depth.
        excluded = self._chunk_concrete_keys(str(chunk_key)) | {str(mk) for mk, _ in src}
        ctrl = [fit(np.asarray(v, dtype=float))                      # the field's OTHER known words (those with a link)
                for k, v in self._link_nodes.items() if str(k) not in excluded]
        if len(ctrl) >= 3:
            a = np.asarray(ctrl)                             # how a TYPICAL known word fits these members
        else:                                                # cold start — random-phase floor
            rng = np.random.default_rng(self._seed)
            a = np.array([fit(rng.uniform(0, TWO_PI, self.n)) for _ in range(n_rand)])
        bar = float(a.mean() + sigma_k * a.std())
        return res > bar and res > 0.0, res, bar

    def name_chunk(self, key: str, name: str, name_phases: np.ndarray,
                   sigma_k: float = 1.0) -> bool:
        """Give a durable chunk a name IF it passes `name_gate`. The name is stored as a read-off label,
        NOT written into the chunk key (which stays the member-address «chunk:…|…»): place_says_itself —
        merging discovers sameness, the name is read off the result. Returns True if the name took."""
        fits, _res, _bar = self.name_gate(key, name_phases, sigma_k=sigma_k)
        if fits and str(key) in self._durable_chunks:
            self._chunk_names[str(key)] = name
            self._chunk_name_ph[str(key)] = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI
        return fits

    def rem_downscale(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """REM synaptic homeostasis (Tononi SHY; Igor «ночью связи ослабевают при сне»). Every consolidated
        basin — chunk-abstraction AND concept — WEAKENS by `factor`, global and gentle («не терять сильно за
        ночь»): what the day deepened (high weight) stays above `floor`, the rarely-active sinks below and
        ATROPHIES. Two days of use → survives; a one-off day sinks. Wave-native REM consolidation replacing the
        graph replay_touches path (belief узнаёт + кристаллизует сам). Returns the pruned keys. Called from REM."""
        pruned: list = []
        for store in (self._durable_chunks,):
            for k in list(store):
                # ⊙⊙⊙ ГЛУБОКОЕ РАСПАДАЕТСЯ МЕДЛЕННЕЕ (Igor 07-27: «сильные знания живут долго, за десять
                # ночей не должны совсем умереть; умирает в основном то, что было днём, либо прошло
                # очень много времени»). Ослабление было ОДИНАКОВЫМ для всех, то есть чистая экспонента:
                # мерено — даже твёрдый бассейн 6.0 умирал к седьмой ночи, а через десять не оставалось
                # ничего. Это и есть системная консолидация: чем глубже след, тем меньше он зависит от
                # хрупкого хранилища. Показатель берётся из собственных величин органа (вес против
                # порога), новой константы нет: свежее дневное сыпется за пару ночей, твёрдое теряет
                # проценты и держится годами, а уходит только когда его очень долго не проживают.
                store[k][1] = downscaled(store[k][1], factor, floor)
                # ⊙⊙ НОЧЬ ТРАТИТСЯ ТАМ, ГДЕ РЕШАЕТ ИСХОД. Ослабление выше — глобальное и правильное
                # (SHY), но поддержка шла ВЕРШИНЕ, которая выживет и так, а у порога не поддерживали
                # никого. В биологии наоборот: шпиндели вытягивают промежуточное по силе, потому что
                # сильное удержится само. Здесь добор идёт заряженным — тем, что было прожито в
                # значимый момент, — и только пока они у порога: доля добора падает по мере того, как
                # бассейн от порога уходит. Незаряженный слабый след гибнет, как гиб: ночь, спасающая
                # всё подряд, сохранила бы шум.
                q = float(self._charge.get(k, 0.0))
                if q > 0.0:
                    # ⚠ Добор ПИКОМ У ПОРОГА, а не «чем слабее, тем больше»: первая формула давала
                    # тем больше, чем ниже след, и спасала шум, а пограничных не вытягивала (мерено:
                    # 0.12 выжил, 0.25 умер). Ночь решает исход ровно у порога — глубоко внизу она
                    # уже не спасёт, наверху не нужна.
                    _f = max(float(floor), 1e-9)
                    near = max(0.0, 1.0 - abs(store[k][1] - _f) / _f)
                    store[k][1] += q * _f * near
                    self._charge[k] = q * float(factor)           # заряд и сам тает за ночь
                if store[k][1] < float(floor):
                    del store[k]
                    self._chunk_names.pop(k, None)               # a pruned chunk loses its name (use-it-or-lose-it)
                    self._chunk_name_ph.pop(k, None)
                    pruned.append(k)
        self._edge_w = None
        for links, arrow in ((self._durable_edges, "→"), (self._durable_assoc, "↔")):   # связи — тем же законом
            for e in list(links):
                w = downscaled(links[e], factor, floor)
                if w < float(floor):
                    del links[e]
                    pruned.append(f"{e[0]}{arrow}{e[1]}")
                else:
                    links[e] = w
        alive = {k for e in list(self._durable_edges) + list(self._durable_assoc) for k in e}
        for k in [k for k in self._link_nodes if k not in alive]:   # узел без единой связи уходит из базы
            del self._link_nodes[k]
        self._assoc_nb = {}
        for a, b in self._durable_assoc:
            self._assoc_nb.setdefault(a, set()).add(b)
            self._assoc_nb.setdefault(b, set()).add(a)
        self._base_asym = None           # sleep re-weighted EVERY edge and basin — the standing field is re-assembled
        # ⊙ WHAT DIED IS NAMED, not just counted: an abstraction rarely lives alone — a place is a node
        # in a route, a word sits in a succession — and whoever holds those edges has to hear about it,
        # or the graph keeps pointing at a well that is no longer there.
        return pruned

    def held_keys(self) -> list:
        """Concepts currently held in working memory, by descending hold weight («что держится в уме»)."""
        return [k for k, _ in sorted(self._hold.items(), key=lambda t: -t[1])]

    def mass(self) -> float:
        """Сумма всего, что ночь спускает: рёбра, звёзды, чанки, концепты — доля ядра в давлении сна."""
        return float(sum(self._durable_edges.values()) + sum(self._durable_assoc.values())
                     + sum(float(e[1]) for e in self._durable_chunks.values()))


    # ── persistence — only the RESIDENT self-core is durable; the working window is ephemeral
    # (reloads from the graph on the next context), so W is NOT saved (smaller bundle, RAM-model honest).
    def to_dict(self) -> dict:
        # ⊙⊙ The CONSOLIDATED layer is durable across a RELOAD, not just a within-session reset()
        # (Igor 07-23: «chunk of chunks должно сохраняться»). The old bundle saved only the resident
        # self-core, on the bet that the wave rebuilds its abstractions from the GRAPH — but a
        # chunk-of-chunks is a wave-native crystallisation (a place, a letter form, a self-learned
        # identity) with NO graph text behind it, so it could not be rebuilt and was simply lost at
        # every session boundary. `chunk_persistence_probe` measured it on plain concepts: 4 chunks
        # recognising their theme at +0.94 → 0 after reload. A self-learned abstraction that vanishes
        # at a boundary was never really learned. So the earned durables persist too. `_chunk_src` is
        # NOT saved separately — its members ride in each durable's entry[2], and reset() restores it.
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
            # a named metawell is a spiral rung — its name must outlive the reload alongside its body
            # (same gap the 07-24 audit closed for the body: «existing ≠ persisted»).
            "chunk_names": dict(self._chunk_names),
            "chunk_name_ph": {k: np.asarray(v).tolist() for k, v in self._chunk_name_ph.items()},
            "last_chunk": self._last_chunk,
            "merge_by": self.merge_by,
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
            # Restore the consolidated layer BEFORE reset() — reset() re-plants each durable chunk
            # into W and rebuilds `_chunk_src` from its members (entry[2]), so the abstraction is
            # not just present but WORKS (recognises its theme) the moment the core loads.
            inst._durable_chunks = {
                k: [np.asarray(v[0], dtype=float), float(v[1]),
                    [(str(mk), np.asarray(mp, dtype=float)) for mk, mp in v[2]],
                    float(v[3]), [float(x) for x in v[4]]]
                for k, v in d.get("durable_chunks", {}).items()
            }
            # names ride alongside — only for chunks that actually reloaded (a stale name has no body)
            inst._chunk_names = {str(k): str(v) for k, v in d.get("chunk_names", {}).items()
                                 if str(k) in inst._durable_chunks}
            inst._chunk_name_ph = {str(k): np.asarray(v, dtype=float)
                                   for k, v in d.get("chunk_name_ph", {}).items()
                                   if str(k) in inst._durable_chunks}
            inst._last_chunk = d["last_chunk"]
            inst.reset()                                  # rebuild W from resident + durable chunks
        except Exception:
            swallowed()                                          # corrupt/old bundle → empty core, relearns
        return inst
