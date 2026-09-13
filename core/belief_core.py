"""BeliefCore — the wave form of the neocortex: relational/causal memory as an oscillatory attractor net.

A node = a planted phase attractor (a word coded by the movement of its own sound, a place, a thing); a causal
edge = an asymmetric transition between attractors (`W_asym`, «what follows what»); co-holding in one sentence =
a symmetric cross-term (`W_sym`). Nothing teaches it from outside any more (⊗ 09-12: the symbolic graph is gone):
what is lived often enough crystallises here, the night downscales what is not.

Distinct from `cortical_resonator`, which is the GLOBAL coherence of the MOMENT (focus/ignition — «has a
thought settled now»), transient, content-free. BeliefCore is the STABLE predictive structure: it
recognises a state (pattern completion onto the nearest attractor) and predicts the next (asymmetric
edge), i.e. a generative world-model in phase space — what the cortical resonator structurally COULD NOT
be (random dense W + EMA-to-cos → one global basin; proven in scripts/causal_mechanism_probe.py).

Mechanism (Hopfield principle, Nobel 2024, in phase form — Hoppensteadt-Izhikevich):
  · node:   z = e^{iξ};  W_sym += z z^†   (Hermitian outer-product → ξ becomes a fixed-point attractor)
  · edge:   W_asym += z_to z_from^†         (drives toward `to` when the field sits at `from`)
  · settle: θ̇_i = Im(z̄_i (W_sym z)_i) + λ·Im(z̄_i (W_asym z)_i)   — SMALL step (dt-like), so the field
            settles into an attractor instead of overshooting (the gain lesson from the causal probe).

gain/λ are dt-like integration scales; recognition uses a substrate-relative overlap. The `bar`
(settle-convergence / decode floor, 0.5/0.25) is fixed by design — it tests ONE overlap against a single
reached attractor, with no candidate distribution to take mean+kσ over (unlike recall/resonance sites,
which ARE substrate-relative). A fixed convergence floor, not a magic recall cutoff.
"""
from __future__ import annotations

import numpy as np

from core.phase_memory import _ADAPTIVE_MIN_SAMPLES, adaptive_resonance_threshold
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

# Concept consolidation (stage 3a, Igor 2026-07-17) — a CONCEPT often ACTIVE in the held portrait crystallises
# into the RESIDENT self-core, downscaled at REM (same LTP + homeostasis as chunks, on concretes). The resident
# is read from the WAVE (held-activity), NOT graph replay_touches — belief узнаёт + КРИСТАЛЛИЗУЕТ сам, completing
# scaffold→atrophy. The graph stays store · RAG-grounding · confidence · teacher (its own roles, kept). A concept
# nid is a STABLE key → exact-key deepen (no resonance-match — unlike a chunk, whose key varies with its members).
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
_DURABLE_CONCEPT_DEEPEN = 0.3    # per held-activation (LTP)
_DURABLE_CONCEPT_INIT = 0.3


class BeliefCore:
    SETTLE_EPS = None                    # шаг оседания по умолчанию — свой (`_settle`); проба оси ε ставит свой

    def __init__(self, n_units: int = 256, gain: float = 0.1, seed: int = 42,
                 merge_by: str = "resonance", mind: "BeliefCore | None" = None):
        self.mind = mind                                          # чьё удержание мысли соперничает с оседанием здесь (None — своё)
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
        self.W_sym = np.zeros((self.n, self.n), dtype=complex)    # planted nodes (Hermitian)
        self.W_asym = np.zeros((self.n, self.n), dtype=complex)   # directed causal edges
        self._nodes: dict[str, np.ndarray] = {}                   # key → ξ (to name what's recognised)
        self._resident_nodes: dict[str, np.ndarray] = {}          # self-core — survives reset() («кто я в RAM»)
        self._resident_edges: list[tuple[str, str]] = []          # causal edges among residents
        self._R: np.ndarray | None = None                         # embedding→N projection (lazy, by seed)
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
        self._track_theta: np.ndarray | None = None               # standing field of `track` — «где я сейчас»
        self._habit_z: np.ndarray | None = None                   # running mean of the superposed company
        self._chunk_src: dict[str, list] = {}                     # chunk key → [(member key, phases)] (recursive «разворот»)
        self._durable_chunks: dict[str, list] = {}                # chunk key → [phases, weight, src] — CONSOLIDATED, survives reset
        self._durable_concepts: dict[str, list] = {}              # concept nid → [phases, weight] — held-activity → WAVE resident (3a)
        self._chunk_names: dict[str, str] = {}                    # durable chunk key → its NAME (a word read OFF the metawell, S2-proposed + wave-gated) — the spiral's rung
        self._chunk_name_ph: dict[str, np.ndarray] = {}           # durable chunk key → its name's phase (so an upper rung matches word-against-word with the names below it)
        # ⊙⊙ WHAT DOES NOT CHANGE PER FIXATION IS NOT REBUILT PER FIXATION. `reset()` used to zero W and
        # re-plant every resident and every earned chunk — one outer product each — and it runs on EVERY
        # accreted unit, so laying a word cost O(vocabulary): measured 43 ms at one word against 736 ms at
        # ninety, while RECOGNISING one stayed flat (11 → 17 ms). A page is then quadratic and a book is
        # impossible — the wall the reading arc kept hitting as «не влезает в бюджет». W is a SUM of rank-1
        # terms, so the standing part is held assembled and only DELTAS are applied to it (a new chunk, a
        # deepened basin, a forgotten one). Exact arithmetic, not an approximation — same W.
        self._base_sym: np.ndarray | None = None                  # residents ⊕ every durable chunk, assembled
        self._base_asym: np.ndarray | None = None
        # ЗАРАБОТАННЫЕ ДОЛГОВРЕМЕННЫЕ РЁБРА — парная ассоциация (периринальная/энторинальная кора):
        # «вещь → слово» пережившее свап окна. Узлы-концы входят в базу вместе с ребром.
        self._durable_edges: dict[tuple[str, str], float] = {}     # (from, to) → вес: «что за чем», хеббовское
        self._durable_assoc: dict[tuple[str, str], float] = {}     # (a, b), a < b → вес: со-удержание в одном предложении
        self._assoc_nb: dict[str, set] = {}                        # узел → соседи по со-удержанию (звезда, читается прямо)
        self._link_nodes: dict[str, np.ndarray] = {}               # фазы концов рёбер и ассоциаций — по разу на узел
        self._base_nodes: dict[str, np.ndarray] = {}              # what the assembled base has planted
        self._proj_key = None                                     # memo of the last projection (input bytes → phases)
        self._proj_val = None
        self._node_mat = None                                     # planted nodes as one matrix (competition, readout)
        self._node_mat_n = None
        self._adapt = None                                        # per-node awakeness (relay's repetition suppression)
        self._adapt_f = None
        self._base_w: dict[str, float] = {}                       # chunk key → the DEPTH it is planted at

    # ── embedding projection (the organ is its own adapter: embedding → N phases) ──
    def hold_strength(self) -> float:
        """Насколько мысль держит ум сейчас — сильнейшее удержание окна; оно и соперничает с восприятием."""
        return max(self._hold.values()) if self._hold else 0.0

    def _project(self, embedding) -> np.ndarray:
        """Fixed random projection embedding → N phases ∈ [0,2π). Unit-norm input so R@e ~ N(0,1) and
        tanh spans the range (probe belief_core_probe: under-scaled input collapses all concepts to π).
        R is seed-deterministic — survives a restart without being saved.

        float32 + a one-slot memo: with the ~12k-d foveal features the float64 matmul read ~25MB
        per call (9ms on the profile) and the SAME vector projects twice per thick tick
        (recognition → plant). Same seed stream, precision far under any attractor basin."""
        e = np.asarray(embedding, dtype=np.float32)
        e = e / (np.linalg.norm(e) + 1e-9)
        if self._R is None or self._R.shape[1] != e.shape[0]:
            self._R = (np.random.default_rng(self._seed + 1)
                       .standard_normal((self.n, e.shape[0])).astype(np.float32))
        key = e.tobytes()
        if self._proj_key == key:
            return self._proj_val.copy()
        out = ((np.tanh(self._R @ e) + 1.0) * np.pi).astype(float)
        self._proj_key, self._proj_val = key, out
        return out.copy()

    # ── planting (the graph teaches) ────────────────────────────────────────
    def plant_node(self, key: str, phases: np.ndarray, weight: float = 1.0) -> None:
        """Plant a concept as a fixed-point attractor (outer-product Hebb). `weight` scales the
        basin DEPTH — a strongly-held concept (weight→1) is a deep well, a weakly-held one
        (weight→0) shallow, easy to displace. Default 1.0 (a fresh / resident concept)."""
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        z = np.exp(1j * xi)
        self.W_sym += weight * np.outer(z, z.conj()) / self.n
        np.fill_diagonal(self.W_sym, 0)
        self._nodes[key] = xi.copy()
        self._node_mat = None                                     # node set changed → competition cache stale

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
        """СО-УДЕРЖАНИЕ a↔b — симметричный хеббовский перекрёстный член W_sym: слова, стоявшие в одном
        предложении, тянут друг друга. Это звезда слова (docs/relational-topology 06-23: центр ↔ периферия,
        папа ↔ {мама, сын}), выросшая в самом поле, а не в графе: `company` читает её по весам, тема окна —
        по тому, что выступает из привычной компании. `durable=(ka, kb)` — долговременно, весом: повтор пары
        углубляет, ночь спускает тем же законом, что рёбра."""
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
        self.W_sym += weight * (np.outer(za, zb.conj()) + np.outer(zb, za.conj())) / self.n
        np.fill_diagonal(self.W_sym, 0)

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
                z = np.exp(1j * xi)
                self._base_sym += np.outer(z, z.conj()) / self.n
                np.fill_diagonal(self._base_sym, 0)
                if k not in self._nodes:                         # и читается сразу, не после свапа
                    self._nodes[k] = xi.copy()
                    self.W_sym += np.outer(z, z.conj()) / self.n
                    np.fill_diagonal(self.W_sym, 0)
                    self._node_mat = None
        za, zb = np.exp(1j * self._base_nodes[a]), np.exp(1j * self._base_nodes[b])
        if symmetric:
            self._base_sym += w * (np.outer(za, zb.conj()) + np.outer(zb, za.conj())) / self.n
            np.fill_diagonal(self._base_sym, 0)
        else:
            self._base_asym += w * np.outer(zb, za.conj()) / self.n
            np.fill_diagonal(self._base_asym, 0)

    # ── dynamics ────────────────────────────────────────────────────────────
    def _settle(self, theta: np.ndarray, steps: int, lam: float = 0.0,
                backward: bool = False, amp: "np.ndarray | None" = None,
                target: "np.ndarray | None" = None, mu: float = 0.0,
                eps: "float | None" = None) -> np.ndarray:
        """Gradient descent on the phase-Hopfield energy; small step = settle, not overshoot.
        drive normalised by the planted-node count so the step stays scale-stable as the core grows.
        `backward=True` drives along the transposed causal edges (W_asym† = effect→cause) — the SAME
        learned edge run in reverse, so we can ask «what CAUSED this» as well as «what FOLLOWS».

        `amp` — optional per-oscillator forcing (superpose's 2nd return): the drive is scaled by
        amp/max, so a FREED oscillator (destructive-interference node, amp≈0) is held loose while a
        PINNED one settles — a held superposition keeps its «two meanings at once» structure instead
        of collapsing to the deepest single well. None → ones (a single percept carries no interference
        structure; recognition settles exactly as before).

        `target` / `mu` — a TOP-DOWN EXPECTATION: a phase pattern the settle is pulled toward with strength
        `mu` (`mu·sin(target − theta)`), the active-inference prior. On an AMBIGUOUS percept the pull tips
        the settle to the expected attractor; on a CLEAR one the bottom-up energy dominates and the pull is
        overridden — the brain corrects «прЯвет», not a sharp signal. mu=0 → recognition exactly as before."""
        theta = np.asarray(theta, dtype=float).copy()
        scale = 1.0 / max(1, len(self._nodes))
        w_asym = self.W_asym.conj().T if backward else self.W_asym
        if amp is None:
            gate = 1.0
        else:
            a = np.asarray(amp, dtype=float)
            gate = a / (a.max() + 1e-12)
        tgt = None if target is None or not mu else np.asarray(target, dtype=float)[: self.n]
        # ⊙⊙⊙ INHIBITION — the field's missing NEGATIVE half (Igor 07-26: «это операция над полем, не
        # фича — иначе бы у человека не родилось»). Both terms of this settle ATTRACT: every planted
        # node digs its own basin and they all pull at once, so the field BLENDS instead of choosing.
        # Measured on a bare core: driven with a mix of two nodes it settles holding BOTH (+0.622 and
        # +0.635, while an uninvolved third sits at +0.061) — it can reject what is not driven and
        # cannot choose between what is. Without that, exclusivity has no physics: one attractor
        # cannot hold the field against another, so «смотрю в книгу, вижу фигу» is unreachable.
        # The winner SILENCES the rest: each node's presence is its overlap with the field, and every
        # node at or below the AVERAGE presence has its pull subtracted back out. No constant — the
        # bar is the field's own mean, so a lone percept keeps its full pull (nothing to lose to) and
        # a genuine tie stays a tie until one side grows.
        # ⊘ Subtracted rather than replacing the matrix drive on purpose: `W_sym` also carries the
        # assembled base (residents ⊕ durable chunks) that `_nodes` does not list, and those basins
        # must keep pulling exactly as before.
        _M = self._node_matrix()
        _last_a, _ev = None, 0.0      # _ev — точность свидетельства (см. прайор ниже)
        for _ in range(steps):
            z = np.exp(1j * theta)
            drive = np.imag(np.conj(z) * (self.W_sym @ z))
            if _M is not None:
                o = (_M.conj() @ z) / self.n              # each node's presence in the field
                a_raw = np.abs(o)
                # ⚠ Fatigue enters the COMPARISON, not the winner's strength afterwards: this rank is
                # all-or-nothing, so a tired leader that is still ranked first keeps the field and the
                # runner-up stays fully subtracted (measured — the stream sat on A for all nine rounds
                # and a six-round hold changed nothing). Weighing presences by awakeness first is what
                # lets a rested rival actually TAKE the field.
                a = a_raw * self._node_adapt(len(a_raw))
                # ⊙⊙⊙ ONE FIELD FOR THOUGHT AND PERCEPTION (Igor 07-26). Until now a thought and a
                # percept could not displace each other: what thinking HOLDS lives as hold-weights in
                # the substrate's own belief core, while perception settles in the seven separate
                # recognisers — different fields, so no competition was possible and «смотрю в книгу,
                # вижу фигу» had nothing to be made of. What is held enters here as ANOTHER RIVAL, in
                # the same comparison, not as a gate above it: if the mind is holding something more
                # strongly than this view is present, the view does not win the field and nothing
                # crystallises — the frame is still SEEN (the fast half never asked this field), it
                # simply does not become a percept.
                # ⊘ Zero unless the runtime sets it, so a bare organ competes exactly as before.
                mind = float((self.mind if self.mind is not None else self).hold_strength())
                # …against its STRONGEST RIVAL, not against the average: two co-active nodes both
                # stand above the mean, so a mean-bar silences only the uninvolved and leaves the
                # blend exactly as it was (measured: +0.622/+0.635 unchanged). Lateral inhibition is
                # each against the best of the others — the top one keeps a positive margin and
                # everyone else goes to zero, which is what makes a small lead grow into a decision.
                if a.size >= 2:
                    top2 = np.partition(a, -2)[-2:]
                    rival = np.where(a >= top2[1], top2[0], top2[1])
                else:
                    rival = np.zeros_like(a)
                if mind > 0.0:
                    rival = np.maximum(rival, mind)     # …the held thought is one of the rivals
                # ⊙окно ЗАМЕРА `eps` — ОДНА ОСЬ, НА КОТОРОЙ ЛЕЖАТ ОБА ПОЛЯ ДОМА. Поле пути и поле
                # понятий отличаются не решателем, а тем, СКОЛЬКО путей доживает до ответа:
                #     ε → 0    выживает ОДИН          лучевой предел (Ферма), минимум единствен
                #     ε → ∞    выживают ВСЕ           сумма по путям (Фейнман), интерференция
                # Поле доступности прошло эту ось СНИЗУ ВВЕРХ (`softmin_ε`, ε = λ/v — время, за
                # которое фронт проходит ширину тела) и выиграло полосу. Здесь ось та же, только
                # ходом сверху вниз: `s` есть доля тяги, ПЕРЕЖИВШАЯ соперничество.
                # ⚠ `None` — сегодняшнее правило БИТ В БИТ (запас победителя над сильнейшим
                #   соперником). Число — семейство `exp((a − a_max)/ε)`. Ручка ЗАМЕРА, не орган.
                # ⭐⭐⭐⭐ ЗАПАС — ЧТЕНИЕ, А НЕ ТЯГА, И РАЗВЕДЕНЫ ОНИ ЗАМЕРОМ. Здесь стояло
                # `s = (a − соперник)/a` НА ОБЕ РАБОТЫ: и «насколько решительно поле выбрало»
                # (точность свидетельства ниже), и доля тяги, которую победитель сохраняет. Узкая
                # победа остаётся победой, а поле при ней еле тянуло. Мерено на 33 буквах через
                # шрифт, 15 сидов ПАРНО: полная тяга победителя **78.8% против 75.4%**, разница
                # +3.4% ±3.2, t = +4.14 на 14 ст.св., лучше на десяти сидах и ХУЖЕ НИ НА ОДНОМ.
                # ⊙ Это ровно закон дома «одно число не делает две работы» — и он же объясняет,
                #   почему всякая правка запаса раньше тянула за собой чужое.
                margin = np.clip(a - rival, 0.0, None) / (a + 1e-12)
                if eps is not None:      # ⊙окно ЗАМЕРА: ось «сколько путей доживает» целиком
                    s = (np.ones_like(a) if eps >= 1e6
                         else np.exp((a - a.max()) / max(float(eps), 1e-9)))
                else:
                    s = (a >= a.max()).astype(float)      # ЛУЧ: победитель тянет полностью
                # ⊗ ДИФФУЗИЯ ЭТУ РАБОТУ НЕ ЗАБИРАЕТ — построена, мерена, откачена (07-27). Гипотеза
                # была, что усталость лишь подменяет отсутствующее расплывание поля, и что температура
                # (та же `1 − Q`, которой субстрат уже правит язык) даст передачу сама. Не даёт: при
                # T=0.3 и T=0.6 с выключенной усталостью поток залипает на первом аттракторе все 12
                # раундов — ровно как при T=0 — а чистое узнавание уже начинает сыпаться (1.000 → 0.996).
                # Причина физическая: шум СИММЕТРИЧЕН, бассейн возвращает фазы обратно, и выбить
                # состояние можно лишь температурой порядка глубины ямы, которая уничтожает сам код
                # (крамерсовский побег). Усталость работает потому, что АДРЕСНА: слабеет именно тот,
                # кто держит. Не пере-пробовать в этой форме.
                # …and FATIGUE, which is not a new mechanism either: it is the relay's own repetition
                # suppression (`_relay_attend`) asked of a node instead of a modality. There, a channel
                # carrying only ROUTINE adapts toward HALF_SATURATED and a surprise restores it. Here the
                # routine is HOLDING STILL: a node whose presence stops changing is no longer news, so its
                # pull halves and whatever is rising can take the field — and the moment it is displaced
                # its presence changes again and it recovers. Inhibition alone is a lock; this is what
                # turns the lock into «идёшь, смотришь на предметы, они не резонируют, медленно
                # перетекают». Adaptation is updated once per settle (it is a rate over TIME, not over
                # the integration steps of one percept).
                s = s * self._node_adapt(len(a))
                _last_a = a_raw                           # RAW presence tires a node, not its weighted rank
                # …и ТОЧНОСТЬ СВИДЕТЕЛЬСТВА — насколько РЕШИТЕЛЬНО поле выбирает. Запас победителя над
                # сильнейшим соперником уже нормирован в [0,1], то есть это готовая π правдоподобия:
                # 1 = один аттрактор держит поле безраздельно, 0 = никто не победил (см. прайор ниже).
                _ev = float(margin.max()) if margin.size else 0.0   # ⊙ ЧТЕНИЕ — запас, не тяга
                losers = _M.T @ (o * (1.0 - s))           # the pull of everything that did NOT win
                # ⚠ БЕЗ повторного деления на n: `o` уже нормировано, и W_sym·z = Σ z_k·o_k —
                # первая версия делила поправку ещё раз и была в n раз слабее самой тяги (числа
                # не менялись вовсе: +0.622/+0.635 до и после).
                drive = drive - np.imag(np.conj(z) * losers)
            if lam and w_asym.any():
                drive = drive + lam * np.imag(np.conj(z) * (w_asym @ z))
            if tgt is not None:
                # ⊙⊙⊙⊙ ТОЧНОСТНОЕ ВЗВЕШИВАНИЕ — у ожидания НЕТ и не должно быть абсолютной силы.
                # Предиктивное кодирование (Фристон) даёт долю прогноза как π_прогноза /
                # (π_прогноза + π_свидетельства): она ограничена единицей ПО ПОСТРОЕНИЮ и не зависит
                # ни от размера ядра, ни от числа концептов. Нейробиология реализует это как ГЕЙН на
                # клетках ошибки (ACh/NA крутят усиление, а не подмешивают вход) ⇒ операция —
                # ПЕРЕРАСПРЕДЕЛИТЬ привод, а не долить энергии. И физика поля говорит то же: settle
                # есть спуск по энергии, а член в целевой точке — яма, чья глубина имеет смысл только
                # ОТНОСИТЕЛЬНО соседних; поэтому любое абсолютное число уезжает, когда ядро растёт.
                # ⊗ Мерено, три опоры перепробованы и ни одна не годится: деление на len(nodes) (прайор
                # испаряется с опытом — на зрелом ядре нужна сила 1.5, а вызывающие передают
                # уверенность из [0,1] ⇒ сработать не может НИКОГДА) · масштаб по средней силе поля
                # (окно то же самое, не покупает ничего) · масштаб по хватке победителя (хуже: гаснет
                # уже при 32 концептах). Абсолютной шкалы здесь нет — есть только отношение.
                # ⇒ `mu` читается как ТОЧНОСТЬ ПРОГНОЗА ∈ [0,1] (та самая уверенность, которую и
                # передают), `_ev` — точность свидетельства, и обе половины контракта выходят САМИ:
                # чёткий перцепт даёт _ev → 1, доля прогноза падает, восходящее побеждает; ничего не
                # выиграло поле — _ev → 0, и решает ожидание.
                _w = float(mu) / (float(mu) + _ev) if (mu or _ev) else 0.0
                _ref = float(np.abs(drive).mean())
                drive = (1.0 - _w) * drive + _w * _ref * np.sin(tgt - theta)
            theta = (theta + self.gain * drive * scale * gate) % TWO_PI
        if _M is not None and _last_a is not None:
            self._adapt_nodes(_last_a)
        # ⊗ «закристаллизовалось ли вообще» (`_settled_won`) снято 09-09: двоичный знак вырожден
        #   (мерено: 100% оседаний при разбросе 0), а его единственный читатель — проба занятости
        #   поля — ушёл со слотом сырых мод. Градация живёт в `_ev` ниже.
        # ⊙⊙⊙ …и НАСКОЛЬКО решительно, а не только «хоть кто-нибудь». `_ev` уже считается каждый
        # шаг как точность свидетельства для прайора (запас победителя над сильнейшим соперником,
        # нормирован в [0,1] ПО ПОСТРОЕНИЮ) — и до сих пор наружу отдавался только его ЗНАК.
        # ⊗ Мерено: знак ВЫРОЖДЕН — на 12-24 посаженных узлах поле выигрывает в 100.0% оседаний при
        # разбросе 0.0000, то есть как различитель он не существует. Величина без распределения
        # ничего не сообщает; градация — сообщает.
        # ⊘ ЧИТАТЕЛЯ У ЭТОГО ОКНА СЕЙЧАС НЕТ. Оно заводилось под оператор расщепления, а та линия
        # закрыта замером (`docs/differentiation.ru.md`): живого вместилища, у которого два
        # считывания устойчиво требуют разного преобразования, в субстрате не нашлось. Величина
        # держится потому, что она и есть носитель «тесно», и вернётся с новым вместилищем.
        self._settled_ev = _ev   # ⊙окно: решительность оседания наружу
        return theta

    def _node_matrix(self):
        """Planted nodes as one (N × n) complex matrix, so competition costs one matmul per step
        instead of a loop. Rebuilt only when the node set changes — the same lazy-cache shape
        `phase_memory._shape_group` uses. None while nothing is planted (nothing to compete)."""
        keys = self._nodes
        if not keys:
            return None
        if self._node_mat_n != len(keys) or self._node_mat is None:
            self._node_mat = np.exp(1j * np.stack([keys[k] for k in keys]))
            self._node_mat_n = len(keys)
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
        accumulates and fades: `f ← 0.99·f + a`, the same decaying-scale idiom `_relay_attend` uses for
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
        """`among` — read the field out over ONE POPULATION instead of every planted node. The settle is
        untouched: every basin still pulls, because the members ARE the evidence. Only the readout is
        asked of the rung being questioned — the same shape as `_predicted_next`, which settles on the
        blended field and then reads W_asym cleanly.
        ⊙⊙⊙ Without it a rung cannot be read at all where its own members are planted beside it: the
        place a car is in is a chunk over the things held in the window, and the superposition of those
        things sits nearer THEM than the chunk built over them. Measured — asked 985 times, a known
        place came back 108 (11%), and the other 89% named a held object and were thrown away."""
        M = self._node_matrix()
        if M is None:
            return None, -1.0
        keys = list(self._nodes)
        o = np.real(M.conj() @ np.exp(1j * np.asarray(theta, dtype=float))) / self.n   # = mean cos(θ − ξ)
        if among is not None:
            mask = np.array([k in among for k in keys])
            if not mask.any():
                return None, -1.0
            o = np.where(mask, o, -np.inf)
        i = int(np.argmax(o))
        return keys[i], float(o[i])

    def recognize(self, phases: np.ndarray, steps: int = 80,
                  expect: "str | None" = None, mu: float = 0.0) -> tuple[str | None, float]:
        """Pattern completion: settle from `phases` (nodes only), return the nearest node + overlap.
        `expect` (a known node key) + `mu` add a top-down expectation pull toward that concept — the
        active-inference prior (biases an ambiguous percept, overridden by a clear one)."""
        target = self._nodes.get(expect) if expect else None
        settled = self._settle(np.asarray(phases, dtype=float) % TWO_PI, steps, target=target, mu=mu,
                               eps=self.SETTLE_EPS)
        return self._nearest(settled)

    def track(self, phases: np.ndarray, amp: "np.ndarray | None" = None,
               steps: int = 80, among=None) -> tuple[str | None, float]:
        """WHERE THE FIELD IS NOW — recognition as a STANDING state nudged by CHANGE, not recomputed.

        `recognize` answers «what is this percept» from scratch: it seeds the settle with the percept
        and relaxes, so two consecutive near-identical inputs are two independent draws and can land in
        different basins. That is the right operation for a QUESTION asked once. It is the wrong one for
        a stream, and the difference was measured on the driven route: the place a car is in was re-derived
        every frame and lived a median of THREE frames, 47% of visits ≤2 — the succession built on it was
        chatter, and its order carried no more information than a shuffle of the same places (5% vs 4%).

        Igor 07-29: «оно каждый раз считается заново, а мы во многих местах начинали считать что
        ИЗМЕНИЛОСЬ в волне, вместо обсчёта каждого. Зрение у человека тоже — достраивает картинку на
        основе active inference и саккад, но мониторит только изменения в кадре.» So the field KEEPS its
        phase between calls and the percept enters as a top-down-shaped pull whose strength is `change`:
        nothing new in the window → no pull, the field simply relaxes deeper into the basin it is already
        in («узнал место — и каждый тик НЕ спрашиваешь, новое это или нет»); the company turns over →
        the pull grows and carries the field out. Hysteresis is then PHYSICS, not a rule: no bar to tune,
        no «don't switch unless», and `change` is a quantity the caller already computes (how much of the
        held set is new — the same number that frays the window).

        Returns the nearest node + overlap, like `recognize`; `among` reads the answer out over one
        population (see `_nearest`). `reset` drops the standing field."""
        p = np.asarray(phases, dtype=float) % TWO_PI
        if self._track_theta is None or self._track_theta.shape != p.shape:
            self._track_theta = p.copy()                  # first look — the field starts at the percept
        # ⊙⊙⊙ WHAT PUSHES IS THE UNEXPLAINED, NOT THE INPUT (Igor 07-29: «поиск мест — это не нахождение
        # аттрактора каждый раз, это гуляние по sym»). `change` — the share of the window that is new —
        # pushed the state EVERY frame regardless of whether the place it is standing in already accounts
        # for what is seen, so the field never fell into a basin at all: it named a place on 95% of asks
        # at an overlap of 0.484, wandering the ridges between attractors and calling whichever slope was
        # marginally nearer. Measured consequence — the A→B→A returns are between places laid a MEDIAN OF
        # 46 m apart: not two halves of one place arguing, a state that is nowhere.
        # Predictive coding says what the drive should be: not the percept but the RESIDUAL. A place that
        # accounts for the window has nothing to correct, so the state stays; a window full of things this
        # place does not contain pushes hard and carries it out. Standing then costs nothing and moving
        # requires the world to stop being explained — a walk, not a re-derivation. No constant enters:
        # the quantity is the field's own overlap with where it already is.
        _cur, _ = self._nearest(self._track_theta, among=among)
        _xi = self._nodes.get(_cur) if _cur is not None else None
        mu = 1.0 if _xi is None else max(0.0, 1.0 - float(np.cos(p - _xi).mean()))
        self._track_theta = self._settle(self._track_theta, steps, amp=amp, target=p, mu=mu)
        return self._nearest(self._track_theta, among=among)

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
        where we are (W_sym), then take ONE directed step along the edges (backward → W_asymᵀ = incoming edge =
        cause). Reading the directed part alone is why a phase-twin — an abstraction that merely sits NEAR a
        chain node — cannot intercept the causal answer: it carries no directed edge, so it projects to ~0 here
        even at full basin weight (scratchpad/topology_read_probe). «Рядом» (W_sym) and «за чем» (W_asym) are the
        symmetric and directed parts of the ONE field W; recognition/drift SUPERPOSE both (settle), a MEASUREMENT
        reads its component cleanly. Returns (predicted_phases, key, overlap): overlap is the normalised
        projection zₖ†(W z)/n — an attractor reached by an edge → ~1, a node with no edge → ~0, so the caller's
        bar reads absence as «no cause/effect» (the gap). Was a settle+_nearest walk that blended W_sym in and
        let a phase-neighbour hijack the causal read (the mixing the загадка names)."""
        raw = np.asarray(from_phases, dtype=float) % TWO_PI
        start, ov0 = self._nearest(raw)
        if start is None or ov0 < 0.9:
            anchored = self._settle(raw, 60, lam=0.0)                   # recognise: where am I (W_sym)
            start, _ = self._nearest(anchored)
        else:
            anchored = raw          # ⊙ известный узел и есть «где я» (38): оседание уводило всякий вход в самую глубокую
            #                         яму, и её преемники («тогда», «горе») читались следствием чего угодно
        v = (self.W_asym.conj().T if backward else self.W_asym) @ np.exp(1j * anchored)       # one DIRECTED step
        pred = np.angle(v) % TWO_PI
        M = self._node_matrix()
        if M is None:
            return pred, None, -1.0
        keys = list(self._nodes)
        o = np.real(M.conj() @ v) / self.n                                                    # normalised projection zₖ†(W z)/n
        o = o * self._node_adapt(len(keys))                                                   # усталость входит в сравнение: петля выдыхается
        o = o * self._edge_specificity(start, keys, backward)                                 # хаб делится на свою звезду (38)
        for i, k in enumerate(keys):                                                          # чанк своих рёбер не имеет —
            if k == start or str(k).startswith("chunk:"):                                     # его суперпозиция перехватила бы чтение
                o[i] = -np.inf
        i = int(np.argmax(o))
        if np.isfinite(o[i]) and o[i] > 0.0:
            pred = self._nodes[keys[i]] % TWO_PI          # ждало — прочитанный УЗЕЛ, а не сумма всего, куда ведут рёбра (38)
        return pred, keys[i], float(o[i])

    def next_of(self, key) -> tuple:
        """Что обычно следует за ИЗВЕСТНЫМ узлом — один направленный шаг `W_asym` от его собственных фаз, без
        оседания (узел уже узнан: это он); усталость входит в сравнение, чанки не читаются. (ключ|None, проекция)."""
        xi = self._nodes.get(str(key))
        M = self._node_matrix()
        if xi is None or M is None:
            return None, 0.0
        v = self.W_asym @ np.exp(1j * xi)
        keys = list(self._nodes)
        o = np.real(M.conj() @ v) / self.n
        o = o * self._node_adapt(len(keys))
        o = o * self._edge_specificity(str(key), keys, False)     # хаб делится на свою звезду (38)
        for i, k in enumerate(keys):
            if k == str(key) or str(k).startswith("chunk:"):
                o[i] = -np.inf
        i = int(np.argmax(o))
        if not np.isfinite(o[i]) or o[i] <= 0.0:     # ни одно ребро не несёт ничего — шага нет (38)
            return None, 0.0
        a = np.zeros(len(keys))                      # шаг есть присутствие: пройденный узел устаёт, петля из двух
        a[i] = 1.0                                   # слов выдыхается сама (без оседания усталость не копилась —
        self._adapt_nodes(a)                         # мерено: «и → дедлайны → и → …» 300 тактов подряд)
        return keys[i], float(o[i])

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
        honest signal the broken `cortical_resonator.cross_time_surprise` could not be (global field ≠ specifics)."""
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

    def stands_out(self, keys, weights=None, rate: float = 0.02):
        """WHAT STANDS OUT OF THE HABITUAL COMPANY — the superposition minus the stream's own running
        mean of it, subtracted in the COMPLEX SUM, where the subtraction means something.

        ⊙⊙⊙ This is the third place the same physics is applied, and by now it is the physics of this
        scene rather than a trick: measured, the object address separates a thing from a stranger 0.277
        RAW and 1.022 as a residual, the place layout 0.165 raw and 0.896 as a residual. In a city the
        shared part overwhelms the distinguishing part, so anything compared before the habitual is
        removed sits at 0.8-0.97 and decides nothing. The place read was the one comparison still made
        raw — a window overlaps its best place chunk at 0.485, half-alike always, ranking correct
        (95% recognised, 95% surviving a lap) and the MARGIN thin, so the answer flips between places
        laid 35-46 m apart.
        ⚠ It has to happen in the complex sum, NOT in the phases: subtracting a constant from phases
        leaves cos(θi−θj) untouched — a no-op, measured when the place half first got its suppression.
        Here the habitual cancels amplitude where it is present, which is also why the result carries a
        REAL amplitude for `_settle`'s `amp` gate: the oscillators the habitual silenced are freed
        rather than pinned, exactly what that gate is for.
        `rate` is the same memory the object and view halves already keep (~50 looks); its length was
        measured both ways there — slower stops the residual being about HERE."""
        ph, amp = self.superpose(keys, weights)
        z = np.asarray(amp, dtype=float) * np.exp(1j * np.asarray(ph, dtype=float))
        w = self._habit_z
        self._habit_z = z.copy() if (w is None or w.shape != z.shape) else (1.0 - rate) * w + rate * z
        r = z - self._habit_z
        return np.angle(r) % TWO_PI, np.abs(r)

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
        M = self._node_matrix()
        if M is None:
            return {}
        o = np.real(M.conj() @ np.exp(1j * np.asarray(phases, dtype=float))) / self.n
        keys = list(self._nodes)
        order = np.argsort(-o)
        return {keys[i]: round(float(o[i]), 3) for i in order if o[i] > bar}

    # ── the CONNECTIONS radial — «what is RELATED», the star's third read ──────────────────────────
    # Recognition settles onto the ONE nearest attractor; cause/effect walk the directed edges. This
    # reads the LATERAL neighbourhood — the concepts a cue phase-OVERLAPS, «what comes to mind» beside
    # what caused it and what follows. A READOUT of W_sym (the same field the organ already holds), the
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
        """Basin depth of a planted concept = z†W_sym z / n — how strongly the field holds it. Grows when
        the concept is re-planted (weight ~ frequency); ≈1 for a once-lived concept. The wave's carrier of
        frequency, where the graph used node multiplicity."""
        z = np.exp(1j * self._nodes[key])
        return float(np.real(np.conj(z) @ (self.W_sym @ z)) / self.n)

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

    # ── the ABSTRACTION reading — «тема = сумма волн» (Igor 2026-06-22, the missing floor) ───────────
    # A theme is NOT one concept, and NOT the blurred superposition-MIX of its concepts (отлив's phase ≠
    # светоросль's — averaging them is mud; the царь-прогон proved nearest-overlap blurs to ~0.5 for
    # EVERYTHING on api). A theme is the held field's ABSTRACTION: «обычная мысль — одна волна, абстракция —
    # СУММА волн, разложенная как Фурье на моды». The Hopfield matrix W_sym = Σ z z† IS that sum — its
    # energy z†Wz = Σᵢ λᵢ|vᵢ†z|² is the eigenvalue-weighted projection onto the theme's MODES (the literal
    # Фурье-разложение). NOT a second system — a READOUT of the matrix the substrate already holds.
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

    def _theme_members(self):
        """The phase patterns of the current THEME — the held portrait, with CHUNK slots EXPANDED back to
        their member concretes (recursively: chunk-of-chunks → … → concretes). Biology: to judge «в теме ли»,
        you unpack the abstraction to its specifics — wander UP to the chunk and back DOWN to its members
        (Igor 2026-06-22). So STORAGE stays bounded (slots = concretes + chunks), but MATCHING is SHARP
        (against the expanded concretes, not the blurry chunk-superposition). Else all planted nodes (cold)."""
        out = []
        for k, ph in self._hold_phases.items():
            exp = self._expand_chunk(k)
            out.extend(exp if exp else [ph])                     # разворот: chunk (any depth) → its concretes
        return out if len(out) >= 2 else list(self._nodes.values())

    def field_resonance(self, phases, members=None) -> float:
        """How much an input resonates with the held field AS A WHOLE — mean of the POSITIVE overlaps with
        the theme's members («в теме как целое»). NOT _nearest (MAX over ONE node — a jump can spuriously
        match a single concept, a held-out in-theme input may match none; the царь-прогон blur). The robust
        first-order form of the Hopfield energy z†Wz = Σᵢ λᵢ|vᵢ†z|² (projection onto the theme's Фурье-моды)."""
        ph = np.asarray(phases, dtype=float)
        mem = self._theme_members() if members is None else members
        if not mem:
            return 0.0
        return float(np.mean([max(0.0, float(np.cos(ph - xi).mean())) for xi in mem]))

    def _coherence(self, members) -> float:
        """A theme's OWN internal coherence — mean over members of (mean positive resonance with the OTHERS,
        leave-one-out). The substrate-relative SCALE «does X belong to this theme» is judged in."""
        m = list(members)
        if len(m) < 2:
            return 0.0
        return float(np.mean([
            np.mean([max(0.0, float(np.cos(m[k] - m[j]).mean())) for j in range(len(m)) if j != k])
            for k in range(len(m))]))

    def _theme_clusters(self):
        """The held memory as coherent THEME-clusters: each CHUNK expanded to its members (one aged theme) +
        the loose recent concretes as the current cluster. Bounded storage (chunk slots) reads out as the
        themes it holds; theme_fit takes the MAX fit over them — «belongs to ANY held theme»."""
        clusters = []
        for k in self._chunk_src:                                # each held chunk (any depth) → its concretes
            if k in self._hold_phases:
                exp = self._expand_chunk(k)
                if exp and len(exp) >= 2:
                    clusters.append(exp)
        loose = [ph for k, ph in self._hold_phases.items() if k not in self._chunk_src]
        if len(loose) >= 2:
            clusters.append(loose)
        return clusters or [list(self._nodes.values())]

    def theme_fit(self, phases) -> float:
        """Does an input belong to ANY held THEME — the MAX over held theme-clusters of each cluster's
        SUBSTRATE-RELATIVE fit (field_resonance ÷ that cluster's own coherence). One theme alone = the
        original floor. With several held (via chunks), «в теме» = fits ONE of them — biology recognises it
        belongs to a held theme and checks by unpacking that theme-chunk to its specifics (Igor 2026-06-22).
        MAX over COHERENT theme-clusters (a jump matches no WHOLE theme — unlike MAX-over-concepts, which
        blurred), NOT the mean over a broad multi-theme field (denominator collapse). →1 fits a held theme,
        →0 a topic-jump fitting none; the bar stays a scale-free RATIO. Probe: schema_abstraction_probe / царь."""
        best = 0.0
        for mem in self._theme_clusters():
            scale = self._coherence(mem)
            if scale > 1e-9:
                best = max(best, self.field_resonance(phases, members=mem) / scale)
        return best if best > 0.0 else 1.0                   # nothing coherent held to break — not a jump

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

    def compose(self, max_overlap: float = 0.4):
        """Synthesis over the held portrait — BIND the two MOST DISTANT active concepts (binding far-apart
        ideas is the creative act; near ones are redundant), skipping causally-linked pairs (a learned
        edge = prediction/association, not synthesis). Returns (key_a, key_b, bound_phases) or None when
        nothing is distant enough. The drift/chat calls this on the held portrait; if `bound` resonates
        (felt / decodes onto the lived), a metaphor/intention is born — VERTICAL synthesis, no composer."""
        keys = [k for k in self.held_keys() if k in self._nodes]     # синтез — над держимым
        if len(keys) < 2:
            return None
        best = None
        for i, a in enumerate(keys):
            xa = self._nodes[a]
            for b in keys[i + 1:]:
                ov = float(np.cos(xa - self._nodes[b]).mean())
                if best is None or ov < best[2]:
                    best = (a, b, ov)
        if best is None or best[2] > max_overlap:
            return None                      # nothing distant enough — the portrait is one coherent thing
        a, b, _ = best
        return a, b, self.bind(a, b)

    def cycle_completion(self, steps: int = 80) -> float:
        """How CLOSED the wave cycle is (Habr 962424 — a full cortical cycle → success, a cycle that
        breaks after ~30° → error/lost focus). Superpose the held portrait and let it SETTLE: does the
        field lock onto a coherent attractor (the thought собралась, cycle closed) or stay scattered
        (it fell apart)? Returned ∈ [0,1] as the settled portrait's overlap with its nearest attractor —
        high = closed/held/успех, low = fraying/lost. Drives an INTERNAL fray (a portrait that won't
        close осыпается of itself) + a success signal, alongside the external thread-surprise fray."""
        held = [k for k in self.held_keys() if k in self._nodes]
        if not held:
            return 0.0
        portrait, amp = self.superpose(held)
        # settle RESPECTING the interference amplitude: a scattered field (much destructive
        # interference → low amp) no longer collapses to the deepest single well and falsely reads
        # «coherent» — the freed oscillators stay loose, so «did the thought собраться» is honest.
        settled = self._settle(np.asarray(portrait, dtype=float) % TWO_PI, steps, amp=amp)
        _, overlap = self._nearest(settled)
        return max(0.0, float(overlap))

    @property
    def n_nodes(self) -> int:
        return len(self._nodes)

    def _assemble_base(self) -> None:
        """Build the STANDING field once — residents ⊕ every earned chunk. Called when it is missing
        or when the residents themselves are swapped; a single chunk's arrival, deepening or loss is a
        rank-1 delta instead (`_base_plant` / `_base_unplant`)."""
        self._base_sym = np.zeros((self.n, self.n), dtype=complex)
        self._base_asym = np.zeros((self.n, self.n), dtype=complex)
        self._base_nodes, self._base_w = {}, {}
        for k, xi in self._resident_nodes.items():               # the resident self-core
            self._base_nodes[k] = xi
            z = np.exp(1j * xi)
            self._base_sym += np.outer(z, z.conj()) / self.n
        for a, b in self._resident_edges:
            if a in self._base_nodes and b in self._base_nodes:
                za, zb = np.exp(1j * self._base_nodes[a]), np.exp(1j * self._base_nodes[b])
                self._base_asym += np.outer(zb, za.conj()) / self.n
        # …and the EARNED durables: a crystallised abstraction survives the working-window swap, so it
        # re-enters compose/theme_fit next turn (grown by recognition, not pinned like the self-core).
        for ck, entry in self._durable_chunks.items():
            self._base_plant(ck, entry)
        for k, xi in self._link_nodes.items():                    # узлы, у которых есть связи, — в базе
            if k not in self._base_nodes:
                self._base_nodes[k] = xi
                z = np.exp(1j * xi)
                self._base_sym += np.outer(z, z.conj()) / self.n
        for (a, b), w in self._durable_edges.items():            # «что за чем», весом
            za, zb = np.exp(1j * self._base_nodes[a]), np.exp(1j * self._base_nodes[b])
            self._base_asym += float(w) * np.outer(zb, za.conj()) / self.n
        for (a, b), w in self._durable_assoc.items():            # со-удержание, симметрично, весом
            za, zb = np.exp(1j * self._base_nodes[a]), np.exp(1j * self._base_nodes[b])
            self._base_sym += float(w) * (np.outer(za, zb.conj()) + np.outer(zb, za.conj())) / self.n
        np.fill_diagonal(self._base_sym, 0)
        np.fill_diagonal(self._base_asym, 0)

    def _base_plant(self, ck: str, entry) -> None:
        """A chunk enters the standing field, or deepens in it — the DELTA only. A basin already at
        full depth costs nothing at all, which is the common case once a word has been met a few times."""
        if self._base_sym is None:
            return                                               # nothing assembled yet — it will be, whole
        w = min(float(entry[1]), 1.0)
        xi = np.asarray(entry[0], dtype=float)[: self.n] % TWO_PI
        old = self._base_w.get(ck)
        if old is not None and abs(w - old) < 1e-12 and np.array_equal(self._base_nodes.get(ck), xi):
            return
        if old is not None:                                      # re-planted deeper (or moved): take the old out
            zo = np.exp(1j * self._base_nodes[ck])
            self._base_sym -= old * np.outer(zo, zo.conj()) / self.n
        z = np.exp(1j * xi)
        self._base_sym += w * np.outer(z, z.conj()) / self.n
        np.fill_diagonal(self._base_sym, 0)
        self._base_nodes[ck], self._base_w[ck] = xi.copy(), w

    def _base_unplant(self, ck: str) -> None:
        """A chunk is forgotten — its well leaves the standing field."""
        if self._base_sym is None or ck not in self._base_w:
            return
        z = np.exp(1j * self._base_nodes[ck])
        self._base_sym -= self._base_w[ck] * np.outer(z, z.conj()) / self.n
        np.fill_diagonal(self._base_sym, 0)
        self._base_nodes.pop(ck, None)
        self._base_w.pop(ck, None)

    def reset(self) -> None:
        """Swap OUT the working window (RAM swap); the resident self-core STAYS. W rebuilt from the
        resident base (the graph reloads the rest of the context next). «Кто я» always in RAM, the
        topic loads on top. With no residents this empties everything (pure working window)."""
        if self._base_sym is None or len(self._base_w) != len(self._durable_chunks):
            self._assemble_base()                                # first time, or the durables changed unseen
        self.W_sym = self._base_sym.copy()
        self.W_asym = self._base_asym.copy()
        self._nodes = dict(self._base_nodes)
        self._track_theta = None                             # the window swapped — «где я» is no longer here
        # A durable that is still HELD is re-planted by the caller — take it out of the copy rather
        # than doubling its basin (the old code skipped it while re-planting everything else).
        for ck in self._hold_phases:
            w = self._base_w.get(ck)
            if w is None:
                continue
            z = np.exp(1j * self._base_nodes[ck])
            self.W_sym -= w * np.outer(z, z.conj()) / self.n
            self._nodes.pop(ck, None)
        np.fill_diagonal(self.W_sym, 0)
        for ck, entry in self._durable_chunks.items():
            if ck not in self._hold_phases:
                self._chunk_src[ck] = list(entry[2])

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
        decodes back to its members. Overflow→noise (царь-прогон held 47-122 → theme_fit denominator
        collapse) is closed by ABSTRACTING UP (Miller chunking), NOT by dropping — «положить столько же
        абстракций, прибавка широты». Capacity = Miller sharp budget; the cluster bar is substrate-relative.
        The surviving held set (+ residents) is re-planted into W — working memory, not a per-input reset."""
        f = max(1.0, float(fray))
        for k in list(self._hold):
            self._hold[k] *= decay ** f                          # everything decays…
        for key, phases in items:
            key = str(key)
            self._hold_phases[key] = np.asarray(phases, dtype=float) % TWO_PI
            self._hold[key] = 1.0                                 # …the resonant refresh to full hold
            # WAVE RESIDENT (3a) — an ACTIVE concept crystallises: held-activity deepens its durable weight, so
            # the often-active concretes become the self-core (consolidate_wave_resident) instead of graph
            # replay_touches. concretes only (chunks consolidate via _durable_chunks); exact nid key — a
            # concept's identity is stable, unlike a chunk's varying member key.
            if not key.startswith("chunk:"):
                dc = self._durable_concepts.get(key)
                if dc is not None:
                    dc[0] = self._hold_phases[key]
                    dc[1] += _DURABLE_CONCEPT_DEEPEN
                else:
                    self._durable_concepts[key] = [self._hold_phases[key].copy(), _DURABLE_CONCEPT_INIT]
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
        self.reset()                                             # residents only…
        for key, phases in self._hold_phases.items():
            # …then re-plant the held portrait — DEPTH = its hold weight, so a concept fading toward
            # `drop` is a SHALLOWER well than a freshly-refreshed one (forgetting is gradual, not a cliff;
            # the `_hold` weight the window already tracks now shapes the basin, not just the drop-decision).
            self.plant_node(key, phases, weight=self._hold.get(key, 1.0))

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
            #   такого не делается (`docs/abstraction-spiral.ru.md` §3).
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
                        if ck in self._durable_chunks:
                            self._durable_chunks[ck][1] += _DURABLE_CHUNK_DEEPEN
                            self._base_plant(ck, self._durable_chunks[ck])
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
            composite = np.zeros(self.n, dtype=complex)
            for ph in phs:
                composite += np.exp(1j * ph)                     # the abstraction = superposition of members
            # ⊗⊗ PLANTING THE ABSTRACTION AS A RESIDUAL TOO — built both ways, measured, NOT kept.
            # The symmetry argument is sound (the READ is a residual, `stands_out`, so the two sides of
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

    def durables_at(self, of_chunks: bool = False) -> dict:
        """The durable chunks of ONE RUNG. `of_chunks=False` — those whose members are concretes (a
        PLACE over things); `True` — those whose members are themselves chunks (a REGION over places).

        The same test `_chunk_aged` already matches by, given to the READER. A rung and the rung above
        it are distinct and must be compared like with like — the chunker obeys that, the readout did
        not, and mixing them is not harmless: a region IS the superposition of its places, so it sits
        near every one of them and an argmax over the whole durable set flips between «I am at this
        corner» and «I am in this district». Measured on the driven route — A→B→A returns 34%, and the
        settled overlap 0.372, far too shallow for a field that has actually fallen into a basin."""
        return {k: e for k, e in self._durable_chunks.items()
                if any(str(mk).startswith("chunk:") for mk, _ in (e[2] or ())) == bool(of_chunks)}

    def chunk_members(self, key: str) -> list:
        """The member keys folded into a chunk-slot — ONE level of «разворот». Empty for a concrete. For a
        chunk-of-chunks these are sub-chunk keys (recurse for deeper, or `_expand_chunk` straight to the
        concrete phases). Reads `_chunk_src` — the exact membership the chunk was built from."""
        src = self._chunk_src.get(str(key))
        return [mk for mk, _ in src] if src else []

    def chunk_name(self, key: str) -> "str | None":
        """The NAME a durable chunk has earned, or None while it is still a nameless metawell. A named
        chunk is a rung on the spiral: it reads out as ONE word instead of a member list, so it can enter
        the next floor's superposition as an element (docs/abstraction-spiral.ru.md)."""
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
        ctrl = [fit(np.asarray(v[0], dtype=float))
                for k, v in self._durable_concepts.items() if str(k) not in excluded]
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

    def rem_downscale(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> int:
        """REM synaptic homeostasis (Tononi SHY; Igor «ночью связи ослабевают при сне»). Every consolidated
        basin — chunk-abstraction AND concept — WEAKENS by `factor`, global and gentle («не терять сильно за
        ночь»): what the day deepened (high weight) stays above `floor`, the rarely-active sinks below and
        ATROPHIES. Two days of use → survives; a one-off day sinks. Wave-native REM consolidation replacing the
        graph replay_touches path (belief узнаёт + кристаллизует сам). Returns the number pruned. Called from REM."""
        pruned: list = []
        for store in (self._durable_chunks, self._durable_concepts):
            for k in list(store):
                # ⊙⊙⊙ ГЛУБОКОЕ РАСПАДАЕТСЯ МЕДЛЕННЕЕ (Igor 07-27: «сильные знания живут долго, за десять
                # ночей не должны совсем умереть; умирает в основном то, что было днём, либо прошло
                # очень много времени»). Ослабление было ОДИНАКОВЫМ для всех, то есть чистая экспонента:
                # мерено — даже твёрдый бассейн 6.0 умирал к седьмой ночи, а через десять не оставалось
                # ничего. Это и есть системная консолидация: чем глубже след, тем меньше он зависит от
                # хрупкого хранилища. Показатель берётся из собственных величин органа (вес против
                # порога), новой константы нет: свежее дневное сыпется за пару ночей, твёрдое теряет
                # проценты и держится годами, а уходит только когда его очень долго не проживают.
                depth = 1.0 + store[k][1] / max(float(floor), 1e-9)
                store[k][1] *= float(factor) ** (1.0 / depth)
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
                w = float(links[e])
                depth = 1.0 + w / max(float(floor), 1e-9)
                w *= float(factor) ** (1.0 / depth)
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
        self._base_sym = None            # sleep re-weighted EVERY basin — the standing field is re-assembled
        # ⊙ WHAT DIED IS NAMED, not just counted: an abstraction rarely lives alone — a place is a node
        # in a route, a word sits in a succession — and whoever holds those edges has to hear about it,
        # or the graph keeps pointing at a well that is no longer there.
        return pruned

    def consolidate_wave_resident(self) -> int:
        """Stage 3a — the RESIDENT self-core read from the WAVE, not graph replay_touches: the most-often-ACTIVE
        concepts (highest held-activity weight) crystallise as resident («кто я» = what surfaces most). belief
        узнаёт + КРИСТАЛЛИЗУЕТ сам — completing scaffold→atrophy; the graph keeps its own roles (store · RAG ·
        confidence · teacher). Resident edges that still join two residents survive. Idempotent, called from REM."""
        if not self._durable_concepts:
            return 0
        top = list(self._durable_concepts)                       # все, кого ночь оставила: границу ставит спад, не число
        self._resident_nodes = {k: self._durable_concepts[k][0].copy() for k in top}
        keys = set(self._resident_nodes)
        self._resident_edges = [(a, b) for a, b in self._resident_edges if a in keys and b in keys]
        self._base_sym = None                                    # the self-core itself was swapped
        self.reset()                                             # rebuild W with the wave-chosen self-core
        return len(top)

    def held_keys(self) -> list:
        """Concepts currently held in working memory, by descending hold weight («что держится в уме»)."""
        return [k for k, _ in sorted(self._hold.items(), key=lambda t: -t[1])]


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
            "resident_nodes": {k: v.tolist() for k, v in self._resident_nodes.items()},
            "resident_edges": [list(e) for e in self._resident_edges],
            "link_nodes": {k: np.asarray(v).tolist() for k, v in self._link_nodes.items()},
            "durable_edges": [[a, b, float(w)] for (a, b), w in self._durable_edges.items()],
            "durable_assoc": [[a, b, float(w)] for (a, b), w in self._durable_assoc.items()],
            "durable_chunks": {
                k: [np.asarray(v[0]).tolist(), float(v[1]),
                    [[str(mk), np.asarray(mp).tolist()] for mk, mp in v[2]],
                    float(v[3]), [float(x) for x in v[4]]]
                for k, v in self._durable_chunks.items()
            },
            "durable_concepts": {k: [np.asarray(v[0]).tolist(), float(v[1])]
                                 for k, v in self._durable_concepts.items()},
            # a named metawell is a spiral rung — its name must outlive the reload alongside its body
            # (same gap the 07-24 audit closed for the body: «existing ≠ persisted»).
            "chunk_names": dict(self._chunk_names),
            "chunk_name_ph": {k: np.asarray(v).tolist() for k, v in self._chunk_name_ph.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), gain=float(d["gain"]), seed=int(d["seed"]))
        try:
            inst._resident_nodes = {k: np.asarray(v, dtype=float)
                                    for k, v in d.get("resident_nodes", {}).items()}
            inst._resident_edges = [tuple(e) for e in d.get("resident_edges", [])]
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
            inst._durable_concepts = {k: [np.asarray(v[0], dtype=float), float(v[1])]
                                      for k, v in d.get("durable_concepts", {}).items()}
            # names ride alongside — only for chunks that actually reloaded (a stale name has no body)
            inst._chunk_names = {str(k): str(v) for k, v in d.get("chunk_names", {}).items()
                                 if str(k) in inst._durable_chunks}
            inst._chunk_name_ph = {str(k): np.asarray(v, dtype=float)
                                   for k, v in d.get("chunk_name_ph", {}).items()
                                   if str(k) in inst._durable_chunks}
            inst.reset()                                  # rebuild W from resident + durable chunks
        except Exception:
            swallowed()                                          # corrupt/old bundle → empty core, relearns
        return inst
