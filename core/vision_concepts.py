"""Vision concepts as WAVE attractors — узнавание фазовым резонансом, не вектором.

A concept («кошка») is a phase ATTRACTOR in a `belief_core` (the wave neocortex), planted from
the recognition feature projected into phases — exactly as TEXT concepts are planted from their
nomic embedding. Recognition is then phase resonance: the input projects to phases, the field
SETTLES (Hopfield-in-phase), and lands on the nearest attractor — substrate-relative (a clear
winner over the others, no magic cutoff), else None (unrecognised → novelty, not a forced guess).

So vision узнаёт the way text and sound do — by its OWN wave dynamics, not a vector cos sitting
beside the substrate. The external encoder (the DINOv2 ventral feature, or the coarse Gabor⊕colour
envelope when it's absent) is just the EMBEDDER — like nomic for text; the WAVE recognises, and
the weight shifts to S1 as concepts crystallise. The recognised concept IS a belief_core node, so
causality, topology and next-view prediction run on it directly — узнавание перестаёт быть
отдельным cos-мостом сбоку от субстрата.
"""
from __future__ import annotations

import numpy as np

from core.belief_core import BeliefCore
from core.phase_memory import adaptive_resonance_threshold

TWO_PI = 2 * np.pi


def _unit(feature) -> np.ndarray:
    """Unit-norm the feature — magnitude varies with contrast/scale, the SHAPE is its direction."""
    f = np.asarray(feature, dtype=float)
    n = float(np.linalg.norm(f))
    return f / n if n > 1e-9 else f


class VisionConcepts:
    """Word → phase ATTRACTOR (belief_core), planted from the projected recognition feature."""

    _LONE_BAR = 0.5  # a single concept has no distribution — recognise only on a strong resonance

    def __init__(self, n_units: int = 256, learn_rate: float = 0.15, seed: int = 11):
        self._n_units = int(n_units)
        self._seed = int(seed)
        self._bc = BeliefCore(n_units=self._n_units, seed=self._seed)   # the visual wave neocortex
        self._proto: dict[str, np.ndarray] = {}   # word → running-mean feature (prototype, for re-plant)
        self._n: dict[str, int] = {}              # times grounded (confidence)
        self._edges: dict[tuple, float] = {}      # (from, to) → weight — causal followed_by between concepts
        self.lr = float(learn_rate)

    def learn(self, feature, word: str) -> None:
        """Ground `word` to this view — blend its feature into the word's prototype, then re-plant the
        attractor. Repetition sharpens it; one view is a weak attractor (как ребёнок: много кошек)."""
        f = _unit(feature)
        w = str(word or "").strip()
        if f.size == 0 or not np.any(f) or not w:
            return
        if w not in self._proto:
            self._proto[w] = f.copy()
            self._n[w] = 1
        else:
            self._proto[w] = _unit((1.0 - self.lr) * self._proto[w] + self.lr * f)
            self._n[w] += 1
        self._replant()

    def _replant(self) -> None:
        """Rebuild the wave neocortex from the current prototypes — plant each concept as a phase
        attractor (feature → projection → Hopfield outer-product), then re-lay the causal edges so
        followed_by survives a prototype update. Cheap (few concepts); keeps the planted field in
        sync with the prototypes instead of accumulating stale outer-products."""
        self._bc = BeliefCore(n_units=self._n_units, seed=self._seed)
        for w, proto in self._proto.items():
            self._bc.plant_belief(w, proto)       # project feature → phases, plant attractor (node)
        for (a, b), wgt in self._edges.items():   # re-lay followed_by edges among the concept nodes
            if a in self._bc._nodes and b in self._bc._nodes:
                self._bc.plant_edge(self._bc._nodes[a], self._bc._nodes[b], weight=wgt)

    def learn_transition(self, prev_word: str, cur_word: str) -> None:
        """Plant a causal followed_by edge between two successive recognised concepts — active
        inference on the WAVE (belief_core asymmetric phase edge), not in the graph. The field
        learns what view follows what, so `predict_next` can generate the EXPECTED next, and an
        unexpected transition (cat → suddenly dog) reads as causal surprise."""
        a, b = str(prev_word or "").strip(), str(cur_word or "").strip()
        if not a or not b or a == b or a not in self._proto or b not in self._proto:
            return
        self._edges[(a, b)] = self._edges.get((a, b), 0.0) + 1.0
        if a in self._bc._nodes and b in self._bc._nodes:
            self._bc.plant_edge(self._bc._nodes[a], self._bc._nodes[b], weight=1.0)

    def _settle(self, feature, expect: "str | None" = None, mu: float = 0.0) -> "np.ndarray | None":
        """Project a feature into phases and let the field settle into an attractor (the denoise).
        `expect` + `mu` add a top-down expectation pull toward that learned concept (active-inference prior)."""
        if not self._proto:
            return None
        f = _unit(feature)
        if f.size == 0 or not np.any(f):
            return None
        target = self._bc._nodes.get(expect) if expect else None
        return self._bc._settle(self._bc._project(f) % TWO_PI, 80, target=target, mu=mu)

    def recognize(self, feature, expect: "str | None" = None, mu: float = 0.0) -> "tuple[str | None, float]":
        """Pattern-complete the input onto the nearest visual attractor — phase resonance, not cos.
        Substrate-relative (mean+kσ over the other concepts); None if no clear winner (→ novelty).
        `expect` + `mu` bias the settle toward an EXPECTED concept (top-down prior): an ambiguous view
        tips to the expectation, a clear one overrides it."""
        settled = self._settle(feature, expect=expect, mu=mu)
        if settled is None:
            return None, 0.0
        words = list(self._bc._nodes)
        sims = np.array([float(np.cos(settled - self._bc._nodes[w]).mean()) for w in words], dtype=float)
        best = int(np.argmax(sims))
        if sims.size == 1:
            return (words[best], float(sims[best])) if sims[best] > self._LONE_BAR else (None, float(sims[best]))
        rest = np.delete(sims, best)
        # robust (median + k·MAD), not mean + k·σ: with few, densely-clustered concepts the mean+2σ bar
        # inflates past 1.0 > max(cos) → NOTHING is ever recognised (every object stays «объект #N», and
        # learning красный=урон by view silently never fires). Median/MAD isn't dragged by the cluster, so
        # a genuine winner still clears the bar — the outlier-among-concepts criterion, made reachable.
        bar = adaptive_resonance_threshold(rest, hard_floor=0.0, robust=True, sigma_k=2.5)
        if sims[best] >= bar:
            return words[best], float(sims[best])
        return None, float(sims[best])

    def prediction_error(self, feature, word: str) -> float:
        """How far this view settles from the concept's attractor ∈ [0,2] — «узнавание = denoise»
        error. 0 = perfectly predicted, 2 = opposite. Unknown word → 2."""
        w = str(word or "").strip()
        node = self._bc._nodes.get(w)
        settled = self._settle(feature)
        if node is None or settled is None:
            return 2.0
        return float(1.0 - np.cos(settled - node).mean())

    def predict_next(self, feature) -> "tuple[str | None, float]":
        """The next VIEW the learned causal edges lead to from here (active inference — генеративное
        предсказание следующего вида, не прошлый кадр). Empty until followed_by edges are planted;
        reuses belief_core.predict directly because the concept is already a wave node."""
        if not self._proto:
            return None, 0.0
        return self._bc.predict(self._bc._project(_unit(feature)) % TWO_PI)

    def next_after(self, word: str) -> "tuple[str | None, float]":
        """What the causal edges predict AFTER this concept — генеративный проход по волне от the
        concept node itself. Lets feed_image ask «что я жду увидеть дальше» and flag an unexpected
        transition (cat → suddenly dog) as causal surprise."""
        node = self._bc._nodes.get(str(word or "").strip())
        if node is None:
            return None, 0.0
        return self._bc.predict(node)

    def route(self, start: str, goal: str, max_steps: int = 8) -> list:
        """Mental NAVIGATION — a route from start to goal by spreading activation along the
        followed_by edges (the wave «прокладывает маршрут», диван→дверь→кухня). Greedy walk along
        the strongest learned transitions; returns the place sequence, or [] if it doesn't reach the
        goal. Pure belief_core (concepts/route layer); the grid gives the metric beside it."""
        cur, path, seen = str(start or "").strip(), [], set()
        cur and path.append(cur)
        seen.add(cur)
        for _ in range(max_steps):
            if cur == goal:
                return path
            nxt, _ = self.next_after(cur)
            if not nxt or nxt in seen:
                break
            path.append(nxt); seen.add(nxt); cur = nxt
        return path if path and path[-1] == goal else []

    def concepts(self) -> dict[str, int]:
        """Grounded concepts → times reinforced (confidence)."""
        return dict(self._n)

    # ── persistence (what was LEARNED must outlive the process) ──────────────────────
    # This organ is not «vision»: letters, object shapes and now heard WORDS are all concepts in it.
    # So one serializer covers every one of them — and the alternative was three. Only the prototypes,
    # their exposure counts and the causal edges are stored: the wave field is REBUILT from them on
    # load (`_replant`), exactly as it is rebuilt after every act of learning. Nothing that can be
    # re-derived is persisted.
    def to_dict(self) -> dict:
        return {
            "n_units": int(self._n_units),
            "seed": int(self._seed),
            "lr": float(self.lr),
            "proto": {w: [round(float(v), 5) for v in p] for w, p in self._proto.items()},
            "n": {w: int(c) for w, c in self._n.items()},
            "edges": [[a, b, float(wt)] for (a, b), wt in self._edges.items()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VisionConcepts":
        obj = cls(n_units=int(d.get("n_units", 256)),
                  learn_rate=float(d.get("lr", 0.15)),
                  seed=int(d.get("seed", 11)))
        obj._proto = {w: np.asarray(p, dtype=float) for w, p in (d.get("proto") or {}).items()}
        obj._n = {w: int(c) for w, c in (d.get("n") or {}).items()}
        obj._edges = {(a, b): float(wt) for a, b, wt in (d.get("edges") or [])}
        obj._replant()                      # the field is grown back from the prototypes, not stored
        return obj
