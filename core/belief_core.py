"""BeliefCore — the wave form of the neocortex: relational/causal memory as an oscillatory attractor net.

The graph (`memory/graph.py`) holds relational knowledge SYMBOLICALLY (nodes + caused_by/followed_by
edges). This is the SAME function in WAVE form: a node = a planted phase attractor, a causal edge = an
asymmetric transition between attractors. The graph TEACHES (plants), this LEARNS; what is lived often
enough crystallises here, and the graph atrophies — the project's scaffold→atrophy pattern, «вес к S1».
Beliefs about self crystallise first (most-lived, most felt-charged).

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

No magic constants: gain/λ are dt-like integration scales; recognition uses substrate-relative overlap.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2 * np.pi


class BeliefCore:
    def __init__(self, n_units: int = 256, gain: float = 0.1, seed: int = 42):
        self.n = int(n_units)
        self.gain = float(gain)
        self._seed = int(seed)
        self.W_sym = np.zeros((self.n, self.n), dtype=complex)    # planted nodes (Hermitian)
        self.W_asym = np.zeros((self.n, self.n), dtype=complex)   # directed causal edges
        self._nodes: dict[str, np.ndarray] = {}                   # key → ξ (to name what's recognised)
        self._resident_nodes: dict[str, np.ndarray] = {}          # self-core — survives reset() («кто я в RAM»)
        self._resident_edges: list[tuple[str, str]] = []          # causal edges among residents
        self._R: np.ndarray | None = None                         # embedding→N projection (lazy, by seed)
        self.phases = np.random.default_rng(seed).uniform(0, TWO_PI, self.n)

    # ── embedding projection (the organ is its own adapter: embedding → N phases) ──
    def _project(self, embedding) -> np.ndarray:
        """Fixed random projection embedding → N phases ∈ [0,2π). Unit-norm input so R@e ~ N(0,1) and
        tanh spans the range (probe belief_core_probe: under-scaled input collapses all concepts to π).
        R is seed-deterministic — survives a restart without being saved."""
        e = np.asarray(embedding, dtype=float)
        e = e / (np.linalg.norm(e) + 1e-9)
        if self._R is None or self._R.shape[1] != e.shape[0]:
            self._R = np.random.default_rng(self._seed + 1).standard_normal((self.n, e.shape[0]))
        return (np.tanh(self._R @ e) + 1.0) * np.pi

    def plant_belief(self, key: str, embedding) -> None:
        """Plant a concept (graph node) as an attractor, from its semantic embedding."""
        self.plant_node(key, self._project(embedding))

    def plant_relation(self, from_embedding, to_embedding, weight: float = 1.0) -> None:
        """Plant a causal edge between two concepts, from their embeddings (graph teaches the wave)."""
        self.plant_edge(self._project(from_embedding), self._project(to_embedding), weight)

    def surprise_embed(self, from_embedding, to_embedding) -> float:
        """Causal prediction error for a transition given as two embeddings (the honest consistency signal)."""
        return self.surprise(self._project(from_embedding), self._project(to_embedding))

    # ── planting (the graph teaches) ────────────────────────────────────────
    def plant_node(self, key: str, phases: np.ndarray) -> None:
        """Plant a concept as a fixed-point attractor (outer-product Hebb)."""
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        z = np.exp(1j * xi)
        self.W_sym += np.outer(z, z.conj()) / self.n
        np.fill_diagonal(self.W_sym, 0)
        self._nodes[key] = xi.copy()

    def plant_edge(self, from_phases: np.ndarray, to_phases: np.ndarray, weight: float = 1.0) -> None:
        """Plant a directed causal edge from→to (asymmetric: from→to ≠ to→from)."""
        zf = np.exp(1j * (np.asarray(from_phases, dtype=float)[: self.n] % TWO_PI))
        zt = np.exp(1j * (np.asarray(to_phases, dtype=float)[: self.n] % TWO_PI))
        self.W_asym += weight * np.outer(zt, zf.conj()) / self.n
        np.fill_diagonal(self.W_asym, 0)

    # ── dynamics ────────────────────────────────────────────────────────────
    def _settle(self, theta: np.ndarray, steps: int, lam: float = 0.0,
                backward: bool = False) -> np.ndarray:
        """Gradient descent on the phase-Hopfield energy; small step = settle, not overshoot.
        drive normalised by the planted-node count so the step stays scale-stable as the core grows.
        `backward=True` drives along the transposed causal edges (W_asym† = effect→cause) — the SAME
        learned edge run in reverse, so we can ask «what CAUSED this» as well as «what FOLLOWS»."""
        theta = np.asarray(theta, dtype=float).copy()
        scale = 1.0 / max(1, len(self._nodes))
        w_asym = self.W_asym.conj().T if backward else self.W_asym
        for _ in range(steps):
            z = np.exp(1j * theta)
            drive = np.imag(np.conj(z) * (self.W_sym @ z))
            if lam and w_asym.any():
                drive = drive + lam * np.imag(np.conj(z) * (w_asym @ z))
            theta = (theta + self.gain * drive * scale) % TWO_PI
        return theta

    # ── readout (this learns / answers) ─────────────────────────────────────
    def _nearest(self, theta: np.ndarray) -> tuple[str | None, float]:
        best, score = None, -1.0
        for k, xi in self._nodes.items():
            o = float(np.cos(theta - xi).mean())
            if o > score:
                best, score = k, o
        return best, score

    def recognize(self, phases: np.ndarray, steps: int = 80) -> tuple[str | None, float]:
        """Pattern completion: settle from `phases` (nodes only), return the nearest node + overlap."""
        settled = self._settle(np.asarray(phases, dtype=float) % TWO_PI, steps)
        return self._nearest(settled)

    def _predicted_next(self, from_phases: np.ndarray, lam: float = 1.0, max_steps: int = 240,
                        bar: float = 0.5, backward: bool = False) -> tuple[np.ndarray, str | None]:
        """Predict the NEXT node (forward=effect, backward=cause): recognise the current node (edges OFF),
        then turn edges ON and return the FIRST attractor the field enters that is NOT the start. Horizon-
        INVARIANT — a deeper/shallower attractor (re-planted often) shifts the tempo, so a fixed step count
        is fragile (probe: optimum moved 80→40 once nodes matured); «first different node reached» is stable."""
        anchored = self._settle(np.asarray(from_phases, dtype=float) % TWO_PI, 60, lam=0.0)  # where am I
        start, _ = self._nearest(anchored)
        theta = anchored.copy()
        block = 10
        for _ in range(0, max_steps, block):
            theta = self._settle(theta, block, lam=lam, backward=backward)   # edges ON → drift
            k, o = self._nearest(theta)
            if k != start and o > bar:                                   # entered a DIFFERENT node
                return theta, k
        return theta, self._nearest(theta)[0]

    def causal_completion(self, phases: np.ndarray, bar: float = 0.5) -> dict:
        """Complete the causal NEIGHBOURHOOD of a statement: predict its CAUSE (backward along learned
        edges) and its EFFECT (forward). Returns {'here', 'cause': (key, overlap)|None, 'effect': ...|None}.
        A None side = the wave CAN'T complete it — no learned cause/effect → the seed of a question:
        no cause → «почему?», no effect → «к чему / что дальше?». This is «иду по волне причин-следствий,
        не могу дополнить → спрашиваю» (Igor 2026-06-17), the bidirectional form of the consistency line."""
        here, _ = self.recognize(phases)
        fwd_theta, fwd_key = self._predicted_next(phases, backward=False)
        bwd_theta, bwd_key = self._predicted_next(phases, backward=True)
        fwd_ov = self._nearest(fwd_theta)[1]
        bwd_ov = self._nearest(bwd_theta)[1]
        effect = (fwd_key, fwd_ov) if (fwd_key != here and fwd_ov > bar) else None
        cause = (bwd_key, bwd_ov) if (bwd_key != here and bwd_ov > bar) else None
        # raw overlaps too (regardless of bar) — the edge SHARPNESS of a gap is the contrast
        # between the known side and the missing one (present_ov − absent_ov), symmetric in
        # forward/backward, which the bar-thresholded tuples can't express.
        return {"here": here, "cause": cause, "effect": effect,
                "cause_ov": float(bwd_ov), "effect_ov": float(fwd_ov)}

    def causal_completion_embed(self, embedding, bar: float = 0.5) -> dict:
        """causal_completion from an embedding (projects to the working-window phase space first)."""
        return self.causal_completion(self._project(embedding), bar=bar)

    def predict(self, phases: np.ndarray, lam: float = 1.0) -> tuple[str | None, float]:
        """The next node the causal edges lead to from here (first attractor entered after the start)."""
        moved, k = self._predicted_next(phases, lam=lam)
        return self._nearest(moved)

    def surprise(self, from_phases: np.ndarray, actual_to_phases: np.ndarray, lam: float = 1.0) -> float:
        """Causal prediction error ∈ [0,1]: predict the next node from `from`, compare to what ACTUALLY
        followed. LOW = the transition followed the learned edge; HIGH = a causal violation. The honest
        signal the broken `cortical_resonator.cross_time_surprise` could not be (global field ≠ specifics)."""
        predicted, _ = self._predicted_next(from_phases, lam=lam)
        actual = np.asarray(actual_to_phases, dtype=float) % TWO_PI
        return float((1.0 - np.cos(actual - predicted).mean()) / 2.0)

    @property
    def n_nodes(self) -> int:
        return len(self._nodes)

    def reset(self) -> None:
        """Swap OUT the working window (RAM swap); the resident self-core STAYS. W rebuilt from the
        resident base (the graph reloads the rest of the context next). «Кто я» always in RAM, the
        topic loads on top. With no residents this empties everything (pure working window)."""
        self.W_sym[:] = 0.0
        self.W_asym[:] = 0.0
        self._nodes.clear()
        for k, xi in self._resident_nodes.items():               # re-plant the resident self-core
            self._nodes[k] = xi
            z = np.exp(1j * xi)
            self.W_sym += np.outer(z, z.conj()) / self.n
        np.fill_diagonal(self.W_sym, 0)
        for a, b in self._resident_edges:
            if a in self._nodes and b in self._nodes:
                za, zb = np.exp(1j * self._nodes[a]), np.exp(1j * self._nodes[b])
                self.W_asym += np.outer(zb, za.conj()) / self.n
        np.fill_diagonal(self.W_asym, 0)

    def set_resident_core(self, node_embeddings: dict, edges: list | None = None) -> None:
        """Pin the self-core — the most-lived beliefs that stay in RAM across context swaps. Re-projected
        + planted; survives reset(). Called from consolidation with the substrate's most-replayed nodes
        («кто я» = what surfaces most often). Replaces the whole resident set each call (idempotent)."""
        self._resident_nodes = {str(k): self._project(e) for k, e in node_embeddings.items()
                                if e is not None and len(e)}
        keys = set(self._resident_nodes)
        self._resident_edges = [(str(a), str(b)) for a, b in (edges or [])
                                if str(a) in keys and str(b) in keys]
        self.reset()                                             # rebuild W with the new resident base

    # ── persistence — only the RESIDENT self-core is durable; the working window is ephemeral
    # (reloads from the graph on the next context), so W is NOT saved (smaller bundle, RAM-model honest).
    def to_dict(self) -> dict:
        return {
            "n_units": self.n,
            "gain": self.gain,
            "seed": self._seed,
            "resident_nodes": {k: v.tolist() for k, v in self._resident_nodes.items()},
            "resident_edges": [list(e) for e in self._resident_edges],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d.get("n_units", 256)),
                   gain=float(d.get("gain", 0.1)), seed=int(d.get("seed", 42)))
        try:
            inst._resident_nodes = {k: np.asarray(v, dtype=float)
                                    for k, v in d.get("resident_nodes", {}).items()}
            inst._resident_edges = [tuple(e) for e in d.get("resident_edges", [])]
            inst.reset()                                  # rebuild W from the resident self-core
        except Exception:
            pass                                          # corrupt/old bundle → empty core, relearns
        return inst
