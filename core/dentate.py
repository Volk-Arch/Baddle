"""DentateGyrus — sparse expansive recoding: pattern SEPARATION before the attractor store.

An attractor net recognises by letting an input fall into a stored basin. That only works while
the stored patterns are close to orthogonal: feed it CORRELATED ones and the basins merge, the
field settles into mixtures, and recall degrades to noise. Sensory features are exactly the
correlated case — every city street resonates ~0.5 with every other, every frame of a room with
every other. Semantic embeddings are not: the embedder has already spread them out. So this sits
where sensory input enters an attractor store, and nowhere else.

That is the dentate gyrus's job in the hippocampal circuit, and the anatomy is the algorithm:
  · EXPANSIVE — far more granule cells than afferents, so near inputs can be pushed apart;
  · SPARSE — a few percent fire, held there by feedback inhibition (here: k-winner-take-all);
  · SPARSELY CONNECTED — each granule cell samples a few dozen afferents, not the whole field.

⊙ WHERE IT PAYS, measured, because it is not free and half of the pair is worse than neither:
it helps a recogniser that decides by SETTLING and hurts one that decides by COMPARING. In front
of `vision_concepts` (settle) recognition went 20% → 60% correct and 80% → 40% wrong-name. In
front of the working-memory chunker (compare) the driven route lost precision, 1.7 m → 5.0 m,
because k-winner-take-all throws away exactly the graded margin a comparison lives on. So the
separator belongs with the attractor dynamics it exists to make possible.

⊙ And it lands on ONE organ that serves several: `VisionConcepts` holds object shapes, letters and
heard words alike, so a single separation layer covers object recognition, reading, and the
sound-concepts that are not built yet.

Every parameter here sits on a measured PLATEAU rather than at a peak — granule count 2048…8192,
sparsity 1…10%, fan-in 32…128 all give the same result, and only the edges degrade. A quantity
that survives a 10× change is a regime, not a tuned constant.

The projection is seed-deterministic and REBUILT on load, never serialised — the same discipline
`belief_core._project` uses for its own random projection, and `VisionConcepts._replant` for its field.
"""
from __future__ import annotations

import numpy as np

N_GRANULE = 4096      # expansion: granule cells ≫ afferents (plateau 2048…8192)
FAN_IN = 32           # afferents sampled per granule cell (plateau 32…128; 16 degrades)
SPARSITY = 0.03       # fraction firing after lateral inhibition (plateau 1…10%; 20% degrades)


class DentateGyrus:
    """Feature → sparse expansive code. Call it; it lazily grows a sampler for each input width."""

    def __init__(self, n_granule: int = N_GRANULE, fan_in: int = FAN_IN,
                 sparsity: float = SPARSITY, seed: int = 5):
        self.n_granule = int(n_granule)
        self.fan_in = int(fan_in)
        self.k = max(4, int(self.n_granule * float(sparsity)))
        self._seed = int(seed)
        self._samplers: dict[int, tuple] = {}     # input width → (indices, signs, scale)

    def _sampler(self, d: int) -> tuple:
        s = self._samplers.get(d)
        if s is None:
            rng = np.random.default_rng(self._seed + d)
            fan = min(self.fan_in, d)
            # WITHOUT replacement — sampling afferents with repeats leaves part of the field unread
            # and costs a third of the accuracy (probed at a 32-d feature, 10/25 vs 15/25).
            idx = np.stack([rng.choice(d, size=fan, replace=False) for _ in range(self.n_granule)])
            sgn = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=idx.shape)
            s = (idx, sgn, np.float32(1.0 / np.sqrt(fan)))
            self._samplers[d] = s
        return s

    def __call__(self, feature) -> np.ndarray:
        """(n_granule,) unit-norm sparse code — only the k most strongly driven cells carry a value."""
        v = np.asarray(feature, dtype=np.float32).ravel()
        if v.size == 0 or not np.any(v):
            return np.zeros(self.n_granule, dtype=np.float32)
        idx, sgn, scale = self._sampler(v.size)
        drive = (v[idx] * sgn).sum(1) * scale
        out = np.zeros_like(drive)
        win = np.argpartition(drive, -self.k)[-self.k:]     # lateral inhibition: only the strongest fire
        out[win] = drive[win]
        n = float(np.linalg.norm(out))
        return out / n if n > 1e-9 else out
