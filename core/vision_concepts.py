"""Vision concepts — learned shape attractors, grounded to words without a VLM.

A concept («кошка») is a generative attractor over the orientation ENVELOPE — WHICH Gabor
channels fire, the pose-invariant «shape» — not over raw phase. Poses drift the phase, and a
superpose of poses cancels destructively; the grounding probe (scripts/vision_grounding_probe.py)
found the invariant lives in the envelope, not the frame. So a concept is the running prototype
of its views' envelopes — the substrate's «drawn shape» of a cat.

Recognition is predictive: the input's envelope lands on the concept whose drawn shape it best
matches, substrate-relative (a clear winner over its own distribution, no magic cutoff) — else
None (unrecognised → novelty, not a forced guess). A word grounds to the attractor by
co-occurrence; with repetition the human teacher fades («вес к S1») and vision-only names what
it sees. No VLM — the VLM only verbalises later.

Minimal honest core. A richer generative form (superpose of distinct sub-views; pose as a bound
transform `shape ⊛ pose`) can grow on top — but the prototype is what the probe pointed at, and
it carries the invariant the raw-phase belief_core couldn't (vision-channel.md § 9).
"""
from __future__ import annotations

import numpy as np

from core.phase_memory import adaptive_resonance_threshold


def _unit(envelope) -> np.ndarray:
    """Unit-norm the envelope — magnitude varies with contrast, the SHAPE is its direction."""
    e = np.asarray(envelope, dtype=float)
    n = float(np.linalg.norm(e))
    return e / n if n > 1e-9 else e


class VisionConcepts:
    """Word → generative shape attractor over the orientation envelope (|encode_complex|)."""

    _LONE_BAR = 0.5  # a single concept has no distribution — recognise only on a strong match

    def __init__(self, learn_rate: float = 0.15):
        self._attr: dict[str, np.ndarray] = {}   # word → unit-norm envelope prototype
        self._n: dict[str, int] = {}             # times grounded (confidence)
        self.lr = float(learn_rate)

    def learn(self, envelope, word: str) -> None:
        """Ground `word` to this shape — blend its envelope into the word's attractor (online
        prototype). Repetition sharpens it; one view is a weak attractor (как ребёнок: много
        кошек, не одна)."""
        e = _unit(envelope)
        w = str(word or "").strip()
        if e.size == 0 or not np.any(e) or not w:
            return
        if w not in self._attr:
            self._attr[w] = e.copy()
            self._n[w] = 1
        else:
            self._attr[w] = _unit((1.0 - self.lr) * self._attr[w] + self.lr * e)
            self._n[w] += 1

    def recognize(self, envelope) -> "tuple[str | None, float]":
        """Nearest concept by envelope resonance — the attractor whose drawn shape best matches
        the input. Substrate-relative (mean+kσ over the other concepts); None if no clear
        winner (unrecognised → novelty)."""
        e = _unit(envelope)
        if not self._attr or e.size == 0 or not np.any(e):
            return None, 0.0
        words = list(self._attr)
        sims = np.array([float(e @ self._attr[w]) for w in words], dtype=float)
        best = int(np.argmax(sims))
        if sims.size == 1:
            return (words[best], float(sims[best])) if sims[best] > self._LONE_BAR else (None, float(sims[best]))
        rest = np.delete(sims, best)
        bar = adaptive_resonance_threshold(rest, hard_floor=0.0)
        if sims[best] >= bar:
            return words[best], float(sims[best])
        return None, float(sims[best])

    def prediction_error(self, envelope, word: str) -> float:
        """How far this view's envelope is from the concept's drawn shape ∈ [0,2] — the
        «узнавание = denoise» error. 0 = perfectly predicted, 2 = opposite. Unknown word → 2."""
        a = self._attr.get(str(word or "").strip())
        if a is None:
            return 2.0
        return float(1.0 - _unit(envelope) @ a)

    def concepts(self) -> dict[str, int]:
        """Grounded concepts → times reinforced (confidence)."""
        return dict(self._n)
