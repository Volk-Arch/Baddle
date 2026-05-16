"""StreamingPhaseAdapter — V1-parity per-word phase stream с slerp interp.

Words pushed individually через push_text(); каждый вызов tick() advances
phase one step. Между consecutive words phase smoothly slerps (raised-cosine
blend на (cos, sin) basis) — linear interp в углах прыгает через 0/2π
discontinuity, slerp held continuous regardless of where на круге phases.

Wave engine «слышит» каждое слово отдельно как arriving rhythm — over a
sentence много slow oscillations, не one-shot dump. Caller chooses
moments-of-significance through at_peak() (середина word-slot, phase
maximally expressed).

См. v1/src/wave_engine/adapters.py StreamingPhaseAdapter (lines 64-134).
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from .phase_text import PhaseTextAdapter
from .text import TextEncoder


class StreamingPhaseAdapter:
    """Per-word phase stream с raised-cosine slerp interpolation.

    Internal queue of words; каждый `tick()` advances one slerp step. После
    `ticks_per_word` ticks adapter advances к next word в queue.

    `at_peak()` — true в exactly middle tick of current word-slot.
    """

    def __init__(
        self,
        text_encoder: TextEncoder,
        words_per_tick: float = 0.2,
        n_phases: int = 3,
        projection_seed: int = 42,
    ):
        self.text_encoder = text_encoder
        self.n_phases = n_phases
        self.words_per_tick = float(words_per_tick)
        self.ticks_per_word = max(1, int(round(1.0 / self.words_per_tick)))
        self._inner = PhaseTextAdapter(
            n_phases=n_phases, projection_seed=projection_seed,
        )
        self._queue: deque[str] = deque()
        self._prev_phases = np.zeros(n_phases)
        self._current_phases = np.zeros(n_phases)
        self._current_word: Optional[str] = None
        # Primed past max — first tick() will advance к first queued word
        self._ticks_since_advance = self.ticks_per_word

    def push_text(self, text: str) -> int:
        """Split text по whitespace, append words. Returns word count added."""
        if not text:
            return 0
        words = text.split()
        for w in words:
            if w.strip():
                self._queue.append(w)
        return len(words)

    def has_pending(self) -> bool:
        """True если queued OR currently mid-slerp на word."""
        return bool(self._queue) or self._ticks_since_advance < self.ticks_per_word

    @property
    def current_word(self) -> Optional[str]:
        return self._current_word

    @property
    def queue_size(self) -> int:
        return len(self._queue)

    def at_peak(self) -> bool:
        """True exactly at middle tick of current word-slot."""
        return (
            self._current_word is not None
            and self._ticks_since_advance == self.ticks_per_word // 2
        )

    def tick(self) -> np.ndarray:
        """Advance one tick. Returns current phase vector в [0, 2π]."""
        # Advance к next word if current slot exhausted
        if self._ticks_since_advance >= self.ticks_per_word:
            self._prev_phases = self._current_phases.copy()
            if self._queue:
                next_word = self._queue.popleft()
                self._current_word = next_word
                self._current_phases = self._inner.encode(next_word, self.text_encoder)
            else:
                self._current_word = None
                self._current_phases = np.zeros(self.n_phases)
            self._ticks_since_advance = 0

        # Raised-cosine blend на (cos, sin) basis — smooth slerp across wrap
        t = self._ticks_since_advance / self.ticks_per_word
        blend = 0.5 * (1.0 - np.cos(np.pi * t))
        prev_x = np.cos(self._prev_phases)
        prev_y = np.sin(self._prev_phases)
        curr_x = np.cos(self._current_phases)
        curr_y = np.sin(self._current_phases)
        x = (1.0 - blend) * prev_x + blend * curr_x
        y = (1.0 - blend) * prev_y + blend * curr_y
        result = np.arctan2(y, x) % (2 * np.pi)

        self._ticks_since_advance += 1
        return result

    def reset(self) -> None:
        """Clear queue + reset slerp state."""
        self._queue.clear()
        self._prev_phases = np.zeros(self.n_phases)
        self._current_phases = np.zeros(self.n_phases)
        self._current_word = None
        self._ticks_since_advance = self.ticks_per_word
