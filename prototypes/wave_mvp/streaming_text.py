"""StreamingTextAdapter — words delivered sequentially as wave events.

Replaces snapshot encoding (whole phrase → single 8-dim vector applied 1 tick)
с per-word streaming:
- push_text("calm relaxed peaceful") → words queued
- encode() each tick: возвращает текущее word embedding для ticks_per_word
  ticks, then advances к next, then zeros когда queue empty
- Words ARE the wave — temporal sequence через time, no audio conversion

Зависит от RealTextAdapter (text_adapter_real.py) — sentence-transformer
embedding per word + projection 384→8.
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from text_adapter_real import RealTextAdapter


class StreamingTextAdapter:
    """Per-word streaming с smooth interpolation между word embeddings.

    Делает text **true wave** — channels плавно lerp от prev word's embedding
    к current's через ticks_per_word ticks. Cosine ease (`0.5×(1-cos(πt))`)
    smooths transition: minimum velocity at boundaries (no step jump),
    max velocity middle.

    Result: каждое слово ramps in (~half ticks_per_word) и ramps out
    (next half) — natural acoustic-like envelope. Между phrases (queue
    empty) channels smoothly fade к zero.

    Cohesion emerges когда consecutive words have related embeddings
    (semantic continuity = small embedding deltas = smooth flow).
    Semantic discontinuity → larger lerp jumps but still smooth.
    """
    n_channels = 8

    def __init__(self, words_per_second: float = 3.0, dt: float = 0.1,
                 model_name: str = "all-MiniLM-L6-v2", seed: int = 42):
        self._inner = RealTextAdapter(model_name=model_name, seed=seed)
        self._queue: deque[str] = deque()
        # Two-buffer system: prev (что fade out) и current (что fade in).
        self._prev_embed = np.zeros(self.n_channels)
        self._current_embed = np.zeros(self.n_channels)
        self._current_word: Optional[str] = None
        self._ticks_per_word = max(1, int(1.0 / max(words_per_second * dt, 1e-6)))
        self._ticks_since_advance = self._ticks_per_word  # ready для first word

    def push_text(self, text: str) -> None:
        """Queue words from text. Splits on whitespace."""
        if not text:
            return
        for word in text.split():
            self._queue.append(word)

    def has_pending(self) -> bool:
        """True если still words to deliver или current word not finished
        ramping в/out."""
        return bool(self._queue) or self._ticks_since_advance < self._ticks_per_word

    @property
    def current_word(self) -> Optional[str]:
        """Word currently in slot (peak activation в middle of slot)."""
        return self._current_word

    def just_advanced(self) -> bool:
        """True если new word slot just started — first tick of transition."""
        return self._ticks_since_advance == 1 and self._current_word is not None

    def at_peak(self) -> bool:
        """True if current word at peak activation (middle of slot).

        Recommended trigger для memory.add — at this tick channels mostly
        reflect current word (90%+), prev word fully faded. Cleanest
        snapshot of «this word's wave at peak».
        """
        return (self._current_word is not None
                and self._ticks_since_advance == self._ticks_per_word // 2)

    def encode(self, _ignored=None) -> np.ndarray:
        """Per-tick smooth interpolation between prev and current word.

        Advance (slot transition) happens когда ticks_since_advance >= ticks_per_word:
        - current_embed becomes prev_embed
        - new word popped, encoded into current_embed
        - ticks_since_advance reset to 0

        Per tick: blend = cosine_ease(t), result = (1-blend)*prev + blend*current.
        """
        # Advance check
        if self._ticks_since_advance >= self._ticks_per_word:
            self._prev_embed = self._current_embed.copy()
            if self._queue:
                next_word = self._queue.popleft()
                self._current_word = next_word
                self._current_embed = self._inner.encode(next_word)
            else:
                self._current_word = None
                self._current_embed = np.zeros(self.n_channels)
            self._ticks_since_advance = 0

        # Cosine ease: smooth S-curve, [0, 1]
        t = self._ticks_since_advance / self._ticks_per_word
        blend = 0.5 * (1 - np.cos(np.pi * t))
        result = (1 - blend) * self._prev_embed + blend * self._current_embed

        self._ticks_since_advance += 1
        return result

    def reset(self) -> None:
        self._queue.clear()
        self._prev_embed = np.zeros(self.n_channels)
        self._current_embed = np.zeros(self.n_channels)
        self._current_word = None
        self._ticks_since_advance = self._ticks_per_word
