"""PhoneticTextAdapter — text → IPA → pseudo-audio → cochlear phases.

The substrate's PHONETIC text channel. Replaces PhaseTextAdapter's QR-projection
(embedder → 8-d body-shaped phases) for the cortical input slots: text is
synthesised as pseudo-audio and run through the SAME CochlearPhaseAdapter the
microphone uses. Substrate doesn't distinguish source — text and voice feed
one function, one slot range. This is the «one path for text and audio»
target (см. docs/encoders-pipeline.md once written).

What this is NOT:
- NOT the episodic/RAG text path. That continues to use PhaseTextAdapter(64)
  + felt_stamp → phase_memory (process/chat.py, process/llm_gateway.py).
  Embedder lives там; this adapter only feeds the cortical_resonator.

Cache: text → audio is deterministic-with-seed; phases are deterministic from
audio. A small FIFO cache keeps the cost down for repeated probes (analogy
camertone hits the same string many times)."""

from __future__ import annotations

import numpy as np

from core.phoneme_synthesizer import text_to_audio
from adapters.phase_cochlear import CochlearPhaseAdapter


# Cortical-input dimensionality for the phonemic slot. Centralised so width
# changes don't ripple through call sites. Sits inside CorticalResonator's
# 24 total input channels — the remaining 3 carry body broadcast
# (breath/hr/typing → cortex perception of the body).
PHONEMIC_DIM = 21


class _BoundedCache:
    """FIFO text→phases cache. Skips the synth + cochlear pipeline на repeats."""

    def __init__(self, size: int = 256):
        self._size = int(size)
        self._d: dict[str, np.ndarray] = {}

    def get(self, key: str) -> "np.ndarray | None":
        return self._d.get(key)

    def put(self, key: str, val: np.ndarray) -> None:
        if key in self._d:
            return
        if len(self._d) >= self._size:
            self._d.pop(next(iter(self._d)))
        self._d[key] = val


class PhoneticTextAdapter:
    """text → 24-channel cochlear phase signature (одна функция для текста и звука).

    encode(text) — primary entry. Empty text returns zeros (silent channel).
    encode_silent() — explicit zeros for callers gating on presence.
    """

    def __init__(self, n_channels: int = PHONEMIC_DIM, sr: int = 22050):
        self.n_channels = int(n_channels)
        self._cochlear = CochlearPhaseAdapter(n_channels=self.n_channels, sr=sr)
        self._cache = _BoundedCache()

    def encode(self, text: str) -> np.ndarray:
        """text → (n_channels,) phases ∈ [0, 2π).

        Silent text → zeros. If phonemizer / espeak-ng isn't available, falls
        through to zeros so callers in hot paths don't crash — substrate just
        receives a silent channel that tick.
        """
        text = (text or "").strip()
        if not text:
            return np.zeros(self.n_channels)
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        try:
            audio = text_to_audio(text)
            phases = self._cochlear.encode(audio)
        except Exception:
            return np.zeros(self.n_channels)
        self._cache.put(text, phases)
        return phases

    def encode_silent(self) -> np.ndarray:
        return np.zeros(self.n_channels)
