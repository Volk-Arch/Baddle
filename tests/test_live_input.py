"""Continuous input — the char encoder → cortical text-slot phases (transient).
Pure (no Runtime / sentence-transformer): CharEncoder + PhaseTextAdapter are numpy."""

import math

import numpy as np

from adapters.phase_text import PhaseTextAdapter
from core.char_encoder import CharEncoder


def _enc(corpus="субстрат чувствует что ты печатаешь "):
    e = CharEncoder()
    e.absorb(corpus * 40)
    return e


def test_char_buffer_to_eight_cortical_phases():
    e = _enc()
    adapter = PhaseTextAdapter(n_phases=8, embed_dim=e.output_dim)
    phases = adapter.encode_embedding(e.embed("привет как дела"))
    assert phases.shape == (8,)
    assert np.all(phases >= 0.0) and np.all(phases <= 2 * math.pi + 1e-6)


def test_same_buffer_deterministic():
    e = _enc()
    adapter = PhaseTextAdapter(n_phases=8, embed_dim=e.output_dim)
    a = adapter.encode_embedding(e.embed("тестовый буфер"))
    b = adapter.encode_embedding(e.embed("тестовый буфер"))
    assert np.allclose(a, b)


def test_different_buffer_different_phases():
    e = _enc()
    adapter = PhaseTextAdapter(n_phases=8, embed_dim=e.output_dim)
    a = adapter.encode_embedding(e.embed("аааа"))
    b = adapter.encode_embedding(e.embed("совсем другой текст zzz"))
    assert not np.allclose(a, b)


def test_char_adapter_no_dim_thrash():
    # char output_dim (32) must NOT match ST default (384) → the live adapter is a
    # separate instance so it never rebuilds the ST adapter's projection.
    e = _enc()
    assert e.output_dim != 384
    adapter = PhaseTextAdapter(n_phases=8, embed_dim=e.output_dim)
    before = adapter._projection.shape
    adapter.encode_embedding(e.embed("a"))
    adapter.encode_embedding(e.embed("bb"))
    assert adapter._projection.shape == before  # no rebuild between same-dim calls
