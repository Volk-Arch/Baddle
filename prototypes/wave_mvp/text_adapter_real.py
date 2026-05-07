"""Real TextAdapter using sentence-transformers.

Replaces stub `TextAdapter.encode(hash → sin pattern)` with semantic
sentence embedding through `all-MiniLM-L6-v2` (~80MB pretrained model).

Result: text «calm relaxed peaceful» и «excited engaged active» get
embeddings that are **semantically far** в embedding space → projected
8-dim channels reflect this distance → coherent group of channels per
text mood → oscillators sync per group → modality conflict detection
works on actual semantics (не hash collisions).

Projection 384-dim → 8-dim через fixed random matrix (seed=42 для
reproducibility). PCA fit на small corpus would be slightly better но
this is MVP.

Usage:
    from text_adapter_real import RealTextAdapter
    adapter = RealTextAdapter()                    # downloads model first time
    encoder = UniversalEncoder([adapter, ...])     # plug in вместо stub TextAdapter
"""
from __future__ import annotations

import numpy as np
from typing import Optional


class RealTextAdapter:
    """Sentence-transformer based text → 8 channels.

    First call loads ~80MB model from HuggingFace cache (one-time).
    Subsequent encode() calls fast (~5-20ms на CPU per text, batched
    parallelizable до 100s of texts/second).
    """
    n_channels = 8

    _model = None  # Lazy class-level cache (one model для всех instances)
    _projection = None

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", seed: int = 42):
        self.model_name = model_name
        self._ensure_model()
        # Projection 384 → 8 dims. Fixed seed → reproducible mapping
        # across runs. Each adapter instance может иметь own seed для
        # diversity если нужна.
        rng = np.random.default_rng(seed)
        # Orthonormal random projection (8 × 384) — preserves angular distances
        # лучше чем raw random. QR decomposition даёт (384, 384) orthogonal,
        # take first 8 columns and transpose → (8, 384) с orthonormal rows.
        random_matrix = rng.standard_normal((384, 384))
        q, _ = np.linalg.qr(random_matrix)  # q shape (384, 384) orthogonal
        type(self)._projection = q[:, :self.n_channels].T  # (8, 384) orthonormal rows

    @classmethod
    def _ensure_model(cls):
        """Lazy-load model на first instantiation."""
        if cls._model is None:
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer("all-MiniLM-L6-v2")

    # Scale factor для projection — orthonormal projection 384→8 теряет
    # magnitude (each component ~1/sqrt(48)). Multiply чтобы attain
    # similar scale как у других adapters (typical [-1, 1] range).
    _PROJECTION_SCALE = float(np.sqrt(384 / 8))  # ≈ 6.93

    def encode(self, text: Optional[str]) -> np.ndarray:
        if not text:
            return np.zeros(self.n_channels)
        # SentenceTransformer.encode возвращает (384,) для single text
        full_embedding = self._model.encode(text, convert_to_numpy=True,
                                             show_progress_bar=False)
        # Project к 8-dim + scale + bound через tanh
        projected = (self._projection @ full_embedding) * self._PROJECTION_SCALE
        return np.tanh(projected)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode list of texts efficiently. Returns (n_texts, n_channels)."""
        if not texts:
            return np.zeros((0, self.n_channels))
        full = self._model.encode(texts, convert_to_numpy=True,
                                  show_progress_bar=False)
        # Project (n_texts, 384) @ (384, 8).T → (n_texts, 8)
        projected = (full @ self._projection.T) * self._PROJECTION_SCALE
        return np.tanh(projected)
