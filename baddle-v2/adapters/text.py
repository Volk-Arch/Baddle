"""Text encoder adapter — sentence-transformer wrapper для substrate input.

Frozen pretrained weights. Encodes text → embedding (numpy array). Stored
в action graph nodes; retrievable via cosine similarity для RAG context.

См. ../../docs/target-architecture.md § Layer 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from memory.graph import ActionGraph


DEFAULT_MODEL = "all-MiniLM-L6-v2"


class TextEncoder:
    """Sentence-transformer text encoder. Lazy model load + class-level cache.

    Default 'all-MiniLM-L6-v2' — 384-dim embeddings, 22MB, fast.
    Same input → deterministic same output (frozen weights).

    `_CACHED_MODELS` — class-level dict keyed by model_name. Shared across
    all TextEncoder instances → sentence-transformer loads once per pytest
    run / per process, не per Runtime(). Critical для test speed.
    """

    _CACHED_MODELS: dict = {}

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name

    @property
    def _model(self):
        cached = TextEncoder._CACHED_MODELS.get(self.model_name)
        if cached is None:
            from sentence_transformers import SentenceTransformer
            cached = SentenceTransformer(self.model_name)
            TextEncoder._CACHED_MODELS[self.model_name] = cached
        return cached

    def _ensure_model(self) -> None:
        """Force-load model (back-compat; property does it lazily anyway)."""
        _ = self._model

    def encode(self, text: str) -> np.ndarray:
        """Text → embedding (numpy 1D float)."""
        return self._model.encode(text, convert_to_numpy=True)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Batch encode. Returns (N, D) array."""
        return self._model.encode(texts, convert_to_numpy=True)

    def to_graph_node(
        self,
        graph: ActionGraph,
        text: str,
        node_type: str = "user_message",
        topic: str = "chat",
        confidence: float = 0.5,
        extras: dict[str, Any] | None = None,
    ) -> int:
        """Encode text + add node к graph. Returns node_id."""
        emb = self.encode(text)
        return graph.add_node(
            text=text,
            node_type=node_type,
            confidence=confidence,
            embedding=emb.tolist(),
            topic=topic,
            extras=extras,
        )
