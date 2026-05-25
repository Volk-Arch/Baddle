"""Text encoder adapter — sentence-transformer wrapper для substrate input.

Frozen pretrained weights. Encodes text → embedding (numpy array). Stored
в action graph nodes; retrievable via cosine similarity для RAG context.

См. ../../docs/target-architecture.md § Layer 2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from memory.graph import ActionGraph

if TYPE_CHECKING:  # pragma: no cover
    from core.char_encoder import CharEncoder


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


# Label shown in the embedding-model selector / reported by /api/config.
# Selecting it swaps the runtime's text_encoder to the substrate's OWN char
# encoder — no external sentence-transformer.
CHAR_ENCODER_LABEL = "char (self-grown)"


class CharTextEncoder:
    """Drop-in TextEncoder replacement backed by the substrate's CharEncoder.

    Same .encode / .encode_batch / .to_graph_node surface, so every existing
    call site (graph RAG cosine, wave-resonance phase signatures, analogy,
    memory search) routes through the substrate-grown char basis instead of the
    external sentence-transformer. Fully self-contained — understanding grows
    from the user's actual text, no frozen pretrained weights. Cold-start poor
    by design; sharpens as the substrate absorbs the user's corpus.

    Wraps an EXISTING CharEncoder (the one Runtime.absorb feeds each message),
    so the retrieval basis and the learned basis are the same object.

    Embeddings are output_dim-wide (default 32) vs the ST 384 — a different,
    lower-dim space. A store mixing the two is not comparable; cosine_similarity
    guards mismatched dims, so this is a CLEAN-START swap (cold or fresh data).
    """

    def __init__(self, char_encoder: "CharEncoder"):
        self._char = char_encoder
        self.model_name = CHAR_ENCODER_LABEL

    def _ensure_model(self) -> None:
        """No external model to load — interface parity with TextEncoder."""

    def encode(self, text: str) -> np.ndarray:
        return self._char.embed(text)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._char.output_dim), dtype=np.float32)
        return np.stack([self._char.embed(t) for t in texts])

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
