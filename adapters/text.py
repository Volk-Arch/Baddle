"""Text encoder adapters — the substrate's pluggable SEMANTIC embedder.

Encodes text → embedding (numpy array), stored in action-graph nodes and
projected to wave phase signatures; retrieved via cosine / circular similarity
for RAG + wave-resonance context. Three interchangeable backends, same
encode / encode_batch / to_graph_node / model_name surface:

- TextEncoder    — sentence-transformer (local frozen weights, MiniLM default).
                   Needs an HF model download; the original semantic path.
- APIEmbedder    — an OpenAI-compatible /v1/embeddings server (LM Studio etc.).
                   No local download; uses the user's own embedding model.
- CharTextEncoder — the substrate's self-grown char encoder (no external NN;
                   form not meaning — see docs/encoders-pipeline.md).

Selection: BADDLE_TEXT_ENCODER env (st|api|char) at boot, or live via
/api/config embedding_model. See docs/encoders-pipeline.md for the full
responsibility + influence map. См. docs/target-architecture.md § Layer 2.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from memory.graph import ActionGraph

if TYPE_CHECKING:  # pragma: no cover
    from core.char_encoder import CharEncoder


class _EncodeCache:
    """Bounded text→vector cache for FROZEN (deterministic) encoders.

    Embeddings of identical text are identical, yet autonomous loops re-encode
    stable strings every fire (analogy target, wave-search arc topic) and a
    single chat encodes its message ~3× (novelty check + RAG + wave). Caching
    skips the recompute — critical for APIEmbedder, where each miss is an
    LM Studio round-trip. NOT used by the char encoder (its basis grows, so the
    same text encodes differently over time). FIFO eviction."""

    def __init__(self, size: int = 512):
        self._size = int(size)
        self._d: dict[str, np.ndarray] = {}

    def get(self, key: str) -> "np.ndarray | None":
        return self._d.get(key)

    def put(self, key: str, val: np.ndarray) -> None:
        if key in self._d:
            return
        if len(self._d) >= self._size:
            self._d.pop(next(iter(self._d)))  # evict oldest (insertion order)
        self._d[key] = val


DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbedderUnavailable(RuntimeError):
    """Raised when an external embedder (LM Studio / Nomic) can't be reached.
    Callers wrap encode() в try/except и degrade gracefully (skip ingest,
    return empty chain). The exception is the loud signal — substrate's
    honest «...тишина...» response is the user-visible signal."""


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
        self._cache = _EncodeCache()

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
        """Text → embedding (numpy 1D float). Cached (frozen weights)."""
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        out = self._model.encode(text, convert_to_numpy=True)
        self._cache.put(text, out)
        return out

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


class APIEmbedder:
    """Semantic embedder backed by an OpenAI-compatible /v1/embeddings server.

    Drop-in for TextEncoder — same encode / encode_batch / to_graph_node /
    model_name surface. POSTs to {api_url}/v1/embeddings with the chosen
    embedding model (e.g. LM Studio's text-embedding-nomic-embed-text-v2-moe,
    768-d). No local download — uses the user's OWN running embedder, so the
    semantic path works where the sentence-transformer MiniLM never loads.

    Loud-on-failure: a failed request → `EmbedderUnavailable` exception (not
    silent zeros — that caused identical-phase collapse where every text
    encoded to the same `(0, 0, ..., 0) → π·N` vector and wave_walk returned
    one snapshot repeatedly). Callers wrap encode() в try/except already;
    failure → ingest skipped, chain empty, substrate honestly «...тишина...»
    rather than producing falsely-coherent recall on phantom embeddings.
    `_dim` is corrected от the first success.
    """

    def __init__(
        self,
        api_url: str = "http://localhost:1234",
        model: str = "",
        api_key: str = "",
        dim: int = 768,
        timeout: float = 30.0,
    ):
        self.api_url = (api_url or "").rstrip("/")
        self.model_name = model  # reported by /api/config GET
        self.api_key = api_key or ""
        self._dim = int(dim)
        self.timeout = float(timeout)
        self._cache = _EncodeCache()

    def _ensure_model(self) -> None:
        """No local model to load — interface parity with TextEncoder."""

    def _request(self, inputs: list[str]) -> list | None:
        """POST inputs → list of embedding vectors, or None on any failure."""
        import json
        import urllib.request

        url = f"{self.api_url}/v1/embeddings"
        body = json.dumps({"model": self.model_name, "input": inputs}).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                d = json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
        data = d.get("data") or []
        vecs = [item.get("embedding") for item in data if item.get("embedding")]
        if vecs:
            self._dim = len(vecs[0])
        return vecs or None

    def encode(self, text: str) -> np.ndarray:
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        vecs = self._request([text])
        if not vecs:
            raise EmbedderUnavailable(
                f"APIEmbedder unreachable at {self.api_url} "
                f"(model={self.model_name!r}). Substrate's wave path skipped — "
                f"better honest silence than zero-vector collapse."
            )
        out = np.asarray(vecs[0], dtype=np.float32)
        self._cache.put(text, out)
        return out

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._request(list(texts))
        if not vecs or len(vecs) != len(texts):
            raise EmbedderUnavailable(
                f"APIEmbedder unreachable at {self.api_url} "
                f"(model={self.model_name!r})"
            )
        return np.asarray(vecs, dtype=np.float32)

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
