"""PhaseTextAdapter — V1-style text → phase vector projection.

Lifts text embedding (384-dim) к N phase channels via random orthonormal
projection + tanh squash + [0, 2π] mapping. Same text → same phases
(deterministic), different text → different phases.

V1 had n_phases=24 driving resonator input channels. V2's body substrate
N=3 (breath/hr/typing). Adapter outputs N=3 phases by default — they
blend into / overwrite body phases during text ingestion. Wave system
then «hears» the text as a body rhythm injection.

См. v1/src/wave_engine/adapters.py PhaseTextAdapter (lines 23-61).
"""

from __future__ import annotations

import numpy as np

from .text import TextEncoder


# Default embedding dimension — sentence-transformer all-MiniLM-L6-v2 = 384.
# Larger models (mpnet=768, bge=1024) need different projection shape;
# adapter detects + rebuilds on first encode().
_DEFAULT_EMBED_DIM = 384


class PhaseTextAdapter:
    """Projects sentence-transformer embedding к N phase channels.

    Pipeline:
      text → encoder.encode() → 384-dim vector → projection (N × 384) →
      scale × tanh() → squashed [-1, 1] → +1 / *π → phases [0, 2π].

    Deterministic — same text always maps к same phases (projection matrix
    seeded). Random matrix preserves semantic distance approximately:
    similar text → similar phases.
    """

    def __init__(
        self,
        n_phases: int = 3,
        projection_seed: int = 42,
        scale: float = 1.0,
        embed_dim: int = _DEFAULT_EMBED_DIM,
    ):
        self.n_phases = n_phases
        self.projection_seed = projection_seed
        self.scale = scale
        self._embed_dim = embed_dim
        self._projection: np.ndarray | None = None
        self._build_projection(embed_dim)

    def _build_projection(self, embed_dim: int) -> None:
        rng = np.random.default_rng(self.projection_seed)
        # Random matrix, row-normalized — approximates orthonormal projection
        # для high-dim → low-dim (Johnson-Lindenstrauss-style).
        m = rng.standard_normal((self.n_phases, embed_dim))
        m /= np.linalg.norm(m, axis=1, keepdims=True)
        self._projection = m
        self._embed_dim = embed_dim

    def encode(self, text: str, text_encoder: TextEncoder) -> np.ndarray:
        """Returns N-dim phase vector в [0, 2π]."""
        emb = text_encoder.encode(text)  # numpy 1D
        emb_arr = np.asarray(emb, dtype=float)
        # If embed_dim changed (different encoder model), rebuild projection
        if emb_arr.shape[0] != self._embed_dim:
            self._build_projection(emb_arr.shape[0])
        projected = self._projection @ emb_arr  # N-dim
        squashed = np.tanh(projected * self.scale)  # [-1, 1]
        phases = (squashed + 1.0) * np.pi  # [0, 2π]
        return phases

    def encode_batch(
        self, texts: list[str], text_encoder: TextEncoder,
    ) -> np.ndarray:
        """Batch encode. Returns (N_texts, n_phases) array."""
        embs = text_encoder.encode_batch(texts)
        embs_arr = np.asarray(embs, dtype=float)
        if embs_arr.shape[1] != self._embed_dim:
            self._build_projection(embs_arr.shape[1])
        projected = embs_arr @ self._projection.T  # (N, n_phases)
        squashed = np.tanh(projected * self.scale)
        return (squashed + 1.0) * np.pi
