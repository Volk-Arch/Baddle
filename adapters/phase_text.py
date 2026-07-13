"""PhaseTextAdapter — V1-parity text → phase vector projection.

Lifts text embedding (384-dim) к N phase channels via QR-orthonormal
projection + magnitude-preserving scale √(embed_dim/N) + tanh squash +
[0, 2π] mapping. Same text → same phases (deterministic), different text
→ different phases. QR гарантирует точно orthonormal basis (preserves
semantic distance via isometry).

V1 had n_phases=24 driving resonator input channels. V2's body substrate
N=3 (breath/hr/typing). Adapter outputs N=3 phases by default — они
blend into / overwrite body phases during text ingestion. Wave system
then «hears» the text as a body rhythm injection.

См. v1/src/wave_engine/adapters.py PhaseTextAdapter (lines 23-61) — math
перенесён точно: QR decomposition + scale, не Johnson-Lindenstrauss approx.
"""

from __future__ import annotations

import numpy as np

from .text import TextEncoder


# Default embedding dimension — sentence-transformer all-MiniLM-L6-v2 = 384.
# Larger models (mpnet=768, bge=1024) need different projection shape;
# adapter detects + rebuilds on first encode().
_DEFAULT_EMBED_DIM = 384

# Phase dimension for the TEXT phase_memory recall path (store + query must match).
# Measured: nearest-neighbour fidelity vs full cosine climbs 8d≈11% → 64d≈48% →
# 128d≈70% (phases drop magnitude → ~80% ceiling). 8 was the bottleneck. 64 = the
# usable knee for fuzzy associative recall (RAG still owns precise semantic recall;
# the wave path's real job is episodic/state-bound recall). NOT the cortical-slot
# adapters (those stay 8, reserved). Changing this is a clean-start for old text
# snapshots (shape-guarded → inert, regrow from use).
TEXT_PHASE_DIM = 64


class PhaseTextAdapter:
    """Projects sentence-transformer embedding к N phase channels.

    Pipeline (V1-parity, см. v1/wave_engine/adapters.py):
      text → encoder.encode() → embed_dim vector → QR-orthonormal projection
      (N × embed_dim) → × √(embed_dim/N) magnitude preservation → tanh() →
      [-1, 1] → +1 / *π → phases [0, 2π].

    Deterministic — same text always maps к same phases (projection seeded).
    QR-orthonormal preserves semantic distance via isometry over orthogonal
    basis (vs. Johnson-Lindenstrauss approximation в naive random projection).
    """

    def __init__(
        self,
        n_phases: int = 3,
        projection_seed: int = 42,
        embed_dim: int = _DEFAULT_EMBED_DIM,
    ):
        self.n_phases = n_phases
        self.projection_seed = projection_seed
        self._embed_dim = embed_dim
        self._scale: float = 1.0
        self._projection: np.ndarray | None = None
        self._build_projection(embed_dim)

    # The QR basis is deterministic per (seed, embed_dim) yet costs ~0.5s of CPU at 768² — and
    # call sites construct adapters ad hoc (every incident ingest built one; under a crash storm
    # those QRs alone strangled the drive loop through the GIL, free-run probe 2026-07-05).
    # One basis per process, shared by every adapter shape.
    _QR_CACHE: "dict[tuple[int, int], np.ndarray]" = {}

    def _build_projection(self, embed_dim: int) -> None:
        """QR-orthonormal projection — точно orthogonal basis, не approximation."""
        q = self._QR_CACHE.get((self.projection_seed, embed_dim))
        if q is None:
            rng = np.random.default_rng(self.projection_seed)
            random_matrix = rng.standard_normal((embed_dim, embed_dim))
            q, _ = np.linalg.qr(random_matrix)  # full orthonormal basis
            self._QR_CACHE[(self.projection_seed, embed_dim)] = q
        # Slice first n_phases columns, transpose → (n_phases, embed_dim)
        self._projection = q[:, : self.n_phases].T
        self._embed_dim = embed_dim
        # V1 magnitude preservation — projection contracts dim, scale compensates
        self._scale = float(np.sqrt(embed_dim / max(1, self.n_phases)))

    def encode(self, text: str, text_encoder: TextEncoder) -> np.ndarray:
        """Returns N-dim phase vector в [0, 2π]."""
        emb = text_encoder.encode(text)  # numpy 1D
        emb_arr = np.asarray(emb, dtype=float)
        # If embed_dim changed (different encoder model), rebuild projection
        if emb_arr.shape[0] != self._embed_dim:
            self._build_projection(emb_arr.shape[0])
        projected = (self._projection @ emb_arr) * self._scale  # N-dim
        squashed = np.tanh(projected)  # [-1, 1]
        phases = (squashed + 1.0) * np.pi  # [0, 2π]
        return phases

    def encode_embedding(self, embedding: "np.ndarray | list[float]") -> np.ndarray:
        """Project a precomputed embedding → N phase channels (no re-encode).

        Same projection as `encode`, minus the text_encoder step — lets a
        caller reuse a graph node's stored embedding to recover its semantic
        phase portrait cheaply (used by the analogy tuning-fork engine to
        score many nodes per query без LLM/ST round-trips). Deterministic.
        """
        emb_arr = np.asarray(embedding, dtype=float)
        if emb_arr.ndim != 1 or emb_arr.size == 0:
            return np.zeros(self.n_phases, dtype=float)
        if emb_arr.shape[0] != self._embed_dim:
            self._build_projection(emb_arr.shape[0])
        projected = (self._projection @ emb_arr) * self._scale  # N-dim
        squashed = np.tanh(projected)  # [-1, 1]
        return (squashed + 1.0) * np.pi  # [0, 2π]

    def encode_batch(
        self, texts: list[str], text_encoder: TextEncoder,
    ) -> np.ndarray:
        """Batch encode. Returns (N_texts, n_phases) array."""
        embs = text_encoder.encode_batch(texts)
        embs_arr = np.asarray(embs, dtype=float)
        if embs_arr.shape[1] != self._embed_dim:
            self._build_projection(embs_arr.shape[1])
        projected = (embs_arr @ self._projection.T) * self._scale  # (N, n_phases)
        squashed = np.tanh(projected)
        return (squashed + 1.0) * np.pi
