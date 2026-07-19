"""PhaseTextAdapter — text → phase vector projection.

Lifts a text embedding к N phase channels: unit-norm → Gaussian projection
→ tanh squash → [0, 2π]. Same text → same phases (deterministic), different
text → different phases. A Gaussian row's own norm sets the scale, so the
projected components land at ~N(0,1) and tanh spans its range — см.
`_build_projection` for why the earlier QR-orthonormal basis + √(embed_dim/N)
scale collapsed every text into a band around π.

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

    Pipeline:
      text → encoder.encode() → embed_dim vector → unit-norm → Gaussian
      projection (N × embed_dim) → tanh() → [-1, 1] → +1 / *π → phases [0, 2π].

    Deterministic — same text always maps к same phases (projection seeded).
    Johnson-Lindenstrauss: a random Gaussian projection preserves distances in
    expectation, and unlike an orthonormal basis every row mixes all input
    dimensions — which is what survives the per-component tanh (measured).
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
        self._projection: np.ndarray | None = None
        self._build_projection(embed_dim)

    def _build_projection(self, embed_dim: int) -> None:
        """Gaussian projection — a row's norm IS the scale, so components land at ~N(0,1).

        Was a QR-orthonormal basis × √(embed_dim / n_phases). That scale restored the projected
        VECTOR NORM — but `tanh` is a PER-COMPONENT nonlinearity, and a unit-norm vector spread
        over N components sits at ~1/√N each. So tanh never left its linear region (measured
        mean|x| = 0.10) and every text collapsed into a band around π: different words scored 0.89
        phase-proximity against a 0.004 random floor, using 5% of the circle. `belief_core._project`
        already carries exactly this correction and names the failure — «under-scaled input
        collapses all concepts to π».

        A standard-normal row has norm ~√embed_dim, so row·ê ~ N(0,1) with no scale constant at
        all. Measured on 105 word pairs against embedder cosine: usable phase range 0.124 → 0.710
        (×5.7) with the meaning-correlation unchanged (0.709 → 0.688). The QR isometry argument is
        real inside the linear subspace, but loses once a per-component squash follows it — QR at
        the same corrected scale drops the correlation to 0.441.

        ⚠ Text phase codes change wholesale: snapshots and `phases_at_creation` tags written by the
        old projection no longer match new queries. Clean start for text-addressed recall, not a
        migration. All live encoders share this projection, so they stay mutually consistent.
        """
        self._projection = (np.random.default_rng(self.projection_seed)
                            .standard_normal((self.n_phases, embed_dim)))
        self._embed_dim = embed_dim

    def encode(self, text: str, text_encoder: TextEncoder) -> np.ndarray:
        """Returns N-dim phase vector в [0, 2π]."""
        emb = text_encoder.encode(text)  # numpy 1D
        emb_arr = np.asarray(emb, dtype=float)
        # If embed_dim changed (different encoder model), rebuild projection
        if emb_arr.shape[0] != self._embed_dim:
            self._build_projection(emb_arr.shape[0])
        # Unit-norm input is what makes the projected components ~N(0,1) — the substrate's own
        # grown char-encoder fallback doesn't normalise, and an under-norm vector would put tanh
        # back in its linear region (the collapse this adapter was just fixed for).
        unit = emb_arr / (np.linalg.norm(emb_arr) + 1e-9)
        squashed = np.tanh(self._projection @ unit)  # [-1, 1]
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
        unit = emb_arr / (np.linalg.norm(emb_arr) + 1e-9)
        squashed = np.tanh(self._projection @ unit)  # [-1, 1]
        return (squashed + 1.0) * np.pi  # [0, 2π]

    def encode_batch(
        self, texts: list[str], text_encoder: TextEncoder,
    ) -> np.ndarray:
        """Batch encode. Returns (N_texts, n_phases) array."""
        embs = text_encoder.encode_batch(texts)
        embs_arr = np.asarray(embs, dtype=float)
        if embs_arr.shape[1] != self._embed_dim:
            self._build_projection(embs_arr.shape[1])
        unit = embs_arr / (np.linalg.norm(embs_arr, axis=1, keepdims=True) + 1e-9)
        squashed = np.tanh(unit @ self._projection.T)  # (N_texts, n_phases)
        return (squashed + 1.0) * np.pi
