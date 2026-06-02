"""Char-level encoder — substrate's wave-domain understanding of text.

Replaces sentence-transformer's static black-box embedding с online co-
occurrence learning + SVD basis. Substrate's character emerges от accumulated
text use — most-used patterns become sharper representations; foreign topics
stay blurry until experienced.

Two outputs per text:
- `embed(text)` → top-K SVD-projected vector (default K=32) для similarity / RAG.
- `phase_sequence(text)` → angle per char от 2D SVD projection — text as
  wave signal (cortical input feed in future).

Paradigm role: closes the «non-wave piece» dyad sentence-transformer covered.
Substrate-grown vocabulary signature replaces external NN. Cold-start poor
by design — quality scales с substrate's contact с user's actual text corpus.

См. planning/roadmap.md § Char-level + co-occurrence SVD encoder.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


# ── Fixed vocabulary ───────────────────────────────────────────────────────
# Substrate recognizes these symbols at tick 0; everything else maps к UNK.
# Lowercase normalization applied — substrate hears rhythm, не case style.
_VOCAB_LIST = (
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    " .,!?-:;()\"'\n\t/_"
)
_VOCAB_MAP: dict[str, int] = {c: i for i, c in enumerate(_VOCAB_LIST)}
UNK_INDEX: int = len(_VOCAB_LIST)
VOCAB_SIZE: int = len(_VOCAB_LIST) + 1  # +1 для UNK


def _normalize_char(c: str) -> str:
    """Lowercase + map common variants. Returns single char."""
    if not c:
        return ""
    c = c.lower()
    if c == "ё":
        return "ё"  # keep ё distinct от е — rhythm signature
    return c


def normalize_chars(text: str) -> list[str]:
    """Normalize text → list of single chars (skips empty)."""
    return [_normalize_char(c) for c in text if c]


# ── Char encoder ───────────────────────────────────────────────────────────


class CharEncoder:
    """Online char-level encoder via accumulated co-occurrence + SVD.

    Each `absorb(text)` updates pairwise co-occurrence counts within rolling
    window. SVD recomputed lazily after `recompute_interval` chars accumulated.
    `embed(text)` returns SVD-projected vector pooled over text chars.

    Substrate-grown: starts blank, learns от text fed via absorb. After ~1k-10k
    chars typical patterns become distinguishable; richer corpus → richer basis.

    Не thread-safe. Persistence via to_dict/from_dict.
    """

    def __init__(
        self,
        output_dim: int = 32,
        window: int = 10,
        recompute_interval: int = 500,
    ):
        if output_dim < 1 or output_dim > VOCAB_SIZE:
            raise ValueError(f"output_dim must be в [1, {VOCAB_SIZE}]")
        if window < 1:
            raise ValueError("window must be >= 1")
        self.output_dim = output_dim
        self.window = window
        self.recompute_interval = recompute_interval

        # Co-occurrence matrix: weight of pair (i, j) seen within window
        self.cooccur = np.zeros((VOCAB_SIZE, VOCAB_SIZE), dtype=np.float32)
        self.total_chars: int = 0

        # SVD state — lazy recompute
        self._U: Optional[np.ndarray] = None   # (VOCAB_SIZE, output_dim)
        self._S: Optional[np.ndarray] = None   # (output_dim,)
        self._chars_since_svd: int = 0
        self._dirty: bool = False

    # ── Updates ───────────────────────────────────────────────────────────

    def absorb(self, text: str) -> int:
        """Update co-occurrence matrix от text. Returns # chars processed."""
        if not text:
            return 0
        chars = normalize_chars(text)
        indices = [_VOCAB_MAP.get(c, UNK_INDEX) for c in chars]
        n = len(indices)
        if n == 0:
            return 0

        # Pairwise co-occurrence within window, linear decay weight
        w = self.window
        for i in range(n):
            ci = indices[i]
            lo = max(0, i - w)
            hi = min(n, i + w + 1)
            for j in range(lo, hi):
                if j == i:
                    continue
                dist = abs(j - i)
                weight = (w - dist + 1) / w  # ∈ [1/w, 1.0]
                cj = indices[j]
                self.cooccur[ci, cj] += weight

        self.total_chars += n
        self._chars_since_svd += n
        self._dirty = True
        return n

    def _maybe_recompute_svd(self) -> None:
        """Recompute SVD basis if enough new data has accumulated."""
        if not self._dirty:
            return
        if self._U is not None and self._chars_since_svd < self.recompute_interval:
            return
        if self.total_chars < 2:
            return  # nothing к factorize

        # Smoothing + symmetric form (cooccur is asymmetric in general)
        m = self.cooccur + 1e-3  # additive smoothing — avoids zero rows
        m = 0.5 * (m + m.T)       # symmetric → real eigenvalues

        try:
            U, S, _ = np.linalg.svd(m, full_matrices=False)
        except np.linalg.LinAlgError:
            return  # singular — try again next absorb

        # Truncate к output_dim
        self._U = U[:, : self.output_dim].astype(np.float32)
        self._S = S[: self.output_dim].astype(np.float32)
        self._chars_since_svd = 0
        self._dirty = False

    # ── Queries ───────────────────────────────────────────────────────────

    def embed(self, text: str) -> np.ndarray:
        """Embedding vector для text. Returns shape (output_dim,) float32.

        Cold start (no SVD yet): one-hot-mean fallback projected к output_dim
        via fixed truncation. Quality poor until ~recompute_interval chars
        absorbed.
        """
        self._maybe_recompute_svd()
        chars = normalize_chars(text)
        indices = [_VOCAB_MAP.get(c, UNK_INDEX) for c in chars]
        if not indices:
            return np.zeros(self.output_dim, dtype=np.float32)

        if self._U is None:
            # Cold start: one-hot mean truncated к output_dim
            vec = np.zeros(VOCAB_SIZE, dtype=np.float32)
            for idx in indices:
                vec[idx] += 1.0
            vec /= len(indices)
            out = vec[: self.output_dim]
        else:
            # Mean of SVD char vectors
            out = self._U[indices].mean(axis=0)

        norm = float(np.linalg.norm(out))
        if norm > 0:
            out = out / norm
        return out.astype(np.float32)

    def phase_sequence(self, text: str) -> list[float]:
        """Per-char phase angle ∈ [0, 2π).

        Trained: atan2(U[idx, 1], U[idx, 0]) — angle in 2D PCA-style basis.
        Similar-context chars (close in co-occurrence) → close phases.
        Cold start: index-based fallback `2π · idx / VOCAB_SIZE`.
        """
        self._maybe_recompute_svd()
        chars = normalize_chars(text)
        indices = [_VOCAB_MAP.get(c, UNK_INDEX) for c in chars]
        if not indices:
            return []

        if self._U is None or self._U.shape[1] < 2:
            return [
                (2.0 * math.pi * idx / VOCAB_SIZE) % (2.0 * math.pi)
                for idx in indices
            ]
        u0 = self._U[:, 0]
        u1 = self._U[:, 1]
        return [
            float(math.atan2(u1[idx], u0[idx])) % (2.0 * math.pi)
            for idx in indices
        ]

    def typicality(self, text: str) -> float:
        """Perceptual FLUENCY with this text's FORM — mean log P(next | cur)
        under the learned co-occurrence model. High (less negative) = a shape the
        substrate has read before (real language); low = alien (key-mash noise).

        The substrate's OWN structure signal, ORTHOGONAL to embedder distance:
        distance asks «have I seen this MEANING», typicality asks «does this look
        like language at all». Self-grown — cold / thin corpus → flat (no
        discrimination; an infant accepts every shape), sharpens as it reads more.
        Empty / single-char (no transition) → 0.0. Reads the co-occurrence counts
        directly (no SVD needed). See core/appraisal.form_learnability."""
        indices = [_VOCAB_MAP.get(c, UNK_INDEX) for c in normalize_chars(text)]
        if len(indices) < 2:
            return 0.0
        c = self.cooccur
        rowsum = c.sum(axis=1)
        eps = 1e-3
        n_sym = c.shape[0]
        total = 0.0
        for a, b in zip(indices, indices[1:]):
            p = (float(c[a, b]) + eps) / (float(rowsum[a]) + eps * n_sym)
            total += math.log(p)
        return total / (len(indices) - 1)

    # ── Persistence ───────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        d = {
            "output_dim": self.output_dim,
            "window": self.window,
            "recompute_interval": self.recompute_interval,
            "total_chars": self.total_chars,
            "cooccur": self.cooccur.tolist(),
            "_chars_since_svd": self._chars_since_svd,
            "_dirty": self._dirty,
        }
        if self._U is not None and self._S is not None:
            d["_U"] = self._U.tolist()
            d["_S"] = self._S.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CharEncoder":
        inst = cls(
            output_dim=int(d.get("output_dim", 32)),
            window=int(d.get("window", 10)),
            recompute_interval=int(d.get("recompute_interval", 500)),
        )
        inst.total_chars = int(d.get("total_chars", 0))
        co = d.get("cooccur")
        if co is not None:
            inst.cooccur = np.asarray(co, dtype=np.float32)
        inst._chars_since_svd = int(d.get("_chars_since_svd", 0))
        inst._dirty = bool(d.get("_dirty", False))
        u = d.get("_U")
        s = d.get("_S")
        if u is not None and s is not None:
            inst._U = np.asarray(u, dtype=np.float32)
            inst._S = np.asarray(s, dtype=np.float32)
        return inst
