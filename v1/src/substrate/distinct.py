"""distinct() + cosine_similarity — substrate primitives для NAND architecture.

`distinct(a, b) = 1 - cos_sim` — мера различия embedding'ов в [0, 1].
Equivalent к predictive error (Free Energy). Используется по всему коду
для distance-based decisions (consolidation merge, pump scout, dispatcher).

`cosine_similarity` — raw cosine, base для distinct.

`distinct_decision(d)` — mapping d → CONFIRM/CONFLICT/EXPLORE label
для NAND tick architecture (см. docs/nand-architecture.md).

W18 closure 2026-05-02: extracted из src/main.py (был shared utilities
header) в substrate/ package. Dead `StreamCfg` dataclass dropped.
"""

import numpy as np
from ..utils import clamp01


# ── math helpers ──────────────────────────────────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def distinct(a: np.ndarray, b: np.ndarray) -> float:
    """NAND-architecture primitive: d = 1 - cos_sim, normalized to [0,1].

    d ≈ 0    → согласие (CONFIRM)
    d ≈ 0.5  → конфликт (EXPLORE / branching)
    d ≈ 1    → отрицание (CONFLICT)

    Equivalent to predictive error (Free Energy).
    See docs/nand-architecture.md
    """
    if len(a) == 0 or len(b) == 0:
        return 0.5  # unknown → middle
    sim = cosine_similarity(a, b)
    # cosine may return [-1, 1] for non-normalized. Clamp and transform.
    return clamp01((1.0 - sim) / 2.0 if sim < 0 else 1.0 - sim)


# Default distinct-zone thresholds. Single source — все consumers (CognitiveState
# init, _classify_zones, _make_horizon_snapshot fallback) используют этот const.
# Production uses per-instance `horizon.tau_in` / `horizon.tau_out` (live tunable
# через CognitiveState); defaults применяются если horizon недоступен.
DEFAULT_TAU_IN = 0.3
DEFAULT_TAU_OUT = 0.7


def distinct_decision(d: float, tau_in: float = DEFAULT_TAU_IN,
                       tau_out: float = DEFAULT_TAU_OUT) -> str:
    """Decision output from distinct().

    d < tau_in  → CONFIRM  (согласие, усиление связи)
    d > tau_out → CONFLICT (конфликт, ветвление или архив)
    else        → EXPLORE  (зона неопределённости, требует данных)
    """
    if d < tau_in:
        return "CONFIRM"
    if d > tau_out:
        return "CONFLICT"
    return "EXPLORE"
