"""Spontaneous emission — V1 generator.spontaneous() porteр.

Surface a past pattern when current phase config matches it as a
z-score outlier above the rest of memory. Anti-duplicate gate prevents
re-firing same emission on consecutive ticks while phase config stable.

«Wave engine думает о…» — content surfaces сама когда current state
resonates с specific memory.

См. v1/src/wave_engine/generator.py spontaneous (lines 121-166).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.suppression_posterior import NEAR_SATURATED


# Conventions
SPONTANEOUS_MIN_MEMORY = 5      # below this — substrate too sparse (domain)
SPONTANEOUS_Z_THRESHOLD = 2.0   # 2σ outlier — universal stats convention
SPONTANEOUS_DUP_THRESHOLD = NEAR_SATURATED  # ≈ 0.95 «near-duplicate» gate
SPONTANEOUS_MIN_AGE_SECONDS = 2.0  # skip «just-arrived» entries (domain)


def spontaneous_recall(
    runtime,
    z_threshold: float = SPONTANEOUS_Z_THRESHOLD,
    duplicate_threshold: float = SPONTANEOUS_DUP_THRESHOLD,
    min_age_seconds: float = SPONTANEOUS_MIN_AGE_SECONDS,
    exclude_sources: Optional[set] = None,
) -> Optional[dict]:
    """Returns z-score outlier text-bound memory entry OR None.

    Pipeline (V1 generator.spontaneous):
      1. Build current phase probe (body + timewaves)
      2. Retrieve all text-bound entries past min_age
      3. Filter out exclude_sources (default {'voice'} — substrate doesn't
         echo own voice frames, only meaningful text emerges spontaneously)
      4. Anti-duplicate: skip if current ≈ last emission signature
      5. Z-score: top_sim - rest_mean / rest_std > threshold
      6. Mark signature, return {text, sim, z, age, source}
    """
    if exclude_sources is None:
        exclude_sources = {"voice"}
    memory = runtime.substrate.phase_memory
    if len(memory) < SPONTANEOUS_MIN_MEMORY:
        return None

    # Query от substrate's current semantic context — cortical_text slot
    # [0,8). 8-d encoding matches stored text-bound entries (post-restructure).
    cortical = getattr(runtime, "_cortical_channels", None)
    if cortical is None or cortical.shape[0] < 8:
        return None
    query = np.asarray(cortical[0:8], dtype=float) % (2 * np.pi)
    # No context yet — zero slot means no text input has happened
    if float(np.abs(query).sum()) < 0.01:
        return None
    now = runtime.loop.ts

    # Anti-duplicate: same query как last emission → skip
    last_sig = getattr(runtime, "_spontaneous_last_signature", None)
    if last_sig is not None and last_sig.shape == query.shape:
        from core.phase_memory import circular_similarity
        if circular_similarity(query, last_sig) > duplicate_threshold:
            return None

    results = memory.retrieve(
        query, top_k=len(memory), min_similarity=0.0,
        min_age_seconds=min_age_seconds, now=now,
    )
    # Filter к text-bound entries, exclude noisy/echo sources
    text_matches = [
        (sim, snap) for _idx, sim, snap in results
        if snap.context and snap.context.get("text")
           and snap.context.get("source") not in exclude_sources
    ]
    if len(text_matches) < 3:
        return None  # need enough rest для statistically meaningful z

    sims = np.array([s for s, _ in text_matches])
    top_sim, top_snap = text_matches[0]
    rest = sims[1:]
    rest_mean = float(rest.mean())
    rest_std = float(rest.std())
    if rest_std < 1e-6:
        return None  # degenerate distribution — no signal
    z = (top_sim - rest_mean) / rest_std
    if z <= z_threshold:
        return None

    # Mark signature к suppress same emission on next ticks
    runtime._spontaneous_last_signature = query.copy()
    return {
        "text": str(top_snap.context.get("text", ""))[:200],
        "source": str(top_snap.context.get("source", "")),
        "kind": str(top_snap.context.get("kind", "")),
        "sim": float(top_sim),
        "z": float(z),
        "age_seconds": float(max(0.0, now - top_snap.ts)),
    }
