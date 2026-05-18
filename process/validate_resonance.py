"""Associative search validation harness — diagnostic probe surface.

Quality benchmark для `Runtime.find_resonant` (and future `char_encoder.embed`
parallel). Runs a canonical probe set against substrate's accumulated memory,
returns per-probe response metrics + cross-probe consistency.

Diagnostic, не automated pass/fail — Igor eyeballs results к verify substrate
понимает common topics coherently. Future char_encoder cutover gate will
extend this с rank-correlation between ST and char_encoder retrievals.

См. planning/roadmap.md § Associative search validation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# Canonical probe set — common Russian topics likely к surface
# patterns in Igor's substrate's accumulated chat / book corpus.
# Pairs labeled (probe_text, expected_neighbors_concept) — concept not used
# для automatic scoring (eyeball check), kept as documentation.
DEFAULT_PROBES: list[tuple[str, str]] = [
    ("деньги",  "финансы / свобода / ограничение"),
    ("страх",   "тревога / сжатие / защита"),
    ("фокус",   "внимание / концентрация / задача"),
    ("отдых",   "восстановление / тишина / релакс"),
    ("работа",  "задача / достижение / усталость"),
    ("любовь",  "связь / тепло / привязанность"),
    ("тело",    "физика / здоровье / усталость"),
    ("цель",    "смысл / направление / план"),
]


def probe_resonance(
    rt: "Runtime",
    probes: list[tuple[str, str]] | None = None,
    top_k: int = 5,
    min_similarity: float = 0.3,
) -> dict:
    """Run probe set, return diagnostic report.

    Per probe:
      - top_k items с (similarity, kind, source, text snippet)
      - count хитов above 50% / 70% (resonance bands)
      - mean similarity of returned items

    Cross-probe (overall):
      - total queries
      - total hits accumulated
      - per-source distribution
      - probes-with-empty-result count (substrate gaps)

    Diagnostic — substrate's «coverage» в semantic space visible at a glance.
    """
    if probes is None:
        probes = DEFAULT_PROBES

    per_probe = []
    source_counts: dict[str, int] = {}
    total_hits = 0
    empty_count = 0

    # Noise kinds к exclude — substrate's own internal intervention markers,
    # not semantic content. «signal:novelty» et al. would pollute probe set.
    _NOISE_KINDS = {"signal", "graph_node:signal"}

    for probe_text, concept in probes:
        try:
            raw = rt.find_resonant(
                query_text=probe_text,
                top_k=top_k * 2,  # overfetch для post-filter trim
                min_similarity=min_similarity,
            )
        except Exception:
            raw = []
        # Filter noise + text starting с «signal:»
        items = []
        for it in raw:
            kind = (it.get("kind") or "").lower()
            text = (it.get("text") or "").strip()
            if kind in _NOISE_KINDS or text.startswith("signal:"):
                continue
            items.append(it)
            if len(items) >= top_k:
                break

        hits_above_50 = sum(1 for it in items if (it.get("similarity") or 0) >= 0.5)
        hits_above_70 = sum(1 for it in items if (it.get("similarity") or 0) >= 0.7)
        sims = [float(it.get("similarity") or 0) for it in items]
        mean_sim = (sum(sims) / len(sims)) if sims else 0.0

        for it in items:
            src = str(it.get("source") or "—")
            source_counts[src] = source_counts.get(src, 0) + 1

        if not items:
            empty_count += 1

        per_probe.append({
            "probe": probe_text,
            "concept": concept,
            "count": len(items),
            "above_50": hits_above_50,
            "above_70": hits_above_70,
            "mean_sim": round(mean_sim, 4),
            "items": [
                {
                    "similarity": round(float(it.get("similarity") or 0), 4),
                    "kind": str(it.get("kind") or ""),
                    "source": str(it.get("source") or ""),
                    "text": (str(it.get("text") or "")[:120]),
                }
                for it in items
            ],
        })
        total_hits += len(items)

    overall = {
        "probe_count": len(probes),
        "total_hits": total_hits,
        "empty_probes": empty_count,
        "source_distribution": source_counts,
        "phase_memory_size": (
            len(rt.substrate.phase_memory) if hasattr(rt.substrate, "phase_memory") else 0
        ),
        "graph_node_count": (
            len(rt.graph.nodes) if hasattr(rt, "graph") else 0
        ),
    }

    return {
        "probes": per_probe,
        "overall": overall,
    }
