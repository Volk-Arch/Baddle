"""Probe: substrate binds phonemic «кот» к phonemic «кошка» через RAG-driven STDP.

Setup:
  1. Prime graph с cat-related sentences (so embedder retrieves overlapping
     nodes for both «кот» and «кошка»).
  2. Build channel-input pairs (phonemic + RAG) для each word.
  3. Train: feed both pairs alternately к a FRESH CorticalResonator, N
     iterations. STDP updates W_in (channel→unit) each step.
  4. Measure: feed phonemic-ONLY «кот» and «кошка» (zero RAG channels),
     compare resulting unit-phase patterns.
  5. Compare к baseline (untrained resonator, same probes).

Hypothesis: after training, phonemic «кот» and «кошка» evoke MORE SIMILAR
unit patterns than в baseline — because their shared RAG retrieval has
tied both phonemic patterns к the same activation cluster through STDP.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np

from adapters.phase_rag import RAG_DIM, encode_retrieved
from api.runtime import Runtime
from core.cortical_resonator import CorticalResonator


PRIME_CORPUS = [
    "Кот любит молоко и спит весь день.",
    "Кошка мурлычет, когда её гладят.",
    "Котёнок играет с клубком ниток.",
    "Кошки и коты — это семейство кошачьих.",
    "Felis catus — домашний питомец из семейства кошачьих.",
    "Сегодня купил новую гитару для занятий.",
    "Программирование на Python — моё хобби.",
    "Завтра встреча с командой по проекту.",
]


def _coherence_with_pattern(phases: np.ndarray, pattern: np.ndarray) -> float:
    """Phase-difference coherence between two unit-phase vectors ∈ [0, 1].

    1.0 = identical pattern (allowing for global rotation), 0 = uncorrelated.
    Uses |⟨e^i(φ_a − φ_b)⟩| — circular alignment, rotation-invariant.
    """
    diffs = phases - pattern
    return float(np.abs(np.exp(1j * diffs).mean()))


def _build_channels(rt: Runtime, text: str, with_rag: bool) -> np.ndarray:
    """Construct full 31-d cortical channel array for `text`.

    with_rag=False zeroes the RAG slots — measures the substrate's response
    to pure phonemic form, без the retrieval context.
    """
    n_channels = rt.substrate.cortical_resonator.n_channels
    channels = np.zeros(n_channels)

    # Phonemic
    phonemic = rt._cortical_text_adapter.encode(text)
    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
    channels[ps:pe] = phonemic % (2 * np.pi)

    # RAG (optional)
    if with_rag:
        emb = rt.text_encoder.encode(text)
        retrieved = rt.graph.retrieve_similar(
            emb,
            top_k=RAG_DIM,
            min_similarity=0.0,    # liberal — small primed graph
            scope="graph",
            exclude_types={"baddle_response", "wave_response"},
        )
        rag_phases = encode_retrieved(retrieved, n_channels=RAG_DIM)
        rs, re_ = rt.CORTICAL_RAG_SLOTS
        channels[rs:re_] = rag_phases % (2 * np.pi)

    # Time channels left at 0 — controlled probe, no time drift.
    return channels


def _fresh(rt: Runtime) -> CorticalResonator:
    """An untrained resonator the SAME WIDTH as the runtime's field.

    The probe used to hardcode CorticalResonator(seed=42) = 31 channels, from when the field was
    phonemic+RAG+time only. The layout has since grown (semantic 64, body 3, visual 16, chroma 4,
    motor…), so it raised «Expected (31,), got (125,)» and had not been run since. Take the width
    from the live field so it can't go stale again.
    """
    live = rt.substrate.cortical_resonator
    return CorticalResonator(
        n_units=live.n_units,
        n_input_channels=live.n_input_channels,
        n_time_channels=live.n_channels - live.n_input_channels,
        seed=42,
    )


def _settle(cr: CorticalResonator, channels: np.ndarray, n_steps: int) -> np.ndarray:
    """Drive resonator с `channels` for n_steps, return final phases."""
    for _ in range(n_steps):
        cr.step(channels)
    return cr.phases.copy()


def main() -> None:
    print("→ Building runtime + priming graph...")
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True   # no LLM calls
    for txt in PRIME_CORPUS:
        rt.text_encoder.to_graph_node(rt.graph, txt, node_type="memory")
    print(f"   Graph nodes: {len(rt.graph.nodes)}")

    # Verify retrievals overlap
    print("\n→ Checking RAG retrieval overlap...")
    for word in ("кот", "кошка"):
        emb = rt.text_encoder.encode(word)
        hits = rt.graph.retrieve_similar(
            emb, top_k=RAG_DIM, min_similarity=0.0, scope="graph",
            exclude_types={"baddle_response", "wave_response"},
        )
        print(f"   «{word}» → {[(nid, round(sim, 3)) for nid, sim in hits]}")

    # Build channel arrays
    kot_train = _build_channels(rt, "кот", with_rag=True)
    koshka_train = _build_channels(rt, "кошка", with_rag=True)
    kot_probe = _build_channels(rt, "кот", with_rag=False)
    koshka_probe = _build_channels(rt, "кошка", with_rag=False)

    # ── Baseline: untrained resonator (same seed as fresh) ─────────────────
    print("\n→ Baseline (untrained) probe...")
    cr_base = _fresh(rt)
    base_kot_phases = _settle(cr_base, kot_probe, n_steps=10)
    cr_base2 = _fresh(rt)
    base_koshka_phases = _settle(cr_base2, koshka_probe, n_steps=10)
    baseline_sim = _coherence_with_pattern(base_kot_phases, base_koshka_phases)
    print(f"   coherence(кот, кошка) = {baseline_sim:.4f}")

    # ── Trained: alternate train pairs N iterations ───────────────────────
    print("\n→ Training (alternating pairs, 60 steps)...")
    cr_trained = _fresh(rt)
    n_train = 60
    for i in range(n_train):
        cr_trained.step(kot_train if i % 2 == 0 else koshka_train)
    print(f"   W_in norm: {np.linalg.norm(cr_trained.W_in):.3f}")

    # Probe with phonemic-only (zero RAG) so we measure what the PHONEMIC
    # pattern alone now evokes after training.
    print("\n→ Trained probe (phonemic-only, no RAG)...")
    # Reset phases к initial conditions for a clean readout — STDP-learned
    # W_in carries the binding, current phases are transient state.
    trained_kot = _fresh(rt)
    trained_kot.W_in = cr_trained.W_in.copy()
    trained_kot.W_internal = cr_trained.W_internal.copy()
    trained_kot._first_step = True
    kot_trained_phases = _settle(trained_kot, kot_probe, n_steps=10)

    trained_koshka = _fresh(rt)
    trained_koshka.W_in = cr_trained.W_in.copy()
    trained_koshka.W_internal = cr_trained.W_internal.copy()
    trained_koshka._first_step = True
    koshka_trained_phases = _settle(trained_koshka, koshka_probe, n_steps=10)

    trained_sim = _coherence_with_pattern(kot_trained_phases, koshka_trained_phases)
    print(f"   coherence(кот, кошка) = {trained_sim:.4f}")

    # ── Verdict ────────────────────────────────────────────────────────────
    delta = trained_sim - baseline_sim
    print(f"\n→ Δcoherence (trained − baseline) = {delta:+.4f}")
    print(
        f"   Baseline: {baseline_sim:.4f}  |  Trained: {trained_sim:.4f}\n"
        f"   {'POSITIVE: phonemic «кот» and «кошка» converged через RAG STDP' if delta > 0.02 else 'NEUTRAL / NEGATIVE: no binding visible at this scale'}"
    )


if __name__ == "__main__":
    main()
