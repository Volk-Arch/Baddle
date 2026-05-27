"""wave_walk lateral inhibition — chain naturally diversifies.

Each chosen snap suppresses nearby candidates: effective_sim = sim −
max_sim_to_history. Paraphrases of an already-picked text drop below their
neighbours, so the chain doesn't fill up with near-duplicates.
"""

from __future__ import annotations

import numpy as np

from api.runtime import Runtime
from core.phase_memory import PhaseSnapshot
from process.chat import wave_walk


def _stamp(memory, *, phases, text, ts=0.0, source="user"):
    memory._snapshots.append(PhaseSnapshot(
        phases=np.asarray(phases, dtype=float),
        ts=float(ts),
        context={"text": text, "source": source},
        weight=1.0,
    ))


def test_paraphrase_cluster_collapses_to_one():
    """Three near-identical paraphrases + three distinct distant snaps.
    Without inhibition top-3 чан would be all paraphrases (anchor-similar).
    С inhibition: after pick-1 = paraphrase, остальные paraphrases get
    multiplicative suppression (effective ≈ 0); chain fills из distant pool."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    memory = rt.substrate.phase_memory

    # Anchor query: substrate encodes the topic — phases-projection of «kitten».
    # PhaseTextAdapter is deterministic (projection_seed); we use the SAME
    # adapter inside wave_walk so the cluster is anchored на the same space.
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
    rt._resonance_text_adapter = adapter
    anchor = adapter.encode("котёнок играет с клубком", rt.text_encoder)
    anchor = np.asarray(anchor, dtype=float) % (2 * np.pi)

    rng = np.random.default_rng(7)
    # Three paraphrases — near-identical phases (tiny noise).
    for i, text in enumerate([
        "котёнок играет с клубком",
        "котёнок играет с клубком ниток",
        "котёнок весело играет с клубком",
    ]):
        noisy = (anchor + rng.normal(0, 0.05, TEXT_PHASE_DIM)) % (2 * np.pi)
        _stamp(memory, phases=noisy, text=text, ts=float(i))

    # Three distinct distant snaps. NOTE: circular_similarity is shift-invariant
    # (constant Δ → |·|=1), so antipodal is NOT «distant». «Distant» = uniformly
    # random per-component phases — complex units average → magnitude ≈ 0.
    for i, text in enumerate([
        "квантовая физика теория поля",
        "программирование на Python",
        "поездка в горы на выходные",
    ]):
        distant = rng.uniform(0, 2 * np.pi, TEXT_PHASE_DIM)
        _stamp(memory, phases=distant, text=text, ts=float(10 + i))

    chain = wave_walk(rt, "котёнок", n_steps=3, min_similarity=0.0)

    assert len(chain) == 3, f"expected 3-element chain, got {len(chain)}"
    texts = [it["text"] for it in chain]
    paraphrase_count = sum(1 for t in texts if "клубком" in t)
    # С inhibition: only ONE paraphrase wins step 1; subsequent steps go to
    # uncorrelated distant snaps. Without inhibition this would be 3.
    assert paraphrase_count == 1, (
        f"expected exactly 1 paraphrase в chain, got {paraphrase_count}: {texts}"
    )


def test_diverse_snaps_all_surface():
    """When no paraphrases — chain still surfaces top-K c diverse content;
    inhibition doesn't suppress снапы которые reasonably separate."""
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True
    memory = rt.substrate.phase_memory

    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
    rt._resonance_text_adapter = adapter

    rng = np.random.default_rng(11)
    # 5 разнообразных snaps — random orientations, none particularly close.
    for i, text in enumerate([
        "лето тёплое",
        "осенью идут дожди",
        "зимой холодно",
        "весной всё цветёт",
        "ночь длится долго",
    ]):
        phases = rng.uniform(0, 2 * np.pi, TEXT_PHASE_DIM)
        _stamp(memory, phases=phases, text=text, ts=float(i))

    chain = wave_walk(rt, "погода", n_steps=3, min_similarity=0.0)
    texts = [it["text"] for it in chain]
    # All three picked текста distinct.
    assert len(set(texts)) == len(texts), f"chain has duplicates: {texts}"
