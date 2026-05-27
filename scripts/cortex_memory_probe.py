"""Probe: can CorticalResonator carry the memory job currently held by
phase_memory + wave_walk?

Four measurements answer «is Big Move #1 (substrate's memory IS the cortex)
feasible»:

1. DISTINGUISHABILITY — feed N distinct texts. Pairwise circular_similarity
   between resulting cortex states should NOT be uniformly high (cortex
   actually responds differently к different inputs).

2. RECALL — feed text A, snapshot cortex. Feed unrelated B, snapshot. Feed
   A again, snapshot. Does the second-A state resemble first-A state more
   than it resembles B's state? If yes — cortex has SOMETHING like memory.

3. GENERALIZATION (binding) — feed semantically-related «кот»/«кошка» pair.
   After chunk II RAG-cortical STDP, their cortex states should be more
   similar than either is к «квантовая физика». Validates STDP-bound
   semantics в cortex.

4. DECAY — feed text A, then feed M intervening unrelated texts, then
   feed A again. Does A still resonate с first-A snapshot, or has STDP
   relaxation washed it out? Tells us cortex's natural memory half-life.

Verdict:
- All green → Big Move #1 feasible; start с cutting wave_walk over к cortex.
- (1)+(3) green, (2) weak, (4) fast decay → cortex needs extension (felt-
  stamp channel? slower STDP?) before it can carry the job.
- (1)+(2) green, (3)+(4) weak → big move can ship for SOME use cases но
  замена phase_memory partial.

Runs in-process (no preview server needed). ~30s.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np

from api.runtime import Runtime
from core.phase_memory import circular_similarity


def _feed_through_cortex(rt: Runtime, text: str, n_settle_ticks: int = 5) -> np.ndarray:
    """Feed text into substrate's cortical channels + settle the cortex.
    Returns the resulting 64-d cortex unit-phase pattern."""
    cr = rt.substrate.cortical_resonator
    n_channels = cr.n_channels
    channels = np.zeros(n_channels)
    try:
        phonemic = rt._cortical_text_adapter.encode(text)
        ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
        channels[ps:pe] = np.asarray(phonemic, dtype=float) % (2 * np.pi)
    except Exception:
        pass
    for _ in range(n_settle_ticks):
        cr.step(channels)
    return cr.phases.copy()


def _train(rt: Runtime, text: str, n_repeats: int = 3, settle: int = 5) -> np.ndarray:
    """Drive cortex с text n_repeats times. STDP active → W matrices learn.
    Returns final cortex state."""
    state = None
    for _ in range(n_repeats):
        state = _feed_through_cortex(rt, text, n_settle_ticks=settle)
    return state


def _free_run_readout(rt: Runtime, query_text: str, prime_ticks: int = 3,
                       free_ticks: int = 20) -> np.ndarray:
    """Proper memory readout: prime briefly с query, then zero input + let
    cortex evolve freely. Free-running phases reflect W matrices (STDP-
    learned associations) rather than current sensory drive. This IS the
    substrate's «what does the query evoke from memory» — DMN-like dream
    state когда cortex resonates by its own structure."""
    cr = rt.substrate.cortical_resonator
    n_channels = cr.n_channels
    channels = np.zeros(n_channels)
    try:
        phonemic = rt._cortical_text_adapter.encode(query_text)
        ps, pe = rt.CORTICAL_PHONEMIC_SLOTS
        channels[ps:pe] = np.asarray(phonemic, dtype=float) % (2 * np.pi)
    except Exception:
        pass
    # Prime: input on
    for _ in range(prime_ticks):
        cr.step(channels)
    # Free-run: input off, cortex evolves from its own W
    zero_channels = np.zeros(n_channels)
    for _ in range(free_ticks):
        cr.step(zero_channels)
    return cr.phases.copy()


def _w_signature(rt: Runtime) -> np.ndarray:
    """Direct W_in signature — what cortex has LEARNED, не what it's doing.
    Flattened W_in matrix as a long fingerprint."""
    return rt.substrate.cortical_resonator.W_in.flatten().copy()


def measurement_1_distinguishability(rt: Runtime) -> dict:
    """Feed N distinct texts. Pairwise sim between resulting states should
    span a range — not all clustered near 1.0 (which would mean cortex
    collapses к the same attractor regardless of input)."""
    texts = [
        "лето тёплое и долгое",
        "квантовая физика теория поля",
        "котёнок играет с клубком",
        "программирование на Python",
        "поездка в горы на выходные",
        "музыка ambient успокаивает",
    ]
    states = [_feed_through_cortex(rt, t, n_settle_ticks=5) for t in texts]
    sims = []
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            sims.append(float(circular_similarity(states[i], states[j])))
    return {
        "n_texts": len(texts),
        "sim_mean": float(np.mean(sims)),
        "sim_std": float(np.std(sims)),
        "sim_min": float(min(sims)),
        "sim_max": float(max(sims)),
        "verdict": "GOOD" if np.std(sims) > 0.05 else "WEAK",
        "interpretation": (
            "cortex evolves к distinct states per input" if np.std(sims) > 0.05
            else "cortex collapses к same attractor — no discrimination"
        ),
    }


def measurement_2_recall(rt: Runtime) -> dict:
    """Free-running readout. Train A, then B. Probe c A again — free-run
    state should resonate ближе с the A-trained pattern чем с B's.

    Probes via FREE-RUNNING phases (input zeroed after priming) — this is
    cortex's memory-driven evolution, not its sensory-driven state."""
    # Train A (STDP modifies W) → record free-run signature А1
    _train(rt, "лето тёплое и долгое", n_repeats=5, settle=5)
    a1_free = _free_run_readout(rt, "лето тёплое и долгое",
                                 prime_ticks=3, free_ticks=20)
    # Train B → record free-run for B
    _train(rt, "квантовая физика теория поля", n_repeats=5, settle=5)
    b_free = _free_run_readout(rt, "квантовая физика теория поля",
                                prime_ticks=3, free_ticks=20)
    # Now probe A again — free-run should be closer к a1_free than к b_free
    a2_free = _free_run_readout(rt, "лето тёплое и долгое",
                                 prime_ticks=3, free_ticks=20)
    sim_a_to_a = float(circular_similarity(a1_free, a2_free))
    sim_a_to_b = float(circular_similarity(a1_free, b_free))
    return {
        "sim_A1_to_A2_revisit": sim_a_to_a,
        "sim_A1_to_B": sim_a_to_b,
        "delta": sim_a_to_a - sim_a_to_b,
        "verdict": "GOOD" if sim_a_to_a > sim_a_to_b + 0.02 else "WEAK",
        "interpretation": (
            "free-running cortex resonates с trained pattern on revisit"
            if sim_a_to_a > sim_a_to_b + 0.02
            else "free-running cortex doesn't differentiate revisited from new"
        ),
    }


def measurement_3_generalization(rt: Runtime) -> dict:
    """Semantic siblings («кот» / «кошка») должны evoke similar cortex states
    after STDP learning (chunk II RAG-cortical binding). Distant («квантовая»)
    should be different."""
    # First, prime graph с cat corpus so RAG retrievals для cat words land
    # on the cat-cluster (как в scripts/rag_binding.py).
    for txt in [
        "Кот любит молоко и спит весь день.",
        "Кошка мурлычет на коленях, когда её гладят.",
        "Котёнок играет с клубком ниток.",
        "Felis catus — домашний питомец.",
    ]:
        try:
            rt.text_encoder.to_graph_node(rt.graph, txt, node_type="memory")
        except Exception:
            pass

    # Train с both cat words alternately — STDP binds через shared RAG channel.
    for _ in range(10):
        _feed_through_cortex(rt, "кот", n_settle_ticks=3)
        _feed_through_cortex(rt, "кошка", n_settle_ticks=3)

    # Probe — free-running phases (not direct input response). After STDP
    # binding, кот и кошка should evoke similar free-run states (resonate
    # с the same learned cluster); distant should evoke different.
    state_kot = _free_run_readout(rt, "кот", prime_ticks=3, free_ticks=20)
    state_koshka = _free_run_readout(rt, "кошка", prime_ticks=3, free_ticks=20)
    state_distant = _free_run_readout(rt, "квантовая физика теория поля",
                                       prime_ticks=3, free_ticks=20)

    sim_cat = float(circular_similarity(state_kot, state_koshka))
    sim_far = float(circular_similarity(state_kot, state_distant))
    return {
        "sim_кот_кошка": sim_cat,
        "sim_кот_квантовая": sim_far,
        "delta": sim_cat - sim_far,
        "verdict": "GOOD" if sim_cat > sim_far + 0.02 else "WEAK",
        "interpretation": (
            "STDP binding holds — cortex sees кот/кошка как related"
            if sim_cat > sim_far + 0.02
            else "phonemic alone doesn't generalise; RAG channel + more training needed"
        ),
    }


def measurement_4_decay(rt: Runtime) -> dict:
    """Feed A, snapshot. Feed M unrelated texts. Feed A again. Does A1≈A2?
    Tells us natural memory half-life vs STDP relaxation rate."""
    a1 = _train(rt, "ambient музыка успокаивает", n_repeats=3, settle=5)
    # Interfere с many distinct texts.
    interfere_texts = [
        "лето тёплое", "зимой холодно", "осенью дожди",
        "программирование на Rust", "теория струн",
        "путешествие в горы", "приготовление борща",
        "архитектура без эмерджентности устаёт",
    ]
    for t in interfere_texts:
        _feed_through_cortex(rt, t, n_settle_ticks=3)
    a2 = _feed_through_cortex(rt, "ambient музыка успокаивает", n_settle_ticks=5)
    sim_persist = float(circular_similarity(a1, a2))
    return {
        "interfering_texts": len(interfere_texts),
        "sim_A_persisted": sim_persist,
        "verdict": (
            "GOOD" if sim_persist > 0.5
            else "PARTIAL" if sim_persist > 0.2
            else "WEAK"
        ),
        "interpretation": (
            f"A still recognisable after {len(interfere_texts)} intervening texts"
            if sim_persist > 0.5
            else f"A partly faded — recognisable but signal weakened"
            if sim_persist > 0.2
            else f"A washed out by interference"
        ),
    }


def _reset_cortex(rt: Runtime) -> None:
    """Reset cortex к fresh state — W matrices random-init, phases random."""
    from core.cortical_resonator import CorticalResonator
    rt.substrate.cortical_resonator = CorticalResonator(
        seed=int(np.random.default_rng().integers(0, 1e9)),
        subtractive=rt.substrate.cortical_resonator.subtractive,
    )


def measurement_5_w_signature_repeatable(rt: Runtime) -> dict:
    """Direct W_in similarity. Reset cortex, train A, snapshot W_in. Reset,
    train A again — should produce SIMILAR W (training repeatable). Reset,
    train B — should produce DIFFERENT W (different inputs imprint differently).

    Cosine similarity of flattened W_in. Tells us whether STDP DOES store
    distinguishable per-input structure — independent of readout strategy."""
    def train_fresh(text: str, reps: int = 20) -> np.ndarray:
        _reset_cortex(rt)
        # NEED deterministic random seed so reset doesn't add noise across runs.
        # Actually random seed is fine — we measure SAME seed across A1/A2 if
        # we control seeding. Below restarts с different seed each time, that's
        # the comparison: «can W converge к similar shape regardless of init?»
        _train(rt, text, n_repeats=reps, settle=3)
        return _w_signature(rt)

    w_a1 = train_fresh("лето тёплое и долгое", reps=20)
    w_a2 = train_fresh("лето тёплое и долгое", reps=20)
    w_b = train_fresh("квантовая физика теория поля", reps=20)

    def cos(x, y):
        return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))

    sim_a_a = cos(w_a1, w_a2)
    sim_a_b = cos(w_a1, w_b)
    return {
        "cos(W_after_A1, W_after_A2)": sim_a_a,
        "cos(W_after_A1, W_after_B)": sim_a_b,
        "delta": sim_a_a - sim_a_b,
        "verdict": "GOOD" if sim_a_a > sim_a_b + 0.001 else "WEAK",
        "interpretation": (
            "STDP imprints repeatable per-input W structure — memory IS stored, "
            "just our phase-based readouts couldn't extract it"
            if sim_a_a > sim_a_b + 0.001
            else "STDP doesn't store distinguishable signature; cortex fundamentally "
            "weak as memory substrate"
        ),
    }


def main() -> None:
    print("→ Building runtime (loads encoder, ~10s)...")
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True

    print("\n" + "═" * 70)
    print("MEASUREMENT 1 — Distinguishability")
    print("═" * 70)
    r1 = measurement_1_distinguishability(rt)
    for k, v in r1.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 2 — Recall (does cortex remember a revisited input?)")
    print("═" * 70)
    r2 = measurement_2_recall(rt)
    for k, v in r2.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 3 — Generalization (кот/кошка через STDP)")
    print("═" * 70)
    r3 = measurement_3_generalization(rt)
    for k, v in r3.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 4 — Decay (memory survival under interference)")
    print("═" * 70)
    r4 = measurement_4_decay(rt)
    for k, v in r4.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 5 — W signature repeatability (cortex reset between trainings)")
    print("═" * 70)
    r5 = measurement_5_w_signature_repeatable(rt)
    for k, v in r5.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("VERDICT")
    print("═" * 70)
    verdicts = [r1["verdict"], r2["verdict"], r3["verdict"], r4["verdict"], r5["verdict"]]
    score = sum(1 for v in verdicts if v == "GOOD")
    print(f"  {score}/5 GOOD")
    print(f"  per-test: {verdicts}")
    if r5["verdict"] == "GOOD":
        print("  → STDP DOES store memory. Phase-based readout was weak link.")
        print("    Big Move #1 needs new readout strategy, не cortex rebuild.")
    else:
        print("  → STDP storage itself weak — Big Move #1 needs foundation work")
        print("    (slower plasticity, additional channels, или different paradigm).")


if __name__ == "__main__":
    main()
