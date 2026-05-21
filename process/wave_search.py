"""Wave-driven graph development — substrate's autonomous association loop.

Companion к `process.curiosity` (explore drive from posterior variance):
this hook closes a different loop — **substrate's current state pulls
relevant past content**. Not «I'm uncertain», but «what does this mood
remind me of».

Pipeline per fire:
  1. Probe = substrate's current 8-d cortical-text phase signature
  2. `Runtime.find_resonant(probe_phases=probe, top_k=K)` returns ranked
     past nodes by phase coherence (wave_bridge → phase_memory)
  3. If top similarity ≥ threshold: `pump_node` elaborates что node →
     new graph children stamped с current phase signature (autostamp
     уже wired в `ActionGraph.add_node`)
  4. Each fire generates 1-N new nodes — substrate's «associative chain»
     growing organically without user prompt

Differs от `curiosity.maybe_scout`:
  - Scout fires when variance high (uncertainty pressure)
  - Wave_search fires when phase memory has resonant content to elaborate
  - Both gentle autonomic, separate cooldowns, mutually exclusive triggers

Substrate is now a self-thinking organism — current state determines
which past memory becomes the next thought.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from core.suppression_posterior import HALF_SATURATED
from memory.graph import cosine_similarity

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def _most_on_topic(rt: "Runtime", candidates, topic: str):
    """Among resonant `candidates` [(node_id, phase_sim), ...] pick the one whose
    node text is closest to `topic` (the active arc focus). Returns
    (node_id, phase_sim) or None on failure — caller keeps the phase-top default.
    """
    try:
        topic_emb = rt.text_encoder.encode(topic)
        best = None
        best_sim = -2.0
        for nid, phase_sim in candidates:
            node = rt.graph.get_node(nid)
            if node is None or node.embedding is None:
                continue
            sim = cosine_similarity(node.embedding, topic_emb)
            if sim > best_sim:
                best_sim = sim
                best = (nid, phase_sim)
        return best
    except Exception:
        return None


def maybe_wave_search(rt: "Runtime") -> None:
    """Per-tick autonomous wave-search hook.

    Gates (all must hold):
      - LLM available
      - System 2 has budget (cognition_load.should_defer_llm == False)
      - Cooldown passed (`rt.wave_search_cooldown_seconds` since last fire)
      - User idle ≥ `rt.wave_search_idle_threshold_seconds` (don't yank
        attention while user types)
      - PhaseMemory has content (cold-start avoids)

    Returns silently on any failure — tick chain must not break.
    """
    if not rt._llm_active():
        return
    if rt.cognition_load.should_defer_llm(
        rt.loop.ts, energy=rt.substrate.energy,
    ):
        return

    # Cooldown — separate от curiosity (different drive). An active recovery
    # goal throttles autonomic LLM (same rest factor as scout), so wave_search
    # also backs off while the substrate recovers.
    from process.self_goals import behaviour_bias
    now = rt.loop.ts
    bias = behaviour_bias(rt)
    rest_factor = float(bias.get("rest_cooldown_factor", 1.0))
    if now - rt._last_wave_search_ts < rt.wave_search_cooldown_seconds * rest_factor:
        return

    # Idle gate — let user finish typing / interacting
    idle = rt.curiosity.idle_seconds(now)
    if idle < rt.wave_search_idle_threshold_seconds:
        return

    # PhaseMemory empty → nothing к resonate с
    try:
        if len(rt.substrate.phase_memory) == 0:
            return
    except Exception:
        return

    # Substrate's current signature → top-K resonant past nodes.
    # MUST query `graph` source — pump_node needs an actual graph node_id.
    # phase_memory snapshots are memory items без node_id, skipped by gate
    # below (paradigm bug fix from earlier broken-find_resonant-encoding
    # session: wave_search was querying phase_memory which has no node_id).
    try:
        probe = rt._current_phase_signature()
        hits = rt.find_resonant(
            probe_phases=probe,
            top_k=5,
            sources=["graph"],
            min_similarity=HALF_SATURATED,
        )
    except Exception:
        return

    if not hits:
        return

    # Collect valid candidates — skip phase_memory entries that lack node_id and
    # self-references (recent baddle outputs) to avoid a self-elaboration loop.
    candidates: list[tuple[int, float]] = []
    for h in hits:
        cand = h.get("node_id") or h.get("id")
        if cand is None:
            continue
        kind = (h.get("kind") or "").lower()
        if kind in ("baddle_response", "wave_response", "signal"):
            continue
        candidates.append((int(cand), float(h.get("similarity", 0.0))))
    if not candidates:
        return

    # Default = top phase-resonant hit. An active arc focuses the association:
    # prefer the candidate whose content is closest to the arc topic, so
    # wave_search (like scout) elaborates ON the arc.
    node_id, similarity = candidates[0]
    arc_topic = bias.get("arc_topic")
    if arc_topic:
        on_topic = _most_on_topic(rt, candidates, arc_topic)
        if on_topic is not None:
            node_id, similarity = on_topic

    # Elaborate via pump — depth=None lets substrate's plasticity decide
    try:
        from process.pump import pump_node
        new_ids = pump_node(
            rt.graph, rt.text_encoder, rt.llm_gateway,
            rt.substrate, rt.loop.state,
            seed_node_id=int(node_id),
            depth=None,  # substrate-modulated via substrate_pump_depth
        )
    except Exception:
        return

    if new_ids:
        rt._last_wave_search_ts = float(now)
        # On-topic tag — pump output under an active arc counts toward its
        # progress (same arc_pursuit tag the biased scout uses).
        if arc_topic:
            for nid in new_ids:
                node = rt.graph.get_node(nid)
                if node is not None:
                    node.extras["arc_pursuit"] = arc_topic
        try:
            rt._record_s2("wave_search")
        except Exception:
            pass
        # Surface для UI — substrate's autonomous thought visible
        try:
            rt._emit_event("wave_search", {
                "seed_node_id": int(node_id),
                "similarity": float(similarity),
                "new_node_ids": [int(n) for n in new_ids],
                "loop_ts": float(now),
            })
        except Exception:
            pass
