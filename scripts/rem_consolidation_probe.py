"""Probe: can wave_replay → graph node confidence boost work via the existing
phases_at_creation tagging + circular_similarity query?

Architectural-directions ★ Big Move (REM consolidation hippocampus → neocortex):
> REM picks high-weight recent phase_memory entries, replays через cortex.
> Replay events boost related graph node confidence via embedding similarity.
> After N replays hippocampal entry consolidated → dropped.

The mechanism uses an already-existing primitive — `wave_bridge.query_action_
graph(probe, min_similarity, top_k)` finds graph nodes whose `phases_at_
creation` matches the probe phases via `circular_similarity`. Phase_stamper
auto-tags every node при creation. So the link от replay к graph confidence
just needs: «after replaying a snap, query graph for matches, bump confidence».

THIS PROBE answers: is the link signal SHARP enough к selectively reinforce
relevant nodes без contaminating unrelated ones?

Measurements:
  1. CREATION PHASE SPREAD — drive substrate к distinct chem states; create
     N nodes; measure pairwise circular_similarity между their phases_at_
     creation. If они all cluster near 1.0 (cold-start centroid pull), the
     replay→graph link можно selectively reinforce ничего — все equally
     match every replay. Need spread.

  2. REPLAY→MATCH SELECTIVITY — pick one «target» created node, snapshot
     phase_memory с the SAME phases as its creation. Query graph с that
     snap's phases. Verdict: target должен be returned с similarity well
     above the other nodes'. Sharp boundary = mechanism viable.

  3. BOOST EFFECT — run mock replay loop (replay 5 snaps that match
     specific targets), apply small confidence boost via query_action_
     graph. Measure: do TARGETED nodes' confidence rise meaningfully
     above NON-TARGETED ones? Differentiation = consolidation работает.

Run in-process (no preview server). ~20s.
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
from core.wave_replay import replay as wave_replay_fn


# ── Helpers ───────────────────────────────────────────────────────────────


def _drive_substrate_к_state(rt: Runtime, valence: float, arousal: float,
                              body_phases: np.ndarray) -> None:
    """Force substrate's state vector к target felt moment so phase_stamper
    captures a distinct signature. Bypasses normal SDE evolution — probe-only."""
    rt.loop.state.aux[0] = float(np.clip(valence, -1.0, 1.0))
    rt.loop.state.chem[2] = float(np.clip(0.5 + arousal * 0.5, 0.0, 1.0))
    rt.loop.state.body[:3] = (
        np.asarray(body_phases[:3], dtype=float) % (2 * np.pi)
    )


def _create_node_at_state(
    rt: Runtime, text: str, valence: float, arousal: float,
    body_phases: np.ndarray,
) -> int:
    """Drive substrate to a felt moment, then create a node. Phase_stamper
    captures the moment as phases_at_creation."""
    _drive_substrate_к_state(rt, valence, arousal, body_phases)
    return rt.text_encoder.to_graph_node(
        rt.graph, text, node_type="thought", confidence=0.5,
    )


def _capture_creation_phases(rt: Runtime, node_id: int) -> np.ndarray:
    """Read phases_at_creation extras off a node."""
    node = rt.graph.get_node(node_id)
    tag = (node.extras or {}).get("phases_at_creation") if node else None
    if not tag:
        return np.zeros(5)
    return np.asarray(tag, dtype=float)


# ── Measurement 1 — creation phase spread ─────────────────────────────────


def measurement_1_phase_spread(rt: Runtime) -> dict:
    """Drive substrate к 6 distinct felt moments, create node at each, measure
    pairwise circular_similarity of their phases_at_creation. Need spread
    (mean < 0.95, std > 0.03) для replay→match selectivity to function."""
    targets = [
        # (text, valence, arousal, body_phase_seed)
        ("утреннее тепло",       0.5,  0.3,   0.5),
        ("вечерняя тревога",    -0.3,  0.7,   1.5),
        ("спокойный обед",       0.2, -0.2,   2.5),
        ("ночная работа",       -0.1,  0.5,   3.5),
        ("радость встречи",      0.8,  0.4,   4.5),
        ("усталость от шума",   -0.4,  0.6,   5.5),
    ]
    node_ids: list[int] = []
    phases: list[np.ndarray] = []
    for text, val, aro, seed in targets:
        body = np.array([seed, seed + 1.2, seed + 2.4]) % (2 * np.pi)
        nid = _create_node_at_state(rt, text, val, aro, body)
        node_ids.append(nid)
        phases.append(_capture_creation_phases(rt, nid))

    sims = []
    for i in range(len(phases)):
        for j in range(i + 1, len(phases)):
            sims.append(float(circular_similarity(phases[i], phases[j])))
    return {
        "n_nodes": len(node_ids),
        "node_ids": node_ids,
        "phase_sim_mean": float(np.mean(sims)),
        "phase_sim_std": float(np.std(sims)),
        "phase_sim_min": float(min(sims)),
        "phase_sim_max": float(max(sims)),
        "verdict": (
            "GOOD" if np.mean(sims) < 0.85 and np.std(sims) > 0.03 else "WEAK"
        ),
        "interpretation": (
            "creation phases span distinct felt moments — replay can pick"
            if np.mean(sims) < 0.85 and np.std(sims) > 0.03
            else "all creation phases cluster — substrate not driven к "
                 "distinct enough states (probe-internal limitation OR "
                 "phase_stamper resolution insufficient for selectivity)"
        ),
        "_node_ids": node_ids,
        "_phases": [p.tolist() for p in phases],
    }


# ── Measurement 2 — replay→match selectivity ──────────────────────────────


def measurement_2_match_selectivity(
    rt: Runtime, target_idx: int, m1_result: dict,
) -> dict:
    """Pick one «target» created node. Build a phase_memory probe matching
    that node's creation phases exactly. Query graph через wave_bridge.
    Does target rank above other nodes? Sharp boundary = selectivity."""
    from core.wave_bridge import query_action_graph
    target_phases = np.asarray(m1_result["_phases"][target_idx], dtype=float)
    target_id = m1_result["_node_ids"][target_idx]

    query_fn = query_action_graph(rt.graph)
    hits = query_fn(target_phases, min_similarity=0.0, top_k=20)

    sims_by_id = {h["payload"]["node_id"]: h["similarity"] for h in hits}
    target_sim = sims_by_id.get(target_id, 0.0)
    other_sims = [s for nid, s in sims_by_id.items() if nid != target_id]
    other_max = max(other_sims) if other_sims else 0.0
    margin = target_sim - other_max

    return {
        "target_node_id": target_id,
        "target_sim": float(target_sim),
        "other_max_sim": float(other_max),
        "margin": float(margin),
        "all_sims_sorted": sorted(sims_by_id.items(),
                                    key=lambda kv: -kv[1])[:8],
        "verdict": "GOOD" if margin > 0.05 else "WEAK",
        "interpretation": (
            "replay matches target sharply — confidence boost will land "
            "selectively"
            if margin > 0.05
            else "replay matches target и others equally — boost would be "
                 "diffuse, no useful consolidation signal"
        ),
    }


# ── Measurement 3 — boost differentiation ─────────────────────────────────


def measurement_3_boost_differentiation(
    rt: Runtime, m1_result: dict, boost_per_replay: float = 0.05,
    sim_threshold: float = 0.7, n_replays_per_target: int = 5,
) -> dict:
    """Mock REM consolidation: для 3 target nodes, run «replay» loop where
    each replay queries graph for matches с target's phases AND bumps their
    confidence. Other 3 nodes get no replays. Measure post-loop confidence
    differentiation."""
    from core.wave_bridge import query_action_graph

    node_ids = m1_result["_node_ids"]
    phases = [np.asarray(p, dtype=float) for p in m1_result["_phases"]]

    target_idxs = [0, 2, 4]  # 3 targets
    nontarget_idxs = [1, 3, 5]

    conf_before = {nid: rt.graph.get_node(nid).confidence for nid in node_ids}

    query_fn = query_action_graph(rt.graph)
    touches_before = {nid: int(rt.graph.get_node(nid).replay_touches) for nid in node_ids}

    for t_idx in target_idxs:
        target_phases = phases[t_idx]
        for _ in range(n_replays_per_target):
            hits = query_fn(target_phases, min_similarity=sim_threshold,
                            top_k=10)
            for h in hits:
                nid = h["payload"]["node_id"]
                node = rt.graph.get_node(nid)
                if node is None:
                    continue
                node.replay_touches = int(node.replay_touches) + 1

    touches_after = {nid: int(rt.graph.get_node(nid).replay_touches) for nid in node_ids}
    target_gains = [
        touches_after[node_ids[i]] - touches_before[node_ids[i]]
        for i in target_idxs
    ]
    nontarget_gains = [
        touches_after[node_ids[i]] - touches_before[node_ids[i]]
        for i in nontarget_idxs
    ]

    target_mean = float(np.mean(target_gains))
    nontarget_mean = float(np.mean(nontarget_gains))

    return {
        "target_idxs": target_idxs,
        "nontarget_idxs": nontarget_idxs,
        "target_gain_mean": target_mean,
        "target_gain_max": float(max(target_gains)),
        "nontarget_gain_mean": nontarget_mean,
        "nontarget_gain_max": float(max(nontarget_gains)),
        "differentiation_margin": target_mean - nontarget_mean,
        "touches_before": touches_before,
        "touches_after": touches_after,
        "verdict": (
            "GOOD" if (
                target_mean > nontarget_mean + 1
                and target_mean > 0
            )
            else "WEAK"
        ),
        "interpretation": (
            "targeted nodes accumulate replay_touches selectively — "
            "consolidation mechanism viable"
            if target_mean > nontarget_mean + 1 and target_mean > 0
            else "no meaningful differentiation — sim_threshold gating OR "
                 "phase signature resolution insufficient"
        ),
    }


# ── Measurement 4 — wired wave_replay end-to-end ──────────────────────────


def measurement_4_wired_wave_replay(rt: Runtime, m1_result: dict) -> dict:
    """Drive the real wired flow: add phase_memory snapshots matching 3
    target nodes' phases_at_creation, reset replay_touches, call wave_replay
    с graph=rt.graph, verify consolidated_nodes returned + replay_touches rose."""
    node_ids = m1_result["_node_ids"]
    phases = [np.asarray(p, dtype=float) for p in m1_result["_phases"]]
    target_idxs = [0, 2, 4]
    nontarget_idxs = [1, 3, 5]

    # Reset replay_touches для clean baseline
    for nid in node_ids:
        node = rt.graph.get_node(nid)
        if node is not None:
            node.replay_touches = 0

    # Clear phase_memory + plant snaps matching 3 targets. PRODUCTION stores the felt signature in
    # context["state_phases"] (snap.phases is the SEMANTIC text address); wave_replay consolidation
    # matches felt↔felt off the context, NOT off snap.phases (a different pathway — «what» ≠ «how»).
    # So the felt key must ride in context for the wired flow to find the target (hermeticity_probe T3).
    rt.substrate.phase_memory.clear()
    for t_idx in target_idxs:
        for k in range(3):  # 3 snaps per target (weight accumulates via merge)
            rt.substrate.phase_memory.add(
                phases=phases[t_idx], ts=float(k),
                context={"text": f"replay_seed_{t_idx}_{k}",
                         "state_phases": [float(x) for x in phases[t_idx]]},
            )

    touches_before = {nid: int(rt.graph.get_node(nid).replay_touches) for nid in node_ids}

    # Run wave_replay — wired flow
    rng = np.random.default_rng(seed=42)
    result = wave_replay_fn(
        rt.loop.state, rt.substrate.phase_dynamics,
        rt.substrate.phase_memory,
        n_replays=10, replay_ticks=5,
        couplings=rt.substrate.couplings,
        rng=rng,
        graph=rt.graph,
    )

    touches_after = {nid: int(rt.graph.get_node(nid).replay_touches) for nid in node_ids}
    target_gain = float(np.mean([
        touches_after[node_ids[i]] - touches_before[node_ids[i]] for i in target_idxs
    ]))
    nontarget_gain = float(np.mean([
        touches_after[node_ids[i]] - touches_before[node_ids[i]]
        for i in nontarget_idxs
    ]))

    return {
        "replays_done": result.get("replays"),
        "consolidated_nodes": dict(result.get("consolidated_nodes", {})),
        "n_consolidated": len(result.get("consolidated_nodes", {})),
        "target_gain_mean": target_gain,
        "nontarget_gain_mean": nontarget_gain,
        "differentiation_margin": float(target_gain - nontarget_gain),
        "verdict": (
            "GOOD" if target_gain > nontarget_gain + 1 and target_gain > 0
            else "WEAK"
        ),
        "interpretation": (
            "wired wave_replay strengthens target graph nodes selectively"
            if target_gain > nontarget_gain + 0.02 and target_gain > 0.02
            else "wired flow не differentiates — debug needed"
        ),
    }


# ── Main ──────────────────────────────────────────────────────────────────


def main() -> None:
    print("→ Building runtime (loads encoder, ~10s)...")
    rt = Runtime(auto_load=False)
    rt.wave_only_global = True

    print("\n" + "═" * 70)
    print("MEASUREMENT 1 — creation phase spread")
    print("═" * 70)
    r1 = measurement_1_phase_spread(rt)
    for k, v in r1.items():
        if not k.startswith("_"):
            print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 2 — replay→match selectivity")
    print("═" * 70)
    r2 = measurement_2_match_selectivity(rt, target_idx=0, m1_result=r1)
    for k, v in r2.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 3 — boost differentiation under mock REM loop")
    print("═" * 70)
    r3 = measurement_3_boost_differentiation(rt, m1_result=r1)
    for k, v in r3.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("MEASUREMENT 4 — wired wave_replay end-to-end")
    print("═" * 70)
    r4 = measurement_4_wired_wave_replay(rt, m1_result=r1)
    for k, v in r4.items():
        print(f"  {k}: {v}")

    print("\n" + "═" * 70)
    print("VERDICT")
    print("═" * 70)
    verdicts = [r1["verdict"], r2["verdict"], r3["verdict"], r4["verdict"]]
    score = sum(1 for v in verdicts if v == "GOOD")
    print(f"  {score}/4 GOOD")
    print(f"  per-test: {verdicts}")
    if score == 4:
        print("  → mechanism wired end-to-end. wave_replay strengthens graph")
        print("    selectively через phases_at_creation matching. Next: add")
        print("    consolidation marker (replay_count) → eligible eviction.")
    elif r1["verdict"] == "WEAK":
        print("  → phase signature не достаточно distinct — REM consolidation")
        print("    needs richer signature OR different match strategy.")
    elif r2["verdict"] == "WEAK":
        print("  → match selectivity weak — threshold tuning / signature dim")
        print("    needs adjustment before mechanism viable.")
    elif r3["verdict"] == "WEAK":
        print("  → boost effect insufficient — params (threshold, gain) need")
        print("    tuning, or mechanism needs additional gates.")
    else:
        print("  → wired flow не differentiates (m1-m3 GOOD but m4 fails).")
        print("    Debug wave_replay integration vs mock loop.")


if __name__ == "__main__":
    main()
