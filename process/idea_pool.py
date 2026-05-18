"""Idea pool — drop a raw idea + cultivate it через hybrid_think (candidate J).

Extracted 2026-05-15 per logic audit (2026-05-15) finding F —
moved от Runtime god-object к own module. Pure functions taking runtime
as param; no module-level state. Composes на cognitive_engine (Phase 3b)
+ workspace (Phase 3d). No new substrate primitive.

Three entry points:
- `cultivate(rt, text=...)` — explicit user input from /api/idea.
- `cultivate(rt, seed_id=...)` — autonomous-picker path (tick loop).
- `pick_seed(rt)` — autonomous-picker oldest-pending FIFO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def cultivate(
    rt: "Runtime",
    text: str | None = None,
    seed_id: int | None = None,
    max_iter: int = 20,
) -> dict:
    """Drop a raw idea + develop it через hybrid_think + surface к drafts.

    Two entry points to the same pipeline:
      - `text` only (default) — new seed created from text. The /api/
         idea path.
      - `seed_id` only — cultivate an existing pool seed (no duplicate
        seed). The autonomous-picker path uses this.

    Candidate J. Pipeline:
      1. Idea pool seed — `raw_idea` node tagged `idea_pool` (caller
         retrieves via `pool()`; autonomous cultivation picks pending
         seeds от there during idle ticks).
      2. Cultivation — runs `hybrid_think(text)` synchronously. The
         converged thought subgraph attaches via standard chain
         (hypothesis root, children, edges).
      3. Surface — final_text staged as a workspace draft (Phase 3d
         pending-cards panel). User confirms or discards.

    Returns `{seed_id, draft_id, iterations, final_text, stop_reason,
    cognitive_root_id}`. `draft_id` is None если cultivation produced
    no converged text (LLM unavailable / early-stop).
    """
    if seed_id is not None:
        # Autonomous-picker path — cultivate an existing pool seed.
        existing = rt.graph.get_node(seed_id)
        if existing is None or existing.scope == "deleted":
            return {"error": "seed_id not found"}
        text = (existing.text or "").strip()
        if not text:
            return {"error": "seed has no text"}
    else:
        # Explicit-input path — new seed от `text`.
        text = (text or "").strip()
        if not text:
            return {"error": "empty idea"}
        # 1. Seed — `raw_idea` node, idea_pool tag, cultivation_pending.
        seed_id = rt.text_encoder.to_graph_node(
            rt.graph,
            text,
            node_type="raw_idea",
            topic="idea_pool",
            confidence=0.5,
            extras={"idea_pool": True, "cultivation_pending": True},
        )
        # Phase-tag automatic via graph.phase_stamper.
    # 2. Cultivate. `think` returns the standard hybrid_think result.
    result = rt.think(text, max_iter=max_iter)
    final_text = (result or {}).get("final_text") or ""
    cognitive_root_id = (result or {}).get("root_node_id")
    # 3. Surface — stage as draft, link seed.
    draft_id: int | None = None
    if final_text:
        draft_id = rt.stage_draft(
            content=final_text,
            kind="idea_cultivation",
            reason=f"developed from idea «{text[:80]}»",
            parent_id=seed_id,
            confidence=float((result or {}).get("avg_confidence", 0.5)),
        )
    # Mark seed as cultivated (or attempted) — closes the pool entry.
    seed = rt.graph.get_node(seed_id)
    if seed is not None:
        seed.extras["cultivation_pending"] = False
        if draft_id is not None:
            seed.extras["cultivation_draft_id"] = int(draft_id)
        if cognitive_root_id is not None:
            seed.extras["cognitive_root_id"] = int(cognitive_root_id)
            rt.graph.add_edge(
                seed_id, int(cognitive_root_id), "cultivated_into",
            )
    rt._emit_event("idea_cultivated", {
        "seed_id": int(seed_id),
        "draft_id": int(draft_id) if draft_id is not None else None,
        "iterations": int((result or {}).get("iterations", 0)),
        "stop_reason": str((result or {}).get("stop_reason", "")),
        "preview": final_text[:200],
    })
    return {
        "seed_id": int(seed_id),
        "draft_id": int(draft_id) if draft_id is not None else None,
        "iterations": int((result or {}).get("iterations", 0)),
        "final_text": final_text,
        "stop_reason": str((result or {}).get("stop_reason", "")),
        "cognitive_root_id": (
            int(cognitive_root_id) if cognitive_root_id is not None else None
        ),
    }


def pool(rt: "Runtime", pending_only: bool = False) -> list[dict]:
    """List idea-pool seeds (raw_idea nodes). `pending_only=True`
    returns only seeds awaiting cultivation. JSON-safe summary."""
    out: list[dict] = []
    for node in rt.graph.nodes:
        if node.scope == "deleted":
            continue
        if not node.extras.get("idea_pool"):
            continue
        if pending_only and not node.extras.get("cultivation_pending"):
            continue
        out.append({
            "id": int(node.id),
            "text": str(node.text),
            "created_at": str(node.created_at or ""),
            "pending": bool(node.extras.get("cultivation_pending")),
            "draft_id": node.extras.get("cultivation_draft_id"),
            "cognitive_root_id": node.extras.get("cognitive_root_id"),
        })
    return out


def maybe_cultivate_autonomous(rt: "Runtime") -> None:
    """Per-tick autonomous-picker hook (candidate J full mode).

    Substrate picks one pending pool seed during idle ticks and develops
    it via `cultivate`. Cooldown keeps cadence slow (10 min default) —
    ideas need room to settle, not burst-fired. Gates: LLM available +
    System 2 has budget + curiosity drive present.

    Mutates `rt._last_idea_cultivation_ts` on success.
    """
    from process.curiosity import should_explore

    if not rt._llm_active():
        return
    if rt.cognition_load.should_defer_llm(
        rt.loop.ts, energy=rt.substrate.energy,
    ):
        return
    if (rt.loop.ts - rt._last_idea_cultivation_ts
            < rt.idea_cultivation_cooldown_seconds):
        return
    if not should_explore(
        rt.curiosity, rt.substrate, rt.generator, rt.loop.ts,
        threshold=rt.curiosity_threshold,
        cooldown_seconds=rt.curiosity_cooldown_seconds,
    ):
        return
    seed_id = pick_seed(rt)
    if seed_id is None:
        return
    try:
        result = cultivate(
            rt,
            seed_id=seed_id,
            max_iter=rt.idea_cultivation_max_iter,
        )
        if "error" not in result:
            rt._last_idea_cultivation_ts = rt.loop.ts
            # NO _record_s2 — autonomic idea cultivation is substrate's
            # internal effort, not user cognitive load. См. Igor's catch
            # 2026-05-18 about capacity_pressure being user-state.
    except Exception:
        pass


def pick_seed(rt: "Runtime") -> int | None:
    """Oldest pending idea-pool seed id, or None если pool is empty.

    «Oldest first» = FIFO — substrate works through the backlog в
    the order ideas were dropped. The autonomous picker (tick loop)
    calls this — explicit /api/idea always passes `text`, never
    `seed_id`, so this is purely для autonomous path.
    """
    oldest_id: int | None = None
    oldest_created: str = ""
    for node in rt.graph.nodes:
        if node.scope != "graph":
            continue
        if not node.extras.get("idea_pool"):
            continue
        if not node.extras.get("cultivation_pending"):
            continue
        created = str(node.created_at or "")
        if oldest_id is None or created < oldest_created:
            oldest_id = int(node.id)
            oldest_created = created
    return oldest_id
