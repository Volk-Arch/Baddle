"""memory routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime
from utils.swallow import swallowed

bp = Blueprint("memory", __name__)

@bp.route("/api/memory/state-resonance", methods=["GET"])
def api_memory_state_resonance():
    """«What surfaces when I feel like NOW» — dialogue memories whose stored felt-stamp
    is closest to the substrate's CURRENT felt state (matches mood/moment, not topic).
    Returns {ok, memories: [{text, distance, felt}]}."""
    from process.search_memory import state_resonant_memories
    rt = get_runtime()
    top_k = max(1, min(10, int(request.args.get("top_k", 3))))
    return jsonify({"ok": True, "memories": state_resonant_memories(rt, top_k=top_k)})


# User feedback on a substrate card — like/dislike steers the node's Beta
# belief, the SAME channel S2 work moves (no new mechanism). A dislike raises
# β (confidence ↓ + evidence ↑) so the node fades from grounding, analogy
# tuning-forks, and scout reuse («помечена — перестаёт юзаться»); a like raises
# α. Explicit human evidence, weighted heavier than one auto-iteration.
FEEDBACK_STRENGTH = 3.0


@bp.route("/api/node/feedback", methods=["POST"])
def api_node_feedback():
    """Like/dislike a graph node → Beta belief update. Body: {node_id, vote}
    where vote = +1 (like) / −1 (dislike). Returns {ok, confidence, ci} — the
    updated belief AND its credible interval, so the vote shows not just where
    the belief moved but how SURE it is (a lone vote = wide band, accumulated
    evidence = tight). `ci` reads the Beta posterior directly (confidence_ci)."""
    data = request.get_json(silent=True) or {}
    try:
        node_id = int(data.get("node_id"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "node_id required"}), 400
    vote = int(data.get("vote", 0))
    if vote == 0:
        return jsonify({"ok": False, "error": "vote must be +1 or -1"}), 400
    rt = get_runtime()
    ok = rt.graph.bayes_update(
        node_id, supports=(vote > 0), strength=FEEDBACK_STRENGTH,
    )
    if not ok:
        return jsonify({"ok": False, "error": "node not found"}), 404
    node = rt.graph.get_node(node_id)
    return jsonify({"ok": True, "confidence": node.confidence,
                    "ci": rt.graph.confidence_ci(node_id)})


@bp.route("/api/wave/thinking")
def api_wave_thinking():
    """Continuous resonance: what wave engine «hears» в PhaseMemory + recent
    events + active interventions. V1 had a Wave Thoughts sub-tab с this."""
    top_k = max(1, min(20, int(request.args.get("top_k", 5))))
    return jsonify(get_runtime().wave_thinking(top_k=top_k))


@bp.route("/api/phase_space")
def api_phase_space():
    """«Как ты двигаешься» — 5D chem → 2D, ПЕРЕСОБРАНА (Igor: «слишком много
    напихано и работало некорректно» — а не «удалить», как я было прочитал).
    Лёгкая версия: ТОЛЬКО basis + extents + якоря + текущая точка. Выпилено
    из старой: kernels-слой, gradient_field, region_topology (15×15 grid),
    /history-роут с replay-слайдером — тяжёлые слои, из-за которых панель
    была перегружена. Траектория копится клиентски из обычного /api/state
    поллинга (basis @ chem — проекция голый matmul, клиент зеркалит);
    этот роут дёргается один раз на открытие вкладки."""
    from core.phase_space import axis_extents, PROJECTION_BASIS, project, project_anchors
    from core.projections import named_state
    rt = get_runtime()
    state = rt.loop.state
    cur = project(state.chem)
    (xmin, xmax), (ymin, ymax) = axis_extents()
    return jsonify({
        "basis": PROJECTION_BASIS.tolist(),
        "extents": {"x": [xmin, xmax], "y": [ymin, ymax]},
        "anchors": {n: list(xy) for n, xy in project_anchors().items()},
        "current": [cur[0], cur[1]],
        "current_label": named_state(state),
    })


@bp.route("/api/wave/spontaneous")
def api_wave_spontaneous():
    """V1 spontaneous emission — z-score outlier memory recall.
    Returns {emission: {...}} или {emission: null} если no outlier."""
    return jsonify({"emission": get_runtime().spontaneous()})


@bp.route("/api/memory/constellation")
def api_memory_constellation():
    """2D constellation projection of text-bound phase_memory entries.

    Pipeline:
      1. Collect 8-d text-encoded snapshots (skip voice/empty/short/polluted)
      2. Lift к 16-d via [cos(phases), sin(phases)] — respects 2π wrap
      3. PCA project к 2D (top 2 principal components via SVD)
      4. Normalize coordinates к [-1, 1] viewport
      5. Return per-entry {x, y, text, source, weight, age_seconds, kind}

    Substrate's semantic landscape visible — клusters by topic, point size
    by weight (reinforcement count), color by source.
    """
    import numpy as _np
    import re as _re
    rt = get_runtime()
    snaps = list(rt.substrate.phase_memory._snapshots)
    polluted_pat = _re.compile(r'^\s*\(\d+(\.\d+)?\)')
    entries = []
    phase_rows = []
    now = rt.loop.ts
    for snap in snaps:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if not text or len(text) < 3 or polluted_pat.match(text):
            continue
        src = str(ctx.get("source", ""))
        if src == "voice":
            continue
        ph = _np.asarray(snap.phases, dtype=float)
        if ph.shape[0] != 8:
            continue
        entries.append({
            "text": text[:200],
            "source": src,
            "weight": float(snap.weight),
            "age_seconds": float(max(0.0, now - snap.ts)),
            "kind": str(ctx.get("kind", "")),
        })
        phase_rows.append(ph)

    if len(phase_rows) < 2:
        return jsonify({"ok": True, "points": [], "count": len(phase_rows)})

    M = _np.asarray(phase_rows)  # (N, 8) phases
    # Lift к 16-d cos/sin для circular geometry
    lifted = _np.hstack([_np.cos(M), _np.sin(M)])  # (N, 16)
    centered = lifted - lifted.mean(axis=0)

    # PCA via SVD — top 2 principal components
    try:
        _, _S, Vt = _np.linalg.svd(centered, full_matrices=False)
        components = Vt[:2]  # (2, 16)
        projected = centered @ components.T  # (N, 2)
    except _np.linalg.LinAlgError:
        return jsonify({"ok": False, "reason": "SVD failed"})

    # Normalize к [-1, 1] viewport
    pmax = _np.abs(projected).max() or 1.0
    projected = projected / pmax

    points = [
        {**e, "x": float(projected[i, 0]), "y": float(projected[i, 1])}
        for i, e in enumerate(entries)
    ]
    return jsonify({
        "ok": True,
        "count": len(points),
        "points": points,
    })


@bp.route("/api/memory/timeline")
def api_memory_timeline():
    """V1 dashboard memory timeline — chronological list of text-bound
    PhaseMemory entries. Params:
      limit (1..500, default 80) — max entries returned (newest first)
      kind — filter by snap.context.kind (word/sentence/...)
      source — filter by snap.context.source

    Returns {total, entries: [{ts, age, text, source, kind}, ...]}.
    """
    rt = get_runtime()
    limit = max(1, min(500, int(request.args.get("limit", 80))))
    kind_filter = request.args.get("kind", "").strip()
    source_filter = request.args.get("source", "").strip()

    now = rt.loop.ts
    snaps = list(rt.substrate.phase_memory._snapshots)
    text_bound = []
    for snap in snaps:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text:
            continue
        if kind_filter and str(ctx.get("kind", "")) != kind_filter:
            continue
        if source_filter and str(ctx.get("source", "")) != source_filter:
            continue
        text_bound.append({
            "ts": float(snap.ts),
            "age_seconds": float(max(0.0, now - snap.ts)),
            "text": str(text)[:200],
            "source": str(ctx.get("source", "")),
            "kind": str(ctx.get("kind", "")),
            "weight": float(getattr(snap, "weight", 1.0)),
        })
    # Newest first
    text_bound.sort(key=lambda e: e["ts"], reverse=True)
    return jsonify({
        "total": len(text_bound),
        "entries": text_bound[:limit],
    })


@bp.route("/api/cortical/snapshot", methods=["GET"])
def api_cortical_snapshot():
    """Raw cortical_resonator state — phases + activation per unit.

    For real-time visualization: 64 dots placed at phase angles на circle,
    activation maps к opacity + size. Excitatory vs inhibitory differs
    color (E cyan, I coral) — Dale's law colored.
    """
    rt = get_runtime()
    cr = rt.substrate.cortical_resonator
    return jsonify({
        "n_units": int(cr.n_units),
        "subtractive": bool(cr.subtractive),
        "phases": cr.phases.tolist(),
        "activation": cr.activation.tolist(),
        "is_excitatory": cr.is_excitatory.tolist(),
        "coherence": float(cr.coherence()),
        "active_units": int(cr.active_unit_count()),
        "active_coherence": float(cr.active_coherence()),
    })


@bp.route("/api/thinking-stream", methods=["GET"])
def api_thinking_stream():
    """Aggregate substrate's continuous mental activity.

    Returns chronological list (newest first) of «thoughts» from:
    - Wave events (focus/dissonance/recall) с text если recall surfaced
    - Spontaneous z-score recall emissions (current state-resonance)
    - Recent autonomous scout/pump graph nodes (curiosity-driven)
    - REM cycle summary (replay + emotional + creative outcomes)
    - Goal lifecycle events (completed/missed) с substrate delta

    Query: ?since=<unix_ts> (default 0 — full window)
    Returns: {now, stream: [{ts, kind, text, icon}, ...]}.
    """
    import datetime as _dt
    import time as _time
    rt = get_runtime()
    since_raw = request.args.get("since", "0")
    try:
        since = float(since_raw)
    except ValueError:
        since = 0.0

    now_ts = rt.loop.ts
    # Wall-clock anchor for converting loop-time events к real time.
    # event_wall = now_wall - (now_loop - event_loop).
    now_wall = _time.time()

    def _loop_to_wall(loop_ts: float) -> float:
        return now_wall - (now_ts - loop_ts)

    items: list[dict] = []

    # 1. Wave events (loop ts based)
    for evt in rt._recent_events:
        ts = float(evt.get("ts", 0.0))
        if ts < since:
            continue
        kind = str(evt.get("kind", ""))
        text = (evt.get("text") or "").strip()
        coh = float(evt.get("coherence", 0.0))
        if kind == "recall" and text:
            label = f"вспомнилось: «{text[:120]}»"
        elif kind == "focus":
            label = f"фокус (R={coh:.2f})"
        elif kind == "dissonance":
            label = f"диссонанс (R={coh:.2f})"
        else:
            label = f"{kind} (R={coh:.2f})"
        icon = {"recall": "◯", "focus": "🌊", "dissonance": "⚡"}.get(kind, "•")
        items.append({
            "ts": ts, "wall_ts": _loop_to_wall(ts),
            "kind": kind, "text": label, "icon": icon,
        })

    # 2. Spontaneous z-score emission (current — surface if active)
    try:
        sp = rt.spontaneous()
        if sp and sp.get("text"):
            items.append({
                "ts": now_ts, "wall_ts": now_wall,
                "kind": "spontaneous",
                "text": f"спонтанно: «{str(sp['text'])[:120]}» (z={sp.get('z', 0):.1f})",
                "icon": "💭",
            })
    except Exception:
        swallowed()

    # 3. Autonomous scout/pump graph nodes (last 30 nodes scanned).
    # ⚠ LIVE node types are scout_seed / pump_thought (graph-core rebuild) —
    # the old scout_thought/pump_node filter matched NOTHING, so the thought
    # section of «События substrate» silently died (type-drift; same class of
    # bug as emissions.py's «scout_thought — ОТСТАЛ от scout.py»).
    for node in rt.graph.nodes[-30:]:
        if node.scope == "deleted":
            continue
        if node.type not in ("scout_seed", "pump_thought", "hypothesis"):
            continue
        try:
            ts_n = _dt.datetime.fromisoformat(
                node.created_at.replace("Z", "+00:00"),
            ).timestamp()
            # Translate wall-clock к loop ts (approx — last_collapse_ts as anchor)
            # Simpler: include только if reasonably recent by wall-clock too.
            if ts_n < since and since > 0:
                continue
            text = (node.text or "").strip()[:150]
            label = {
                "scout_seed": f"исследую: «{text}»",
                "pump_thought": f"расширяю: «{text}»",
                "hypothesis": f"гипотеза: «{text}»",
            }.get(node.type, text)
            icon = {"scout_seed": "🔍", "pump_thought": "🌱",
                     "hypothesis": "💡"}.get(node.type, "•")
            items.append({
                "ts": ts_n, "wall_ts": ts_n,  # already epoch seconds
                "kind": node.type, "text": label, "icon": icon,
            })
        except Exception:
            continue

    # 4. REM cycle summary (if recently fired)
    last_rem = getattr(rt, "_last_rem_run_ts", -float("inf"))
    if last_rem > since:
        summary = getattr(rt, "_last_rem_summary", {}) or {}
        wr = summary.get("wave_replay", {})
        em = summary.get("emotional", {})
        cr = summary.get("creative", {})
        parts = []
        if isinstance(wr, dict) and wr.get("replays"):
            parts.append(f"реплеи {wr['replays']}")
        if isinstance(em, dict) and em.get("pumped"):
            parts.append(f"пампы {em['pumped']}")
        if isinstance(cr, dict) and cr.get("merged"):
            parts.append(f"creative-links {cr['merged']}")
        meta = " · ".join(parts) if parts else "ночной цикл"
        items.append({
            "ts": last_rem, "wall_ts": _loop_to_wall(last_rem),
            "kind": "rem", "text": f"REM: {meta}", "icon": "🌙",
        })

    # 5. Substrate interventions (novelty / converge)
    for itv in rt._recent_interventions:
        ts = float(itv.get("ts", 0.0))
        if ts < since:
            continue
        kind = str(itv.get("kind", "")) or "intervention"
        urgency = float(itv.get("urgency", 0))
        icon = {"novelty": "✨", "converge": "🎯"}.get(kind, "•")
        label = {
            "novelty": f"новизна — встряхиваю K (urgency {urgency:.2f})",
            "converge": "застрял в неопределённости — стягиваю конус (converge K)",
        }.get(kind, f"{kind} urgency {urgency:.2f}")
        items.append({
            "ts": ts, "wall_ts": _loop_to_wall(ts),
            "kind": kind, "text": label, "icon": icon,
        })

    # 6. Book ingest — recent text-bound phase_memory entries (last 15)
    try:
        snaps = list(rt.substrate.phase_memory._snapshots)[-25:]
        book_seen: set[str] = set()
        for snap in reversed(snaps):
            ctx = snap.context or {}
            src = str(ctx.get("source", ""))
            if src in ("", "stream"):
                continue  # streaming words too noisy
            text = (ctx.get("text") or "").strip()
            if not text or text in book_seen:
                continue
            book_seen.add(text)
            ts = float(snap.ts)
            if ts < since:
                continue
            items.append({
                "ts": ts, "wall_ts": _loop_to_wall(ts),
                "kind": "ingest",
                "text": f"усвоил [{src}]: «{text[:100]}»",
                "icon": "📖",
            })
            if len(book_seen) >= 6:
                break
    except Exception:
        swallowed()

    # 7. Biological antenna — week-scale companion observations
    try:
        REGIME_TR_ICON = {"FLOW": "🌊", "REST": "💤", "PROTECT": "🛡", "CONFESS": "🙏"}
        for obs in rt.long_period_observer.recent_observations(limit=8):
            ts = float(obs.get("ts", 0.0))
            if ts < since:
                continue
            items.append({
                "ts": ts, "wall_ts": _loop_to_wall(ts),
                "kind": "antenna",
                "text": str(obs.get("text", "")),
                "icon": "👁",
            })

    except Exception:
        swallowed()

    # Sort by wall_ts (epoch seconds) — uniform comparison. Items mix loop-ts
    # vs epoch in raw form, so sorting by "ts" would always float epoch к top.
    items.sort(key=lambda x: float(x.get("wall_ts") or 0.0), reverse=True)

    return jsonify({
        "now": float(now_ts),
        "stream": items[:100],
    })


