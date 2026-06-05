"""memory routes - split from api/app.py."""
from __future__ import annotations

from flask import Blueprint, Response, jsonify, render_template, request

from .._core import get_runtime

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


@bp.route("/api/wave/thinking")
def api_wave_thinking():
    """Continuous resonance: what wave engine «hears» в PhaseMemory + recent
    events + active interventions. V1 had a Wave Thoughts sub-tab с this."""
    top_k = max(1, min(20, int(request.args.get("top_k", 5))))
    return jsonify(get_runtime().wave_thinking(top_k=top_k))


@bp.route("/api/phase_space/history")
def api_phase_space_history():
    """Historical chem trajectory для phase-space replay slider.

    Query:
      seconds: window duration в seconds (default 60, max 1800 ≈ 30 min).
      end_offset: seconds back от now к place window end (default 0 = live).

    Returns:
      points: [[ts, x, y], ...] — projected к 2D using same basis
      now_ts: wall-clock now (для slider reference)
      buffer_seconds: total span available в buffer
    """
    from core.phase_space import project
    import time as _time_wc

    rt = get_runtime()
    seconds = max(1, min(1800, int(request.args.get("seconds", 60))))
    end_offset = max(0, int(request.args.get("end_offset", 0)))
    now_ts = _time_wc.time()
    end_ts = now_ts - end_offset
    start_ts = end_ts - seconds

    points = []
    for ts, chem in rt._chem_trajectory:
        if ts < start_ts or ts > end_ts:
            continue
        x, y = project(chem)
        points.append([float(ts), float(x), float(y)])

    # Buffer total span (currently filled) + max capacity (deque maxlen
    # × tick interval). UI uses capacity к scale replay slider exponent.
    buf_span = 0.0
    if rt._chem_trajectory:
        first_ts = rt._chem_trajectory[0][0]
        last_ts = rt._chem_trajectory[-1][0]
        buf_span = float(last_ts - first_ts)
    maxlen = rt._chem_trajectory.maxlen or 0
    capacity_seconds = float(maxlen) * float(rt.tick_interval_seconds)

    return jsonify({
        "points": points,
        "now_ts": float(now_ts),
        "buffer_seconds": buf_span,
        "buffer_size": len(rt._chem_trajectory),
        "capacity_seconds": capacity_seconds,
    })


@bp.route("/api/phase_space")
def api_phase_space():
    """Substrate phase-space data — 5D chem projected к 2D via fixed PCA basis.

    Returns layers for UI rendering:
      - `basis` (5, 2): projection matrix
      - `extents`: {x, y} bounding box of [0,1]^5 chem cube projected
      - `anchors`: {name: [x, y]} — fixed named-state semantic positions
      - `current`: [x, y] — substrate's current chem projected
      - `current_label`: substrate's current `named_state`
      - `kernels`: per-axis kernel banks с projected centres (where inhibition
        wells sit в 2D); shape varies с substrate's accumulated experience
      - `gradient_field`: list of [x, y, dx, dy] — sample drift direction
        в (gain, aperture) plane (other axes held at current substrate)

    UI polls 1Hz typically; trajectory accumulates client-side от /api/state.
    """
    from core.phase_space import (
        PROJECTION_BASIS, axis_extents, gradient_at, project,
        project_anchors, project_kernel, sample_gradient_grid,
        sample_state_grid,
    )
    from core.projections import named_state
    from core.state_vector import CHEM_AXES

    rt = get_runtime()
    state = rt.loop.state
    chem = state.chem

    # Project current substrate position
    cur_x, cur_y = project(chem)

    # Project all kernel banks per-axis. Each (centre, weight) → (x, y)
    # using current chem with axis replaced. Kernels с very low weight
    # filtered к keep UI clean.
    kernels_out = []
    for i, axis_name in enumerate(CHEM_AXES):
        post = rt.substrate.posteriors.get(axis_name)
        if post is None or post.kernel_centres.size == 0:
            continue
        proj = [
            list(project_kernel(float(c), i, chem))
            for c in post.kernel_centres
        ]
        kernels_out.append({
            "axis": axis_name,
            "centres": [float(c) for c in post.kernel_centres],
            "weights": [float(w) for w in post.kernel_weights],
            "projected_centres": proj,
            "width": float(post.kernel_width),
        })

    # Gradient field в (gain, aperture) plane, other axes held at current.
    # Use substrate's actual gamma — drift visualization matches runtime SDE.
    grid = sample_gradient_grid(
        rt.substrate.posteriors, chem, n=7, gamma=float(rt.loop.gamma),
    )
    gradient_field = [[float(x), float(y), float(dx), float(dy)] for x, y, dx, dy in grid]

    # Region topology — coarse 15×15 grid showing «which named_state would
    # dominate at this 2D position» (toggleable heatmap layer)
    topo = sample_state_grid(chem, n=15)
    region_topology = [[float(x), float(y), name] for x, y, name in topo]

    (xmin, xmax), (ymin, ymax) = axis_extents()

    return jsonify({
        "basis": PROJECTION_BASIS.tolist(),
        "extents": {"x": [xmin, xmax], "y": [ymin, ymax]},
        "anchors": {name: list(xy) for name, xy in project_anchors().items()},
        "current": [cur_x, cur_y],
        "current_label": named_state(state),
        "kernels": kernels_out,
        "gradient_field": gradient_field,
        "region_topology": region_topology,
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
        pass

    # 3. Autonomous scout/pump graph nodes (last 30 nodes scanned)
    for node in rt.graph.nodes[-30:]:
        if node.scope == "deleted":
            continue
        if node.type not in ("scout_thought", "pump_node", "hypothesis"):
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
                "scout_thought": f"исследую: «{text}»",
                "pump_node": f"расширяю: «{text}»",
                "hypothesis": f"гипотеза: «{text}»",
            }.get(node.type, text)
            icon = {"scout_thought": "🔍", "pump_node": "🌱",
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
        pass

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
        pass

    # Sort by wall_ts (epoch seconds) — uniform comparison. Items mix loop-ts
    # vs epoch in raw form, so sorting by "ts" would always float epoch к top.
    items.sort(key=lambda x: float(x.get("wall_ts") or 0.0), reverse=True)

    return jsonify({
        "now": float(now_ts),
        "stream": items[:100],
    })


