"""memory routes — созвездие и хроника гиппокампа, снимок коры."""
from __future__ import annotations

from flask import Blueprint, jsonify, request

from .._core import get_runtime

bp = Blueprint("memory", __name__)


@bp.route("/api/memory/constellation")
def api_memory_constellation():
    """2D проекция текстовых снимков фазовой памяти: cos/sin фаз → PCA → [-1, 1]."""
    import numpy as _np
    import re as _re
    rt = get_runtime()
    polluted_pat = _re.compile(r'^\s*\(\d+(\.\d+)?\)')
    entries, phase_rows = [], []
    now = rt.loop.ts
    for snap in list(rt.substrate.phase_memory._snapshots):
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if not text or len(text) < 3 or polluted_pat.match(text):
            continue
        src = str(ctx.get("source", ""))
        if src == "voice":
            continue
        ph = _np.asarray(snap.phases, dtype=float)
        entries.append({"text": text[:200], "source": src, "weight": float(snap.weight),
                        "age_seconds": float(max(0.0, now - snap.ts)), "kind": str(ctx.get("kind", ""))})
        phase_rows.append(ph)
    if len(phase_rows) < 2:
        return jsonify({"ok": True, "points": [], "count": len(phase_rows)})
    width = min(r.shape[0] for r in phase_rows)
    M = _np.asarray([r[:width] for r in phase_rows])
    lifted = _np.hstack([_np.cos(M), _np.sin(M)])
    centered = lifted - lifted.mean(axis=0)
    try:
        _, _S, Vt = _np.linalg.svd(centered, full_matrices=False)
        projected = centered @ Vt[:2].T
    except _np.linalg.LinAlgError:
        return jsonify({"ok": False, "reason": "SVD failed"})
    projected = projected / (_np.abs(projected).max() or 1.0)
    points = [{**e, "x": float(projected[i, 0]), "y": float(projected[i, 1])} for i, e in enumerate(entries)]
    return jsonify({"ok": True, "count": len(points), "points": points})


@bp.route("/api/memory/timeline")
def api_memory_timeline():
    rt = get_runtime()
    limit = max(1, min(500, int(request.args.get("limit", 80))))
    kind_filter = request.args.get("kind", "").strip()
    source_filter = request.args.get("source", "").strip()
    now = rt.loop.ts
    text_bound = []
    for snap in list(rt.substrate.phase_memory._snapshots):
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text:
            continue
        if kind_filter and str(ctx.get("kind", "")) != kind_filter:
            continue
        if source_filter and str(ctx.get("source", "")) != source_filter:
            continue
        text_bound.append({"ts": float(snap.ts), "age_seconds": float(max(0.0, now - snap.ts)),
                           "text": str(text)[:200], "source": str(ctx.get("source", "")),
                           "kind": str(ctx.get("kind", "")), "weight": float(getattr(snap, "weight", 1.0))})
    text_bound.sort(key=lambda e: e["ts"], reverse=True)
    return jsonify({"total": len(text_bound), "entries": text_bound[:limit]})


@bp.route("/api/cortical/snapshot", methods=["GET"])
def api_cortical_snapshot():
    cr = get_runtime().substrate.cortical_resonator
    return jsonify({"n_units": int(cr.n_units), "subtractive": bool(cr.subtractive),
                    "phases": cr.phases.tolist(), "activation": cr.activation.tolist(),
                    "is_excitatory": cr.is_excitatory.tolist(), "coherence": float(cr.coherence()),
                    "active_units": int(cr.active_unit_count()), "active_coherence": float(cr.active_coherence())})
