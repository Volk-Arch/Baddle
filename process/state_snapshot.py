"""state_snapshot — registry-driven JSON view of substrate for UI.

Extracted 2026-05-15 per logic audit (2026-05-15) finding C.
Replaces ~200 LOC hand-assembled dict в Runtime.

**Pattern.** A `snapshot(rt)` walks the `DOMAINS` registry — each domain
function takes `(rt, ctx)` and returns a flat sub-dict. `ctx` carries
the cross-domain intermediates computed once в `_build_context(rt)`
(HRV state, freq_regime, dominant_loop, precision proximities, q_factor)
so domains не recompute. `snapshot` merges sub-dicts into one flat dict,
preserving the existing UI/API shape (back-compat).

Per § Unifying principle в `planning/roadmap.md`: «every user-facing
metric is `f(state)`». Each domain is a pure-ish projection function.
The metrics tree (#5 в the unifying principle notes) falls out for
free — it IS the DOMAINS list made visible.

**Future move (deferred):** make snapshot return `{domain: {...}}`
nested shape вместо flat merge. Currently flat для UI back-compat;
nesting = breaking change requiring UI rewrite.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from core.precision_map import (
    FOUR_F_KEYS,
    SIGNATURE_KEYS,
    precision_proximities,
    precision_scales,
    renormalised_subset,
)
from core.phase_dynamics import distinctness, kuramoto_order_parameter
from core.projections import (
    activity_zone,
    activity_zone_rich,
    aperture_radians,
    autonomic_tone,
    balance,
    balance_contributions,
    bio_rhythm,
    dmn_tpn_scale,
    dopamine_serotonin_profile,
    engagement_scale,
    focus_scale,
    frequency_proximities,
    frequency_regime,
    named_state_binding,
    posterior_confidence,
    q_factor,
    russell_emotion,
    tempo_scale,
)
from process.capacity_policy import get_policy
from process.curiosity import should_explore
from process.loop_engine import select_dominant
from process.spectral import (
    baddle_spectrum,
    body_spectrum,
    cortical_spectrum,
    human_spectrum,
    log_freq_grid,
    phase_locking_value,
    resonance,
)

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# ── Shared cross-domain intermediates ──────────────────────────────────


def _build_context(rt: "Runtime") -> dict[str, Any]:
    """Pre-compute the intermediates several domains share.

    Multiple groups (frequency / capacity / dominant_loop / precision_map
    / radar) read the same HRV snapshot + precision proximities + Q-
    factor + freq_regime. Compute once per snapshot — UI polls 1/s, не
    redundant per group.
    """
    body = rt.loop.state.body
    hrv = rt._latest_hrv()
    hrv_coh = hrv.get("hrv_coherence")
    hrv_rmssd = hrv.get("hrv_rmssd")
    ne = float(rt.loop.state.chem[2])
    freq_regime = frequency_regime(hrv_coh, hrv_rmssd, ne)
    # Smoothed named_state for downstream (UI radar trait split).
    ns_smoothed = rt._smoothed_named_state()
    # Dominant loop derives from loop_engine competitive activations
    # (V1 port — 4-loop weighted fuzzy product + Welford adaptive).
    # Activations live на Runtime, populated в tick by `loop_engine.
    # activate_loops`. State_snapshot just selects argmax.
    loop_activations = dict(getattr(rt, "_loop_activations", {}) or {})
    dom_loop = select_dominant(loop_activations) if loop_activations else "B1_Homeostasis"
    precision_dict = rt._precision_dict()
    prox = precision_proximities(*rt.loop.state.chem, precision_dict)
    # Trait variant — neutral chem, same posterior precision.
    prox_trait = precision_proximities(0.5, 0.5, 0.5, 0.5, 0.5, precision_dict)
    qf = q_factor(
        rt.substrate.posteriors,
        body_phases=rt.loop.state.body,
        timewave_phases=rt.substrate.timewaves.phases(),
    )
    hrv_surp = (
        rt.hrv_surprise_tracker.surprise(float(hrv_coh), rt._current_hour())
        if hrv_coh is not None else 0.0
    )
    return {
        "body": body,
        "coh_R": float(kuramoto_order_parameter(body)),
        "dist": float(distinctness(body)),
        "hrv": hrv,
        "hrv_coh": hrv_coh,
        "hrv_rmssd": hrv_rmssd,
        "ne": ne,
        "freq_regime": freq_regime,
        "dom_loop": dom_loop,
        "loop_activations": loop_activations,
        "precision_dict": precision_dict,
        "prox": prox,
        "prox_trait": prox_trait,
        "q_factor": qf,
        "hrv_surp": hrv_surp,
    }


# ── Domain groups ──────────────────────────────────────────────────────


def _kinematic(rt: "Runtime", ctx: dict) -> dict:
    """Raw state vector + Kuramoto coherence + body distinctness."""
    return {
        "tick": rt.loop.tick_count,
        "ts": rt.loop.ts,
        "chem": [float(v) for v in rt.loop.state.chem],
        "aux": [float(v) for v in rt.loop.state.aux],
        "body": [float(v) for v in ctx["body"]],
        "coherence_R": ctx["coh_R"],
        "distinctness": ctx["dist"],
    }


def _named(rt: "Runtime", ctx: dict) -> dict:
    """Named-state proximities + balance + horizon + aperture. Smoothed
    `named_state` + proximities per pre-work § projection smoothing."""
    return {
        "balance": balance(rt.loop.state),
        "named_state": rt._smoothed_named_state(),
        "named_state_proximities": rt._smoothed_named_state_proximities(),
        "horizon_state": rt._current_horizon_state(),
        "aperture_radians": aperture_radians(rt.loop.state),
        "q_factor": ctx["q_factor"],
    }


def _attribution(rt: "Runtime", ctx: dict) -> dict:
    """Contribution attribution — «кто вносит вклад». The dominant driver of
    `balance` (additive log decomposition → the «guilty» axis) + the binding
    constraint on the current named_state (its smallest fuzzy factor). All from
    the real formulas (core/projections), no magic. Feeds the «Влияние» panel +
    the quiet header readout. Decomposes against the smoothed named_state the UI
    shows, so the explanation matches the label."""
    st = rt.loop.state
    return {
        "attribution": {
            "balance": balance_contributions(st),
            "named_state": named_state_binding(st, rt._smoothed_named_state()),
        },
    }


def _bio(rt: "Runtime", ctx: dict) -> dict:
    """Biological time — the substrate's living heart + breath rate (chem-modulated,
    EXPRESSED) + the autonomic симпатика↔парасимпатика lean. The avatar beats /
    breathes at these rates; the SDE/body integration stays at the regular tick
    (gotcha: tick ≠ heartbeat). See core.projections.bio_rhythm / autonomic_tone."""
    st = rt.loop.state
    return {"bio": {**bio_rhythm(st), "autonomic": autonomic_tone(st)}}


def _capacity(rt: "Runtime", ctx: dict) -> dict:
    """Activity zone + HRV-aware rich zone + per-contour capacity pressure.
    Smoothed `capacity_pressure` per pre-work § projection smoothing."""
    return {
        "activity_zone": activity_zone(rt.loop.state),
        "activity_zone_rich": activity_zone_rich(rt.loop.state, ctx["hrv_coh"]),
        "capacity_pressure": rt._smoothed_capacity_pressure(),
    }


def _frequency(rt: "Runtime", ctx: dict) -> dict:
    """HRV-derived frequency carrier regime + proximities + time-of-day
    surprise + HRV autonomic band powers (b.4 — raw VLF/LF/HF + LF/HF
    ratio from RR buffer)."""
    from adapters.hrv_metrics import calculate_hrv_band_powers
    rr_buf = list(getattr(rt.hrv_sim, "_rr_buffer", []))
    bands = calculate_hrv_band_powers(rr_buf) if rr_buf else {
        "vlf": None, "lf": None, "hf": None, "lf_hf_ratio": None,
    }
    return {
        "frequency_regime": ctx["freq_regime"],
        "frequency_proximities": frequency_proximities(
            ctx["hrv_coh"], ctx["hrv_rmssd"], ctx["ne"],
        ),
        "hrv_surprise": round(ctx["hrv_surp"], 4),
        "dominant_loop": ctx["dom_loop"],
        "loop_activations": ctx["loop_activations"],
        # focus_residue retired 2026-05-18 — see core/state_metrics.py.
        "hrv_bands": bands,
    }


def _precision_map(rt: "Runtime", ctx: dict) -> dict:
    """Precision-weighted state map — 4F trauma-response + syndrome
    signatures + 4 bipolar balance scales (precision_scales)."""
    return {
        "four_f_response": renormalised_subset(ctx["prox"], FOUR_F_KEYS),
        "syndrome_proximities": renormalised_subset(ctx["prox"], SIGNATURE_KEYS),
        "balance_scales": precision_scales(ctx["prox"]),
    }


def _radar(rt: "Runtime", ctx: dict) -> dict:
    """Personality radar — 6 axes (anchor-based + engagement + focus +
    tempo + DMN/TPN). Trait/state split on A/D/E."""
    # Build с trait_position for A/D first (precision_scales applied к
    # neutral-chem proximities isolates slow-precision contribution).
    bs = precision_scales(ctx["prox"])
    bs_trait = precision_scales(ctx["prox_trait"])
    trait_by_key = {s["key"]: s["position"] for s in bs_trait}
    for s in bs:
        if s["key"] in ("truth_source", "agency"):
            t = trait_by_key.get(s["key"])
            if t is not None:
                s["trait_position"] = t
    radar = {s["key"]: s for s in bs}
    radar["engagement"] = engagement_scale(rt.substrate.posteriors)
    # E trait — mean posterior_confidence (pure precision; coherence
    # contribution к Q is the «state» half, kept в `position`).
    chem_axes = ("gain", "hyst", "aperture", "plasticity", "damping")
    mean_prec = (
        sum(posterior_confidence(rt.substrate.posteriors.get(k))
            for k in chem_axes) / max(1, len(chem_axes))
    )
    radar["focus"] = focus_scale(
        ctx["q_factor"], mean_posterior_precision=mean_prec,
    )
    tempo = tempo_scale(frequency_proximities(
        ctx["hrv_coh"], ctx["hrv_rmssd"], ctx["ne"],
    ))
    if tempo is not None:
        radar["tempo"] = tempo
    tpn = dmn_tpn_scale(rt._origin_window)
    if tpn is not None:
        radar["tpn_dmn"] = tpn
    return {"radar_scales": radar}


def _posteriors(rt: "Runtime", ctx: dict) -> dict:
    """Bayesian posterior axes — mean/variance/evidence."""
    return {
        "posteriors": {
            name: {
                "mean": p.mean,
                "variance": p.variance,
                "evidence": p.evidence_count,
            }
            for name, p in rt.substrate.posteriors.items()
        },
    }


def _origin_horizon(rt: "Runtime", ctx: dict) -> dict:
    """Substrate's current «where am I looking» + horizon chip."""
    return {
        "origin": rt._current_origin(),
        "horizon": rt._horizon_chip(),
    }


def _events(rt: "Runtime", ctx: dict) -> dict:
    """Recent wave events + interventions. Layer 3 stuck_observation retired
    в c.6 (subtractive paradigm makes attractor structurally hard)."""
    return {
        "recent_events": list(rt._recent_events[-15:]),
        "recent_interventions": list(rt._recent_interventions[-5:]),
    }


def _quality(rt: "Runtime", ctx: dict) -> dict:
    """Asymmetric coupling health score + Layer 4 outcome summary."""
    return {
        "pattern_health": rt._current_pattern_health(),
        "outcome": rt._outcome_summary(),
    }


def _antenna(rt: "Runtime", ctx: dict) -> dict:
    """Biological antenna — long-period observer buffer + recent obs."""
    return {
        "antenna": {
            "buffer_size": rt.long_period_observer.buffer_size,
            "recent": rt.long_period_observer.recent_observations(limit=5),
        },
    }


def _regime(rt: "Runtime", ctx: dict) -> dict:
    """R-C sync_regime + change ts + capacity policy + cognition load.
    sync_regime label стays for UI; policy теперь continuous (от proximities)."""
    return {
        "cognition": rt.cognition_load.snapshot(rt.loop.ts),
        "sync_regime": rt._last_sync_regime,
        "sync_regime_change_ts": float(rt._last_sync_regime_change_ts),
        "policy": get_policy(rt.loop.state),
    }


def _subsystem_counts(rt: "Runtime", ctx: dict) -> dict:
    """Graph / phase memory / dispatcher / counter-wave / HRV sim counts."""
    return {
        "graph_nodes": len(rt.graph.nodes),
        "phase_memory": len(rt.substrate.phase_memory),
        "dispatcher_signals": rt.dispatcher.stats(),
        "counter_wave_active": rt.counter_wave.active_count,
        "hrv_sim_enabled": rt.hrv_sim.enabled,
        "hrv_buffer": len(rt.hrv_sim._rr_buffer),
    }


def _curiosity(rt: "Runtime", ctx: dict) -> dict:
    """Curiosity — idle / explore count / score / should_explore."""
    return {
        "curiosity": {
            "idle_seconds": rt.curiosity.idle_seconds(rt.loop.ts),
            "explore_count": rt.curiosity.explore_count,
            "score": rt._curiosity_score(),
            "should_explore": should_explore(
                rt.curiosity, rt.substrate, rt.generator, rt.loop.ts,
                threshold=rt.curiosity_threshold,
            ),
        },
    }


def _cortical(rt: "Runtime", ctx: dict) -> dict:
    """N=64 cortical resonator coherence / active count / subtractive flag."""
    return {
        "cortical": {
            "subtractive": rt.substrate.cortical_resonator.subtractive,
            "n_units": rt.substrate.cortical_resonator.n_units,
            "coherence": rt.substrate.cortical_resonator.coherence(),
            "active_coherence": rt.substrate.cortical_resonator.active_coherence(),
            "active_units": rt.substrate.cortical_resonator.active_unit_count(),
        },
    }


def _clock(rt: "Runtime", ctx: dict) -> dict:
    """Substrate's decoded sense of time — 3 timewaves → wall-clock string."""
    return {"clock": rt.substrate.timewaves.decoded_clock()}


def _autonomous_life(rt: "Runtime", ctx: dict) -> dict:
    """Layers 2 + 3 autonomous-life scalars (Layer 1 ships в baseline math,
    nothing к surface — it's derived от timewaves' circadian phase, already
    visible через `clock`). `energy` ∈ [0, 1] — homeostatic reservoir,
    depletes per LLM call, recovers idle. `valence` ∈ approx [-1, +1] —
    emotional weather, slow AR(1) drift. `negative_rpe_streak` —
    counter of recent failed-prediction tasks (triggers `substrate_
    frustrated` event ≥ 3). См. docs/substrate-autonomous-life.md.

    Note: substrate's «task expectation» is NOT a separate field — it's
    chem[1] (5HT/hyst). RPE drives chem[0] (DA/gain) directly; biology
    couplings propagate downstream. Read 5HT / DA value от chem array.

    `couplings` surfaces 4 key learned cross-couplings из substrate's
    Hopfield matrix w[i,j] (core/couplings.py:biology_init). Hebbian
    per-tick update shifts these toward substrate's lived experience —
    initial mutual-inhibition defaults gradually adapt к the chem
    patterns substrate experiences successfully. `delta` shows
    deviation от the biology_init initial value, surfacing literal
    «learning» в the chem couplings layer."""
    cw = rt.substrate.couplings.w
    # Biology_init defaults — same indices + signs as core/couplings.py
    # biology_pairs (DA=0, 5HT=1, NE=2, ACh=3, GABA=4, valence=5,
    # agency=6, burnout=7).
    _SCALE = 0.3  # matches biology_init default scale
    _INIT = {
        "da_5ht":   -_SCALE,         # mutual inhibition (gain↔hyst)
        "da_ne":    +_SCALE,         # catecholamine co-activation
        "da_valence": +_SCALE * 0.3,  # motivation→affect
        "burnout_da": -_SCALE * 0.4,  # exhaustion drains drive
    }
    pairs = {
        "da_5ht":     (0, 1),
        "da_ne":      (0, 2),
        "da_valence": (0, 5),
        "burnout_da": (7, 0),
    }
    couplings_out: dict = {}
    for name, (i, j) in pairs.items():
        if i < cw.shape[0] and j < cw.shape[1]:
            current = float(cw[i, j])
            delta = current - _INIT[name]
            couplings_out[name] = {
                "value": round(current, 4),
                "init": round(_INIT[name], 4),
                "delta": round(delta, 4),
            }
    # auto_life_trajectory (metrics audit B) — energy/mood/valence over
    # last N tick_history entries. Point estimates above + trend here.
    traj = list(rt._tick_history)[-60:]
    trajectory = {
        "energy": [round(float(h.get("energy", 0.0)), 3) for h in traj],
        "mood": [round(float(h.get("mood", 0.0)), 3) for h in traj],
        "valence": [round(float(h.get("valence", 0.0)), 3) for h in traj],
    } if traj else {"energy": [], "mood": [], "valence": []}
    return {
        "autonomous_life": {
            "energy": round(float(rt.substrate.energy), 4),
            "valence": round(float(rt.substrate.valence), 4),
            "negative_rpe_streak": int(rt.substrate.negative_rpe_streak),
            "profile": dopamine_serotonin_profile(rt.loop.state),
            "russell": russell_emotion(rt.loop.state),
            "couplings": couplings_out,
        },
        "auto_life_trajectory": trajectory,
    }


# ── Metrics audit B — UI-helpful projections (2026-05-20) ───────────────


def _coupling_shifts(rt: "Runtime", ctx: dict) -> dict:
    """Top-5 most-shifted couplings от biology_init baseline — substrate's
    «learning footprint» одним списком. Walks the whole Hopfield w matrix
    (off-diagonal), diffs против а fresh biology_init, ranks by |delta|.

    Companion-paradigm: literal surface of what Hebbian actually moved
    через substrate's lived experience, не the hardcoded 4-pair subset in
    autonomous_life.
    """
    import numpy as np
    from core.couplings import CouplingMatrix
    from core.state_vector import AUX_AXES, CHEM_AXES
    cw = rt.substrate.couplings.w
    try:
        baseline = CouplingMatrix.biology_init(n_units=cw.shape[0]).w
    except Exception:
        return {"coupling_top_shifts": []}
    # Axis labels by index (chem 5 + aux 3 + body cos/sin).
    names = list(CHEM_AXES) + list(AUX_AXES)

    def _label(idx: int) -> str:
        return names[idx] if idx < len(names) else f"body{idx - len(names)}"

    diff = cw - baseline
    n = cw.shape[0]
    shifts = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = float(diff[i, j])
            if abs(d) < 1e-4:
                continue
            shifts.append((abs(d), i, j, d))
    shifts.sort(key=lambda x: -x[0])
    top = []
    for _absd, i, j, d in shifts[:5]:
        top.append({
            "pair": f"{_label(i)}→{_label(j)}",
            "delta": round(d, 4),
            "direction": "strengthened" if d > 0 else "weakened",
            "value": round(float(cw[i, j]), 4),
        })
    return {"coupling_top_shifts": top}


def _chem_motion(rt: "Runtime", ctx: dict) -> dict:
    """Chem-trajectory bbox — how much substrate moved recently in 5D chem
    space. Reads `_chem_trajectory` (wall-ts, chem[5]) over last window;
    reports per-axis span + total path length + net displacement.

    Per audit ADD «how much substrate moved last N min». High span =
    substrate exploring; near-zero = settled / stuck.
    """
    import numpy as np
    from core.state_vector import CHEM_AXES
    traj = list(rt._chem_trajectory)[-300:]  # last ~300 samples
    if len(traj) < 2:
        return {"chem_trajectory_bbox": None}
    chems = np.asarray([c for _ts, c in traj], dtype=float)  # (N, 5)
    span = (chems.max(axis=0) - chems.min(axis=0))
    # Path length — sum of consecutive L2 steps.
    steps = np.linalg.norm(np.diff(chems, axis=0), axis=1)
    path_len = float(steps.sum())
    net = float(np.linalg.norm(chems[-1] - chems[0]))
    return {
        "chem_trajectory_bbox": {
            "span": {ax: round(float(span[i]), 4) for i, ax in enumerate(CHEM_AXES)},
            "span_peak": round(float(span.max()), 4),
            "path_length": round(path_len, 4),
            "net_displacement": round(net, 4),
            "samples": len(traj),
        },
    }


def _memory_stats(rt: "Runtime", ctx: dict) -> dict:
    """Phase-memory health + recent recall resonance — per audit ADD.

    phase_memory_stats: total snapshots · per-source breakdown ·
    recall_rate (recall events / recent window).
    recent_recall_resonance: top similarities of recent recall events
    («what's currently resonating»).
    """
    pm = rt.substrate.phase_memory
    total = len(pm)
    by_source: dict[str, int] = {}
    try:
        for snap in pm._snapshots:
            src = str((snap.context or {}).get("source", "unknown")) or "unknown"
            by_source[src] = by_source.get(src, 0) + 1
    except Exception:
        pass
    # Recall events from recent buffer + their similarities.
    recalls = [
        e for e in rt._recent_events
        if e.get("kind") == "recall" and e.get("similarity") is not None
    ]
    resonance = sorted(
        (
            {"text": (e.get("text") or "")[:80],
             "similarity": round(float(e["similarity"]), 3),
             "source": e.get("source", "")}
            for e in recalls
        ),
        key=lambda x: -x["similarity"],
    )[:5]
    return {
        "phase_memory_stats": {
            "total": total,
            "by_source": by_source,
            "recent_recalls": len(recalls),
        },
        "recent_recall_resonance": resonance,
    }


def _recent_thoughts(rt: "Runtime", ctx: dict) -> dict:
    """Last 5 substrate-generated graph nodes (scout / pump / REM / idea /
    meta_reflection) — «what substrate generated unprompted». Per audit ADD.

    Surfaces substrate's autonomous output stream alongside metrics —
    visible «inner life» one list. Filters к autonomous node types,
    newest-first by created_at.
    """
    _AUTO_TYPES = {
        "scout", "pump", "rem", "idea", "meta_reflection",
        "spontaneous", "wave_response", "synth",
    }
    out = []
    for n in reversed(rt.graph.nodes):
        if n.scope != "graph":
            continue
        if n.type not in _AUTO_TYPES:
            continue
        out.append({
            "type": n.type,
            "text": (n.text or "")[:100],
            "topic": n.topic or "",
            "created_at": n.created_at,
        })
        if len(out) >= 5:
            break
    return {"recent_thoughts": out}


def _spectral_body(rt: "Runtime", ctx: dict) -> dict:
    """Temporal FFT over body[3] rolling buffer — VLF / LF / HF band
    powers per axis (breath / hr / typing) + PLV cross-coupling pairs
    (b.3): breath↔cortical, hr↔cortical, breath↔hr. Empty buffer (cold
    start) → zero bands + zero PLVs. Workstream b lens, paradigm-agnostic."""
    import numpy as np
    buf = list(rt._body_buffer)
    arr = np.asarray(buf, dtype=float) if buf else np.zeros((0, 3))
    spectrum = body_spectrum(arr)
    cortical_buf = np.asarray(rt._cortical_mean_phase_buffer, dtype=float)
    if arr.shape[0] > 0 and cortical_buf.size > 0:
        n = min(arr.shape[0], cortical_buf.size)
        breath_ph = arr[-n:, 0]
        hr_ph = arr[-n:, 1]
        cortical_ph = cortical_buf[-n:]
        plv = {
            "breath_cortical": round(
                phase_locking_value(breath_ph, cortical_ph), 4,
            ),
            "hr_cortical": round(
                phase_locking_value(hr_ph, cortical_ph), 4,
            ),
            "breath_hr": round(phase_locking_value(breath_ph, hr_ph), 4),
        }
    else:
        plv = {"breath_cortical": 0.0, "hr_cortical": 0.0, "breath_hr": 0.0}
    return {"spectral_body": {**spectrum, "plv": plv}}


def _spectral_cortical(rt: "Runtime", ctx: dict) -> dict:
    """Spatial FFT over N=64 cortical phase ring — peak spatial frequency
    + top-3 powers + uniformity. Captures «what's the wavelength of the
    current cortical pattern». Workstream b lens."""
    phases = rt.substrate.cortical_resonator.phases
    return {"spectral_cortical": cortical_spectrum(phases)}


def _spectrum(rt: "Runtime", ctx: dict) -> dict:
    """Resonance analyzer — human (RR) vs baddle (body + cortical) on ONE log-
    frequency axis 0.02-2.5 Hz. breath/heart = the bio band where human↔baddle
    resonance physically lives (read where the two traces overlap); cortical
    «thinking» = baddle's high band (the resonator's natural velocities run faster
    than the body rhythms, up toward the 2.5 Hz tick Nyquist). resonance = peak
    alignment in the overlap. All math in process.spectral (single source)."""
    grid = log_freq_grid()
    cort = getattr(rt.substrate, "cortical_resonator", None)
    bio = bio_rhythm(rt.loop.state)
    baddle = baddle_spectrum(
        bio.get("breath_hz"), bio.get("hr_hz"),
        cortical_velocities=getattr(cort, "last_velocity", None),
        cortical_activation=getattr(cort, "activation", None),
        chem_traj=getattr(rt, "_chem_trajectory", None),
        grid=grid,
    )
    # Last ~96 RR only — the full 240-sample buffer (~2-4 min) makes the breath
    # peak lag minutes behind a rhythm change; 96 still resolves down to 0.08 Hz
    # but responds to «отклик к RR» in ~1 min.
    human = human_spectrum(rt._latest_rr_buffer()[-96:], grid=grid)
    return {
        "spectrum": {
            # full precision — the slow decades (1e-6 Hz) round to 0.0 at 4dp,
            # which breaks log(x) on the axis.
            "grid": [float(f) for f in grid],
            "baddle": baddle,
            "human": human,
            "resonance": resonance(human["peaks"], baddle["peaks"]),
        },
    }


def _text_encoder(rt: "Runtime", ctx: dict) -> dict:
    """Char-level encoder learning state — total chars absorbed + basis status.

    Substrate-grown vocabulary signature. Cooccur matrix accumulates от chat +
    book ingest; SVD basis recomputed lazily every `recompute_interval` chars.
    Cold start (0 chars) — no basis, embed() falls back к one-hot mean.
    """
    enc = getattr(rt, "char_encoder", None)
    if enc is None:
        return {"text_encoder": None}
    # State snapshot is substrate's visibility pull — natural moment to
    # advance the lazy SVD basis. Cost ~1.6ms amortized per recompute_interval
    # chars, runs only когда basis dirty AND past threshold.
    enc._maybe_recompute_svd()
    return {"text_encoder": {
        "total_chars": int(enc.total_chars),
        "has_basis": enc._U is not None,
        "chars_since_svd": int(enc._chars_since_svd),
        "recompute_interval": int(enc.recompute_interval),
        "output_dim": int(enc.output_dim),
        "vocab_size": int(enc.cooccur.shape[0]),
    }}


def _latest_observers(rt: "Runtime", ctx: dict) -> dict:
    """Latest values stashed by per-tick observers (capacity_forecast,
    fragility EWS, cortical_tone, input_surprise, identity). Each runs
    elsewhere и stashes its latest на Runtime; this domain just surfaces
    them so the snapshot stays a single source rather than relying on
    bolt-on appends in Runtime.state_snapshot."""
    return {
        "capacity_forecast": getattr(rt, "_capacity_forecast_latest", None),
        "fragility": getattr(rt, "_fragility_latest", None),
        "cortical_tone": getattr(rt, "_last_cortical_tone", None),
        "input_surprise": getattr(rt, "_last_input_surprise", None),
        "identity": getattr(rt, "_last_identity", None),
    }


# ── Registry ───────────────────────────────────────────────────────────


DOMAINS: list[Callable[["Runtime", dict], dict]] = [
    _kinematic,
    _named,
    _attribution,
    _bio,
    _capacity,
    _frequency,
    _precision_map,
    _radar,
    _posteriors,
    _origin_horizon,
    _events,
    _quality,
    _antenna,
    _regime,
    _subsystem_counts,
    _curiosity,
    _cortical,
    _clock,
    _autonomous_life,
    _coupling_shifts,
    _chem_motion,
    _memory_stats,
    _recent_thoughts,
    _spectral_body,
    _spectral_cortical,
    _spectrum,
    _text_encoder,
    _latest_observers,
]


def snapshot(rt: "Runtime") -> dict[str, Any]:
    """Walk DOMAINS, merge sub-dicts into one flat snapshot. UI poll
    consumer; back-compat shape preserved (flat, не nested)."""
    ctx = _build_context(rt)
    out: dict[str, Any] = {}
    for fn in DOMAINS:
        out.update(fn(rt, ctx))
    return out
