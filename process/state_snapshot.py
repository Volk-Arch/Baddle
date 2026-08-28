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

from core.phase_dynamics import distinctness, kuramoto_order_parameter
#: PLV и «circular similarity» — ОДНА величина |⟨exp(i·Δφ)⟩|; имя по месту применения
from core.phase_memory import circular_similarity as phase_locking_value
from core.projections import (
    activity_zone,
    aperture_radians,
    autonomic_tone,
    balance,
    balance_contributions,
    bio_rhythm,
    dopamine_serotonin_profile,
    named_state_binding,
    q_factor,
)
from process.capacity_policy import get_policy
from process.spectral import (
    baddle_spectrum,
    body_spectrum,
    coherence_spectrum,
    cortical_spectrum,
    human_spectrum,
    log_freq_grid,
    resonance,
)
from utils.swallow import swallowed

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
    qf = q_factor(
        rt.substrate.posteriors,
        body_phases=rt.loop.state.body,
    )
    return {
        "body": body,
        "coh_R": float(kuramoto_order_parameter(body)),
        "dist": float(distinctness(body)),
        "hrv": hrv,
        "hrv_coh": hrv_coh,
        "q_factor": qf,
        # ⊙ ДВЕ ВЕЛИЧИНЫ, И ОБЕ ВИДНЫ (08-11): `q_factor` — «сколько субстрат вообще знает»
        # (метрика, честно низкая), `q_cone` — «острее ли он СЕЙЧАС своего обычного». Рисовать
        # конус надо вторым: первый живёт в нижних 4% шкалы и не дышал ни у жука, ни у резонатора.
        "q_cone": float(rt._cone_q()) if hasattr(rt, "_cone_q") else qf,
    }


# ── Domain groups ──────────────────────────────────────────────────────


def _kinematic(rt: "Runtime", ctx: dict) -> dict:
    """Raw state vector + Kuramoto coherence + body distinctness."""
    return {
        "tick": rt.loop.tick_count,
        "ts": rt.loop.ts,
        "chem": [float(v) for v in rt.loop.state.chem],
        "aux": [float(v) for v in rt.loop.state.aux],
        "self_recognition": round(
            float(getattr(rt.loop, "_last_self_recognition", 0.0)), 4,
        ),
        "self_signature": [float(v) for v in rt.substrate.self_signature],
        "body": [float(v) for v in ctx["body"]],
        "coherence_R": ctx["coh_R"],
        "distinctness": ctx["dist"],
    }


def _named(rt: "Runtime", ctx: dict) -> dict:
    """Named-state proximities + balance + aperture. Smoothed `named_state`
    + proximities per pre-work § projection smoothing."""
    return {
        "balance": balance(rt.loop.state),
        "named_state": rt._smoothed_named_state(),
        "named_state_proximities": rt._smoothed_named_state_proximities(),
        "aperture_radians": aperture_radians(rt.loop.state),
        "q_factor": ctx["q_factor"],
        "q_cone": ctx["q_cone"],
    }


def _attribution(rt: "Runtime", _ctx: dict) -> dict:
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


def _bio(rt: "Runtime", _ctx: dict) -> dict:
    """Biological time — the substrate's living heart + breath rate (chem-modulated,
    EXPRESSED) + the autonomic симпатика↔парасимпатика lean. The avatar beats /
    breathes at these rates; the SDE/body integration stays at the regular tick
    (gotcha: tick ≠ heartbeat). See core.projections.bio_rhythm / autonomic_tone."""
    st = rt.loop.state
    return {"bio": {**bio_rhythm(st), "autonomic": autonomic_tone(st)}}


def _capacity(rt: "Runtime", _ctx: dict) -> dict:
    """Activity zone + per-contour capacity pressure. Smoothed
    `capacity_pressure` per pre-work § projection smoothing."""
    return {
        "activity_zone": activity_zone(rt.loop.state),
        "capacity_pressure": rt._smoothed_capacity_pressure(),
    }


def _posteriors(rt: "Runtime", _ctx: dict) -> dict:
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


def _events(rt: "Runtime", _ctx: dict) -> dict:
    """Recent wave events + interventions. Layer 3 stuck_observation retired
    в c.6 (subtractive paradigm makes attractor structurally hard)."""
    return {
        "recent_events": list(rt._recent_events[-15:]),
        "recent_interventions": list(rt._recent_interventions[-5:]),
    }


def _quality(rt: "Runtime", _ctx: dict) -> dict:
    """Asymmetric coupling health score + Layer 4 outcome summary."""
    return {
        "pattern_health": rt._current_pattern_health(),
        "outcome": rt._outcome_summary(),
    }


def _regime(rt: "Runtime", _ctx: dict) -> dict:
    """R-C sync_regime + capacity policy + cognition load.
    sync_regime label стays for UI (computed live от smoothed named_state);
    policy continuous (от proximities)."""
    return {
        "cognition": rt.cognition_load.snapshot(rt.loop.ts),
        "sync_regime": rt._current_sync_regime(),
        "policy": get_policy(rt.loop.state),
    }


def _subsystem_counts(rt: "Runtime", _ctx: dict) -> dict:
    """Graph / phase memory / HRV sim counts."""
    return {
        "graph_nodes": len(rt.graph.nodes),
        "phase_memory": len(rt.substrate.phase_memory),
        "hrv_sim_enabled": rt.hrv_sim.enabled,
        "hrv_buffer": len(rt.hrv_sim._rr_buffer),
    }


def _channel_speeds(rt: "Runtime") -> dict:
    """Wave SPEED per cortical channel (movement over baseline in each oscillator slot) — Igor 2026-07-17:
    split the «о чём думает» panel by СЛУХ / МЫШЛЕНИЕ / ВИЗУАЛ so you SEE what moves and WHERE. Slot = a
    range of the resonator's units (phonemic = hearing, semantic = thinking, visual = seeing)."""
    import numpy as _np
    cr = getattr(rt.substrate, "cortical_resonator", None)
    if cr is None or getattr(cr, "last_velocity", None) is None:
        return {}
    vel = _np.abs(_np.asarray(cr.last_velocity, dtype=float) - _np.asarray(cr.intrinsic_velocity, dtype=float))
    n = len(vel)

    def _ch(slots) -> float:
        try:
            s, e = int(slots[0]), min(int(slots[1]), n)
            return round(float(_np.mean(vel[s:e])), 3) if e > s else 0.0
        except Exception:
            return 0.0
    return {
        "слух": _ch(getattr(rt, "CORTICAL_PHONEMIC_SLOTS", (0, 0))),
        "мышление": _ch(getattr(rt, "CORTICAL_SEMANTIC_SLOTS", (0, 0))),
        "визуал": _ch(getattr(rt, "CORTICAL_VISUAL_SLOTS", (0, 0))),
    }


def _cortical(rt: "Runtime", _ctx: dict) -> dict:
    """N=64 cortical resonator coherence / active count / subtractive flag, plus the wave-neocortex
    (belief_core) size — how many beliefs have crystallised from lived experience (self-beliefs first)."""
    bc = getattr(rt.substrate, "belief_core", None)
    return {
        "cortical": {
            "subtractive": rt.substrate.cortical_resonator.subtractive,
            "n_units": rt.substrate.cortical_resonator.n_units,
            "coherence": rt.substrate.cortical_resonator.coherence(),
            "active_coherence": rt.substrate.cortical_resonator.active_coherence(),
            "active_units": rt.substrate.cortical_resonator.active_unit_count(),
            # wave SPEED (movement over the resting baseline) — «осело» (settled, slow) vs «движется» (thinking).
            # Igor 2026-07-17: осело = скорость упала, NOT coherence; this is what the «о чём думает» panel shows —
            # the mind moving (a thought in progress) vs a thought that dozrela.
            "speed": round(float(getattr(rt, "_coupling_smooth", 0.0)), 3),
            "moving": bool(getattr(rt, "_coupling_armed", False)),   # armed = a thought is MOVING (not yet settled)
            "channels": _channel_speeds(rt),                         # per-channel speed — слух/мышление/визуал (что движется куда)
        },
        "belief_core": {"nodes": int(bc.n_nodes) if bc is not None else 0},
        # ХОД МЫСЛЕЙ (Igor 2026-07-17) — the trail of recently SETTLED thoughts (each «придумал» ИТОГ =
        # the concepts that dozreli), newest last. The «мысли baddle» panel shows the flow, not just the
        # current one — сами мысли, их ход.
        "thoughts": list(getattr(rt, "_thought_trail", []) or [])[-6:],
    }


def _clock(rt: "Runtime", _ctx: dict) -> dict:
    """Substrate's decoded sense of time — 3 timewaves → wall-clock string."""
    return {"clock": rt.substrate.timewaves.decoded_clock()}


# Felt-duration — the INTERVAL clock, distinct from `_clock` above (the circadian
# TimeWaves = «what time is it»; biologically the SCN). Subjective duration is the
# pacemaker-accumulator (striatal-DA interval timing): «marks» accrue at a
# DA-novelty-gated rate and felt length = their count, NOT wall-clock. The marks
# ARE the episodic snapshots — the wave observer records one only on a context
# change (encoding density follows novelty), so a recent stretch denser than the
# substrate's OWN baseline mark-rate felt LONGER (eventful), sparser felt SHORTER
# («пролетело»). The ratio is unit-free (rate / rate) → honest even though the
# substrate's ts runs slower than wall-clock. Kept SEPARATE from `_clock` — two
# brain clocks, not one (как три когерентности).
def _felt_time(rt: "Runtime", _ctx: dict) -> dict:
    """Subjective duration of the recent stretch vs the substrate's own pace."""
    try:
        from core.phase_memory import _FELT_RECENT_WINDOW_TS
        mem = rt.substrate.phase_memory
        base = mem.mark_rate()                          # None when under-sampled
        if base is None:
            return {"felt_time": None}
        tss = [float(s.ts) for s in mem._snapshots]
        now = float(rt.loop.ts)
        window = min(_FELT_RECENT_WINDOW_TS, max(tss) - min(tss))
        if window <= 0:
            return {"felt_time": None}
        recent = mem.marks_between(now - window, now)
        ratio = (recent / window) / base
        label = ("пролетело" if ratio < 0.7
                 else "тянется" if ratio > 1.4 else "ровно")
        return {"felt_time": {
            "ratio": round(ratio, 2), "recent_marks": recent, "label": label,
        }}
    except Exception:
        return {"felt_time": None}


def _autonomous_life(rt: "Runtime", _ctx: dict) -> dict:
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

    Couplings surface dropped here in favour of `coupling_top_shifts`
    (emergent top-5 от substrate's actual Hopfield matrix). The hardcoded
    4-pair view was paradigm-misleading — substrate has 8×8 matrix; UI
    should follow что Hebbian actually learned, не curated subset.
    (Igor 2026-05-28 — final emergent surface fix.)"""
    return {
        "autonomous_life": {
            "energy": round(float(rt.substrate.energy), 4),
            "valence": round(float(rt.substrate.valence), 4),
            "negative_rpe_streak": int(rt.substrate.negative_rpe_streak),
            "profile": dopamine_serotonin_profile(rt.loop.state),
        },
    }


# ── Metrics audit B — UI-helpful projections (2026-05-20) ───────────────


def _coupling_shifts(rt: "Runtime", _ctx: dict) -> dict:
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


def _chem_motion(rt: "Runtime", _ctx: dict) -> dict:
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


def _recent_thoughts(rt: "Runtime", _ctx: dict) -> dict:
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


def _spectral_body(rt: "Runtime", _ctx: dict) -> dict:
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


def _spectral_coherence(rt: "Runtime", _ctx: dict) -> dict:
    """Temporal FFT over the body-coherence series — the substrate's emergent «processing
    rhythm» (peak Hz + bands). Coherence = Kuramoto order parameter of the body oscillators
    per buffered tick; reuses `_body_buffer` (no new state). Cold / short buffer → zeros.
    The emergent analog of the thalamic active-processing gamma (see how-baddle-works §1)."""
    import numpy as np
    from core.phase_dynamics import kuramoto_order_parameter
    buf = list(getattr(rt, "_body_buffer", []) or [])
    if len(buf) < 2:
        return {"spectral_coherence": {"VLF": 0.0, "LF": 0.0, "HF": 0.0, "peak": 0.0}}
    arr = np.asarray(buf, dtype=float)
    coh = np.array([kuramoto_order_parameter(row) for row in arr], dtype=float)
    return {"spectral_coherence": coherence_spectrum(coh)}


def _spectral_cortical(rt: "Runtime", _ctx: dict) -> dict:
    """Spatial FFT over N=64 cortical phase ring — peak spatial frequency
    + top-3 powers + uniformity. Captures «what's the wavelength of the
    current cortical pattern». Workstream b lens."""
    phases = rt.substrate.cortical_resonator.phases
    return {"spectral_cortical": cortical_spectrum(phases)}


def _spectrum(rt: "Runtime", _ctx: dict) -> dict:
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


def _text_encoder(rt: "Runtime", _ctx: dict) -> dict:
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


def _prediction_loop(rt: "Runtime", _ctx: dict) -> dict:
    """Substrate's prediction surface — hub amplitude (derived) + last hub trigger.

    Surface for the «Substrate predicts» UI panel — external prediction errors
    (dialog response, task outcome) bump NE; the hub-волна ignites; the old
    coherence cluster dissolves. (NE itself reads off the Chem-axes panel.)
    """
    from core.locus_coeruleus import FORCING_NE_THRESHOLD

    lc = rt.substrate.locus_coeruleus
    chem = rt.loop.state.chem
    hub_amp = float(lc.amplitude(chem))
    hub_active = hub_amp >= FORCING_NE_THRESHOLD

    return {
        "prediction_loop": {
            "hub_amplitude": round(hub_amp, 3),
            "hub_active": hub_active,
            "last_trigger": lc.last_trigger,
        },
    }


def _latest_observers(rt: "Runtime", _ctx: dict) -> dict:
    """Latest values stashed by per-tick observers (capacity_forecast,
    fragility EWS, input_surprise, identity). Each runs
    elsewhere и stashes its latest на Runtime; this domain just surfaces
    them so the snapshot stays a single source rather than relying on
    bolt-on appends in Runtime.state_snapshot."""
    return {
        "capacity_forecast": getattr(rt, "_capacity_forecast_latest", None),
        "fragility": getattr(rt, "_fragility_latest", None),
        "input_surprise": getattr(rt, "_last_input_surprise", None),
        "identity": getattr(rt, "_last_identity", None),
    }


def _consciousness_stream(rt: "Runtime", ctx: dict) -> dict:
    """Stream of consciousness — the DMN's autonomous wander, READ OFF the running
    spontaneous-recall flow (`process/spontaneous`, already firing at rest on lived
    memory). `intensity` = how often a memory resonates sharply enough to surface;
    `focus` = how sharp (mean z-score — a crisp recall stands far out of the rest).
    Pure readout of the already-flowing wander, no new mechanism. EMERGENT: silent on
    a cold substrate (nothing to wander toward), flows once lived — the thalamic
    active-processing gamma analog (how-baddle-works §1), a PROCESS not a chem level
    (the marker EMERGES, never a set band — Igor 2026-06-12). NE arousal is a
    downstream consequence of this wander, not its cause.

    TWO LAYERS (Igor 2026-06-12): the wander is the PROCESS (does consciousness flow
    now), `clarity` is the CONDITION (can the substrate hold it). clarity =
    coherence_R × distinctness — IIT's integration × differentiation: it collapses
    toward 0 in BOTH pathologies the §4 frame names — distinctness→0 (hypersync /
    seizure, probed: wander chokes 100%→3%) and coherence→0 (chaos / coma). The full
    «is it conscious» reads as process-over-condition: a flowing wander on a coherent-
    yet-distinct substrate. clarity is computed even when the stream is silent (the
    substrate can be lucid-but-quiet)."""
    import time as _t

    import numpy as np
    now = _t.time()
    coh = float(ctx.get("coh_R", 0.0))
    dist = float(ctx.get("dist", 0.0))
    clarity = round(coh * dist, 3)   # IIT clarity condition — see docstring
    # FORM (second-order) — meta over the R-TRAJECTORY: is the thinking rhythmic,
    # looping, or formless? `clarity` is the instant; this is the shape over time
    # (the meta layer — a coherence over the coherence). Observable state, NOT
    # narrated into the prompt (prompt-hygiene: state colours via sampling optics).
    # FORM + delayed self-distance — ONE source (rt._thinking_form), shared with the
    # recall form-tag (llm_gateway) so the form shown in the reply IS the form observed.
    form = rt._thinking_form()
    window = 45.0  # real seconds (dt-fix made ts wall-clock)
    events = getattr(rt, "_emitted_events", None) or []
    spont = [e for e in events
             if e.get("kind") == "spontaneous"
             and (now - float(e.get("ts", 0.0))) <= window]
    if not spont:
        return {"consciousness": {
            "intensity": 0.0, "focus": 0.0, "clarity": clarity,
            "form": form["label"], "form_regularity": form["regularity"],
            "stuck": form["stuck"], "shift": form.get("shift", 0.0),
            "attention": rt.current_focus(),
            "active": False, "n": 0}}
    # A spontaneous recall can fire at most ~every 2s (the 10-tick check) → ≈22 per
    # 45s window at full flow. Rate normalised against that cadence → ~[0,1].
    rate = len(spont) / (window / 2.0)
    zs = [float(e["z"]) for e in spont if e.get("z") is not None]
    focus = float(np.mean(zs)) if zs else 0.0
    last_ts = max(float(e.get("ts", 0.0)) for e in spont)
    return {"consciousness": {
        "intensity": round(min(1.0, rate), 3),
        "focus": round(focus, 2),
        "clarity": clarity,
        "form": form["label"], "form_regularity": form["regularity"],
        "stuck": form["stuck"], "shift": form.get("shift", 0.0),
        "attention": rt.current_focus(),
        "active": bool((now - last_ts) <= 6.0),
        "n": len(spont),
    }}


def _inner_voice(rt: "Runtime", _ctx: dict) -> dict:
    """The latest inner-monologue line (`process/inner_voice`) — the substrate's stream of
    self-talk про current_focus, for the окошко. Reads the last `inner_voice` event; the
    focus gates WHAT it's about. None when none has surfaced (cold / mid-dialogue)."""
    events = getattr(rt, "_emitted_events", None) or []
    for e in reversed(events):
        if e.get("kind") == "inner_voice":
            return {"inner_voice": {
                "text": str(e.get("text", "")),
                "focus": str(e.get("focus", "")),
                "ts": float(e.get("ts", 0.0)),
            }}
    return {"inner_voice": None}


# ── Registry ───────────────────────────────────────────────────────────


def _maturation(rt: "Runtime", _ctx: dict) -> dict:
    """«Вес смещается к S1» — the one curve, read across every modality that has a teacher.

    Each sense started out carried by an external instrument and is supposed to outgrow it. Those
    curves existed separately and nowhere together, so nobody could see the actual claim of this
    project happening (or failing to): the substrate taking over from its teachers.

      · hearing — the share of turns still handed to vosk, and the vocabulary it hears by itself.
      · reading / semantics / shapes — the eye's teacher-decay weights (1 = leaning on being told,
        → 0 as it recognises on its own).
      · dialogue — how much of what gets SAID traces back to the substrate's own recall rather than
        being filled in by the language organ (process/s1_weight). Not a gate — the organ always
        speaks — but the honest reading of «weight to S1».

    Read-only: every number here is produced by the organ that owns it. Nothing is computed twice."""
    vs = getattr(rt, "_video_stream", None)
    hearing = getattr(rt, "_hearing", None)
    out: dict = {}
    if hearing is not None:
        try:
            m = hearing.maturity()
            out["hearing"] = {
                "vocabulary": m["vocabulary"],
                "teacher_share": m["teacher_share"],   # vosk's share — falls as words ground
                "own_calls": m["own_calls"],
                "teacher_calls": m["teacher_calls"],
            }
        except Exception:
            swallowed()
    if vs is not None:
        out["vision"] = {
            "read_teacher_w": round(float(getattr(vs, "_read_teacher_w", 1.0)), 3),
            "sem_teacher_w": round(float(getattr(vs, "_sem_teacher_w", 1.0)), 3),
            "shape_teacher_w": round(float(getattr(vs, "_shape_teacher_w", 1.0)), 3),
            "letters": len(getattr(vs, "_letter_concepts", None).concepts())
            if getattr(vs, "_letter_concepts", None) else 0,
            "forms": len(getattr(vs, "_object_forms", {}) or {}),
        }
    s1 = getattr(rt, "_last_s1_weight", None)
    if s1:
        out["dialogue"] = s1
    return {"maturation": out} if out else {"maturation": None}


def _relay(rt: "Runtime", _ctx: dict) -> dict:
    """The sensory relay — what the thalamic gate passes to the cortex right now: the arousal TONE
    (wake — circadian ∨ arousal; low = drowsing toward burst) and per-channel ATTENTION (a routine
    channel dims toward half, a surprising one stays sharp). This is «на чём внимание» at the INPUT,
    beside consciousness's «на чём внимание» at the concept level (current_focus)."""
    att = getattr(rt, "_relay_attention", {}) or {}
    return {"relay": {
        "wake": round(float(getattr(rt, "_relay_wake", 1.0)), 3),
        "visual": round(float(att.get("visual", 1.0)), 3),
        "phonemic": round(float(att.get("phonemic", 1.0)), 3),
        "saccading": bool(getattr(rt, "_saccading", False)),
    }}


DOMAINS: list[Callable[["Runtime", dict], dict]] = [
    _relay,
    _kinematic,
    _named,
    _attribution,
    _bio,
    _capacity,
    _posteriors,
    _events,
    _quality,
    _regime,
    _subsystem_counts,
    _cortical,
    _clock,
    _felt_time,
    _autonomous_life,
    _coupling_shifts,
    _chem_motion,
    _recent_thoughts,
    _spectral_body,
    _spectral_coherence,
    _spectral_cortical,
    _spectrum,
    _text_encoder,
    _prediction_loop,
    _latest_observers,
    _consciousness_stream,
    _inner_voice,
    _maturation,
]


def snapshot(rt: "Runtime") -> dict[str, Any]:
    """Walk DOMAINS, merge sub-dicts into one flat snapshot. UI poll
    consumer; back-compat shape preserved (flat, не nested)."""
    ctx = _build_context(rt)
    out: dict[str, Any] = {}
    for fn in DOMAINS:
        out.update(fn(rt, ctx))
    return out
