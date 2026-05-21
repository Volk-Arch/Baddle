"""Smoke / integration tests — substrate alive verification.

After 2026-05-16 mass-prune (1308 tests → ~30): per Igor «можно немного
данных дать и проверить всё». This file IS the «всё». Granular unit
tests deleted (paradigm rewrite ahead — most embedded additive
assumptions). Math-primitive safety lives в test_suppression_posterior.py
(c.2 new primitive — fresh paradigm-pure tests).

Philosophy: live UI poll + preview server + state_snapshot inspection
substitutes для most unit-test coverage. Specific tests re-add only
when a real-encountered bug needs regression guard.
"""

from __future__ import annotations

import math

import numpy as np
import pytest


# ── Module structure smoke ─────────────────────────────────────────────


def test_core_imports():
    """All core math primitives import cleanly — typo/syntax guard."""
    from core import (
        couplings, diffusion_dynamics, phase_dynamics, phase_memory,
        posteriors, projections, soul, state_vector, suppression_posterior,
    )
    assert all([
        couplings, diffusion_dynamics, phase_dynamics, phase_memory,
        posteriors, projections, soul, state_vector, suppression_posterior,
    ])


def test_runtime_imports():
    """Runtime constructs without crashing."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt.substrate is not None
    assert rt.graph is not None
    assert rt.loop is not None


# ── Substrate alive под ticks ──────────────────────────────────────────


def test_substrate_evolves_over_ticks():
    """Cold boot → tick 100 → state vector evolves, no NaN, snapshot shape."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    initial_chem = rt.loop.state.chem.copy()
    rt.tick(100)
    # State changed (Langevin under bias moves things)
    assert not np.allclose(rt.loop.state.chem, initial_chem)
    # No NaN anywhere в state
    assert np.all(np.isfinite(rt.loop.state.chem))
    assert np.all(np.isfinite(rt.loop.state.aux))
    assert np.all(np.isfinite(rt.loop.state.body))
    # State snapshot has expected top-level keys
    snap = rt.state_snapshot()
    for key in (
        "chem", "aux", "body", "named_state", "sync_regime",
        "capacity_pressure", "frequency_regime", "dominant_loop",
        "q_factor", "horizon_state", "cortical", "clock",
        "spectral_body", "spectral_cortical", "hrv_bands",
        "posteriors", "tick", "ts",
    ):
        assert key in snap, f"missing snapshot key: {key}"


def test_hrv_sim_feeds_bands():
    """HRV simulator on → ticks → RR buffer populates → bands compute.

    Posteriors NOT auto-updated по passive HRV — companion paradigm
    feeds posteriors only от direct user feedback / goals (chat_feedback
    + goals call .absorb explicitly). Sensor pipeline available via
    explicit `update_posteriors_from_reading` invocation, не tick hook.
    """
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.hrv_sim.start(rt.loop.ts)
    rt.tick(200)
    snap = rt.state_snapshot()
    # HRV buffer populated
    assert snap["hrv_buffer"] > 0
    # At least one HRV band computed (synth's breath @ 0.25 Hz)
    bands = snap["hrv_bands"]
    assert any(bands[k] is not None for k in ("lf", "hf", "vlf"))


def test_task_complete_absorbs_category_calibration():
    """End-to-end: Runtime.complete_task feeds CategoryCalibration с
    estimation ratio (Welford) + contour distribution (EMA) + overrun rate.

    Pre-fills `accumulated_seconds` (45 min) and zeros `last_start_ts` to
    avoid wall-clock dependent close_segment math — directly stages а task
    that «took 45 min vs 30 estimated» = 1.5× ratio.
    """
    from api.runtime import Runtime
    from process.tasks import add_task

    rt = Runtime(auto_load=False)
    tid = add_task(
        rt.graph, "code review", category="work",
        base_minutes=30,
        v=0.6, u=0.3, interest=0.4,
        contours={"phys": 0.1, "affect": 0.2, "cogload": 0.7},
    )
    node = rt.graph.get_node(tid)
    # Stage actual = 45 min (1.5× over 30 min estimate).
    node.extras["accumulated_seconds"] = 45.0 * 60.0
    node.extras["last_start_ts"] = None

    assert rt.complete_task(tid)

    cal = rt.category_calibration
    # Estimation ratio absorbed (Welford count = 1, mean_ratio ≈ 1.5).
    stats = cal.estimation_ratio_stats("work")
    assert stats is not None and stats["count"] == 1
    assert stats["mean_ratio"] == pytest.approx(1.5, abs=1e-3)
    # Contour distribution absorbed (cogload dominant per cost vector).
    dist = cal.contour_distribution("work")
    assert dist["cogload"] > dist["phys"]
    assert dist["cogload"] > dist["affect"]
    # Overrun rate climbed от 0 (ratio 1.5 ≥ OVERRUN_RATIO 1.2 → True).
    # Bucket = result of state_bucket on cold-start pressure (≈green).
    assert any(rate > 0.0 for rate in cal.overrun.values())


def test_calibration_surfaces_in_capacity_check_and_suggest():
    """Once а category has calibration data, both
    task_capacity_check_for_task AND suggest_task_power read от it."""
    from api.runtime import Runtime
    from process.tasks import add_task

    rt = Runtime(auto_load=False)
    # Train: 3 completed «work» tasks с 1.5× over.
    for i in range(3):
        tid = add_task(
            rt.graph, f"prior{i}", category="work",
            base_minutes=20,
            v=0.5, u=0.3, interest=0.4,
            contours={"phys": 0.05, "affect": 0.15, "cogload": 0.80},
        )
        node = rt.graph.get_node(tid)
        node.extras["accumulated_seconds"] = 30 * 60  # 30 min vs 20
        node.extras["last_start_ts"] = None
        rt.complete_task(tid)

    # New task с same cat → capacity check surfaces ratio.
    new_tid = add_task(
        rt.graph, "next work", category="work",
        base_minutes=20,
        v=0.5, u=0.3, interest=0.4,
        contours={"phys": 0.05, "affect": 0.15, "cogload": 0.80},
    )
    cap = rt.task_capacity_check_for_task(new_tid)
    assert cap["category_ratio_mean"] == pytest.approx(1.5, abs=1e-2)
    assert cap["effective_minutes"] is not None
    # Effective > base — ratio inflates.
    assert cap["effective_minutes"] >= 20

    # suggest_task_power returns calibrated contours + ratio hint.
    sug = rt.suggest_task_power("further code review", category="work")
    assert sug["estimation_ratio_count"] == 3
    assert sug["estimation_ratio_mean"] == pytest.approx(1.5, abs=1e-2)
    # contours absorbed cogload-heavy distribution.
    assert sug["contours"]["cogload"] > sug["contours"]["phys"]


def test_task_rpe_binding_drives_anti_attractor_on_abandon():
    """Multi-source RPE (Chunk 6) — task abandon → strong negative RPE →
    posterior absorbs current chem state per axis (anti-attractor)."""
    from api.runtime import Runtime
    from core.state_vector import CHEM_AXES
    from process.tasks import add_task

    rt = Runtime(auto_load=False)
    # Snapshot pre-abandon kernel counts.
    pre_counts = {
        axis: rt.substrate.posteriors[axis].kernel_count
        for axis in CHEM_AXES if axis in rt.substrate.posteriors
    }
    tid = add_task(rt.graph, "frustrating task", category="work")
    pre_streak = rt.substrate.negative_rpe_streak
    assert rt.abandon_task(tid, reason="too hard")
    # Abandon actual=0.0, expected_success default 0.7 → rpe = -0.7,
    # well past -0.05 threshold → posteriors absorbed на каждой оси.
    for axis, pre in pre_counts.items():
        post = rt.substrate.posteriors[axis].kernel_count
        assert post >= pre, f"axis {axis} expected absorb"
    # negative_rpe_streak incremented.
    assert rt.substrate.negative_rpe_streak == pre_streak + 1


def test_task_rpe_clean_complete_resets_streak():
    """Positive RPE after а complete → streak resets."""
    from api.runtime import Runtime
    from process.tasks import add_task

    rt = Runtime(auto_load=False)
    rt.substrate.negative_rpe_streak = 2  # simulate prior frustration
    tid = add_task(rt.graph, "easy win")
    # complete с no deadline → actual=1.0, expected=0.3 → rpe=+0.7 > +0.05.
    # expected_success рукой — add_task doesn't accept that kwarg yet
    # (Chunk 6 future enhancement к surface в add_task signature).
    rt.graph.get_node(tid).extras["expected_success"] = 0.3
    rt.complete_task(tid)
    assert rt.substrate.negative_rpe_streak == 0


def test_4f_attribution_under_stress():
    """Substrate under stress + abandon → 4F flight tagged в action_log +
    valence anti-attractor absorb fires. Under FLOW → no attribution."""
    from api.runtime import Runtime
    from process.tasks import add_task

    rt = Runtime(auto_load=False)
    # Force overload signature — heavy named_state proximity к burnout.
    rt._named_state_prox_ema = {"burnout": 0.6, "overload": 0.1, "flow": 0.05}
    rt._last_sync_regime = "PROTECT"
    pre_count = len(rt.action_log)
    tid = add_task(rt.graph, "хочу бросить", category="work")
    label = rt._attribute_4f("abandon", tid)
    assert label == "flight"
    # action_log entry tagged.
    assert len(rt.action_log) == pre_count + 1
    assert rt.action_log.recent(1)[0].action == "4f_flight"

    # Now reset к calm state — no attribution.
    rt._named_state_prox_ema = {"flow": 0.7, "overload": 0.0, "burnout": 0.0}
    rt._last_sync_regime = "FLOW"
    tid2 = add_task(rt.graph, "calm task")
    assert rt._attribute_4f("abandon", tid2) is None


def test_posteriors_absorb_via_direct_observation():
    """SuppressionPosterior absorbs through `.absorb(value)` — companion
    paradigm direct-feedback path (chat_feedback + goals)."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    valence_p = rt.substrate.posteriors["valence"]
    assert valence_p.evidence_count == 0
    valence_p.absorb(0.7)
    valence_p.absorb(0.7)
    assert valence_p.evidence_count == 2
    # Strengthened nearest kernel — single seed kernel still
    # (within merge tolerance of 0.5 prior centre).
    assert valence_p.kernel_count >= 1


def test_chat_wave_walk_smoke():
    """User chat → wave_walk path → returns sensibly. Без LM Studio
    (LLM не active) — pure wave path."""
    from api.runtime import Runtime
    from process.chat import wave_walk
    rt = Runtime(auto_load=False)
    # Seed memory с a few observations через ticks
    rt.tick(20)
    # wave_walk on cold memory should not crash even если empty
    chain = wave_walk(rt, "hello world")
    assert isinstance(chain, list)


def test_persistence_round_trip(tmp_path):
    """Substrate.save → reload → structural fields preserved, operating
    state re-init (paradigm «substrate re-settles в landscape»)."""
    from api.runtime import Runtime
    from core.soul import Substrate
    rt = Runtime(auto_load=False)
    rt.tick(50)
    # Mutate something learnable
    rt.substrate.couplings.w[0, 1] = 0.42
    rt.substrate.couplings.w[1, 0] = 0.42

    path = tmp_path / "soul.json"
    rt.substrate.save(path)
    loaded = Substrate.load(path)
    # Structural preserved
    np.testing.assert_allclose(
        loaded.couplings.w, rt.substrate.couplings.w, atol=1e-9,
    )
    # Operating state re-init (per ef3f967 paradigm fix)
    assert loaded.wave_observer._consecutive_focus == 0
    assert loaded.wave_observer._coh_history == []


# ── Subtractive paradigm sanity (c.2 SuppressionPosterior wired) ───────


def test_posteriors_are_suppression_kernel_banks():
    """After c.2-c.3: substrate posteriors are SuppressionPosterior, не
    BaddleAxisPosterior. Cold-start = empty kernel bank (max-entropy);
    `.mean` falls back к `_prior_centre` reference, `.variance` к
    `_prior_width²`."""
    from api.runtime import Runtime
    from core.suppression_posterior import SuppressionPosterior
    rt = Runtime(auto_load=False)
    for name in ("gain", "hyst", "aperture", "plasticity", "damping",
                 "valence", "agency", "burnout"):
        p = rt.substrate.posteriors[name]
        assert isinstance(p, SuppressionPosterior)
        # Cold-start empty bank — max-entropy default per c.3 paradigm fix
        assert p.kernel_count == 0
        # `.mean` falls back к prior centre reference (axis prior mean)
        assert 0.0 <= p.mean <= 1.0
        assert p.variance >= 0.0


def test_cortical_resonator_subtractive_default():
    """Substrate cortical layer uses subtractive paradigm by default
    (first piece of diffusion paradigm shipped, per ef3f967)."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt.substrate.cortical_resonator.subtractive is True
    # baseline activation = high-entropy (uniform [0.85, 1.0])
    baseline = rt.substrate.cortical_resonator.baseline_activation
    assert np.all(baseline >= 0.85)
    assert np.all(baseline <= 1.0)


# ── Pure-math primitives (silent-failure guards) ───────────────────────


def test_kuramoto_order_parameter_aligned_returns_one():
    """Math primitive — aligned phases produce R=1. Silent corruption
    of phase math would break wave detection."""
    from core.phase_dynamics import kuramoto_order_parameter
    phases = np.full(8, math.pi / 3)
    assert math.isclose(kuramoto_order_parameter(phases), 1.0, abs_tol=1e-9)


def test_kuramoto_order_parameter_scattered_returns_near_zero():
    n = 12
    phases = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = kuramoto_R(phases)
    assert r < 0.1


def kuramoto_R(phases):
    """Inline reference for the test above (avoids circular import)."""
    from core.phase_dynamics import kuramoto_order_parameter
    return kuramoto_order_parameter(phases)


def test_denoising_step_preserves_finiteness():
    """Math primitive — denoising step doesn't introduce NaN under
    reasonable inputs (workstream c.3 substrate paradigm sanity)."""
    from core.diffusion_dynamics import denoising_step
    from core.posteriors import make_default_posteriors
    from core.state_vector import StateVector
    rng = np.random.default_rng(seed=42)
    posteriors = make_default_posteriors()
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.zeros(3),
        body=np.zeros(3),
    )
    for _ in range(500):
        state = denoising_step(state, posteriors, dt=0.05, sigma=0.02, rng=rng)
    assert np.all(np.isfinite(state.chem))
    assert np.all(np.isfinite(state.aux))
    assert np.all(np.isfinite(state.body))


def test_denoising_relaxes_to_baseline_under_no_inhibition():
    """Paradigm sanity — empty posteriors → chem relaxes к max-entropy
    baseline (0.5). Direct consequence of subtractive frame: substrate's
    «free» state = uniform когда no inhibition pressure arrives."""
    from core.diffusion_dynamics import denoising_step
    from core.state_vector import StateVector
    rng = np.random.default_rng(seed=0)
    state = StateVector(
        chem=np.array([0.8, 0.2, 0.9, 0.1, 0.7]),  # far from baseline 0.5
        aux=np.zeros(3),
        body=np.zeros(3),
    )
    for _ in range(300):
        state = denoising_step(state, posteriors=None, gamma=0.5, dt=0.05,
                               sigma=0.0, rng=rng)
    # After many ticks, chem should be near 0.5 (denoise convergence).
    assert np.all(np.abs(state.chem - 0.5) < 0.05)


def test_energy_layer2_5_tasks_no_burnout():
    """Layer 2 invariant — substrate не выгорает от 5 задач (Igor's anchor).

    1 task = до 50 LLM calls (cognitive_engine.hybrid_think convergence
    «пока не сойдётся»). 5 tasks at ceiling ≈ 250 depletions → energy
    ≈ 0.75 (tired но functional). 20 tasks at ceiling drains к burnout.
    """
    from core.diffusion_dynamics import ENERGY_COST_LLM_CALL
    from core.soul import Substrate
    sub = Substrate.fresh(seed=0)
    for _ in range(250):  # 5 tasks × 50 LLM calls (ceiling)
        sub.energy = max(0.0, sub.energy - ENERGY_COST_LLM_CALL)
    assert 0.6 < sub.energy < 0.85, (
        f"5 tasks at ceiling — tired не burnout; got {sub.energy}"
    )

    # 20 tasks at ceiling (~1000 LLM calls) → burnout corridor
    sub2 = Substrate.fresh(seed=0)
    for _ in range(1000):
        sub2.energy = max(0.0, sub2.energy - ENERGY_COST_LLM_CALL)
    assert sub2.energy < 0.2, f"expected burnout corridor, got {sub2.energy}"


def test_valence_layer3_ar1_drifts_to_bias():
    """Layer 3 invariant — valence AR(1) drifts toward positive bias.

    Math primitive guard: with noise off, deterministic AR(1) converges
    к μ exponentially (rate 1/τ). After 5τ ticks should be within ~1%.
    Stochastic check would need huge N (effective sample = N/τ); kept
    out of the unit suite — live UI shows real valence drift.
    """
    from core.diffusion_dynamics import (
        VALENCE_BIAS, VALENCE_TAU_TICKS, step_valence,
    )
    rng = np.random.default_rng(seed=0)
    v = 0.0
    for _ in range(int(5 * VALENCE_TAU_TICKS)):
        v = step_valence(v, rng=rng, noise_per_tick=0.0)
    # 5τ → 1 - e^-5 ≈ 0.993 of the way к μ
    assert abs(v - VALENCE_BIAS) < 0.01, (
        f"deterministic AR(1) should converge к bias; got {v}"
    )


def test_autonomous_baseline_composes_three_layers():
    """Paradigm sanity — autonomous_baseline = circadian + energy + valence
    offsets. High energy / positive valence biases gain UP from circadian
    baseline; low energy / negative valence biases gain DOWN."""
    from core.diffusion_dynamics import (
        autonomous_baseline, circadian_modulated_baseline,
    )
    # Noon (circadian_phase = π → 12:00 in code's mapping)
    phase = math.pi
    pure = circadian_modulated_baseline(phase)
    high = autonomous_baseline(phase, energy=1.0, valence=0.5)
    low = autonomous_baseline(phase, energy=0.0, valence=-0.5)
    # Gain (axis 0) should be higher under high energy / positive valence
    assert high[0] > pure[0], f"high baseline gain {high[0]} should exceed pure {pure[0]}"
    assert low[0] < pure[0], f"low baseline gain {low[0]} should be below pure {pure[0]}"
    # Damping (axis 4) inverted — low energy → more damping (rest)
    assert low[4] > high[4]


def test_natural_rhythms_ultradian_aperture_peak():
    """Ultradian baseline: BRAC cycle top (phase=0, cos=1) → aperture
    raised; trough (phase=π, cos=-1) → aperture lowered. Plasticity
    follows weakly. Other axes untouched."""
    from core.diffusion_dynamics import (
        ULTRADIAN_BASELINE_AMPLITUDE, ultradian_modulated_baseline,
    )
    top = ultradian_modulated_baseline(0.0)
    trough = ultradian_modulated_baseline(math.pi)
    # Aperture (axis 2) peaks at top, troughs at bottom
    assert math.isclose(top[2], ULTRADIAN_BASELINE_AMPLITUDE, abs_tol=1e-9)
    assert math.isclose(trough[2], -ULTRADIAN_BASELINE_AMPLITUDE, abs_tol=1e-9)
    # Plasticity (axis 3) follows aperture with half weight
    assert top[3] > 0 and trough[3] < 0
    assert abs(top[3]) < abs(top[2])  # half-weight
    # Other axes (gain / hyst / damping) untouched
    assert top[0] == 0.0 and top[1] == 0.0 and top[4] == 0.0


def test_natural_rhythms_infradian_midweek_peak():
    """Infradian baseline: peak at Wed noon (φ ≈ 2.244), trough at Sun
    midnight (φ ≈ 5.385). Sat afternoon AND Sun BOTH clearly в trough
    (Igor's «выходные = все циклы падают» anchor — pure π-offset peaked
    Thu midnight and left Saturday neutral). Damping inverts (weekend
    rest cycle ↑damping)."""
    import numpy as _np
    from core.diffusion_dynamics import (
        INFRADIAN_BASELINE_AMPLITUDE, INFRADIAN_PEAK_PHASE,
        infradian_modulated_baseline,
    )
    peak = infradian_modulated_baseline(INFRADIAN_PEAK_PHASE)
    trough = infradian_modulated_baseline(INFRADIAN_PEAK_PHASE + math.pi)
    # Gain (axis 0) peaks at peak_phase, opposite at +π
    assert math.isclose(peak[0], INFRADIAN_BASELINE_AMPLITUDE, abs_tol=1e-9)
    assert math.isclose(trough[0], -INFRADIAN_BASELINE_AMPLITUDE, abs_tol=1e-9)
    # Damping (axis 4) inverts — trough gets MORE damping
    assert trough[4] > peak[4]
    # Weekend window — Sat afternoon AND Sun noon both clearly negative
    # gain. Wed-Thu solidly up. Mon early morning clearly negative.
    # (Friday slides into negative от afternoon onwards under а Wed-peak
    # cosine — Friday culturally «high energy» is anticipatory valence,
    # not drive; substrate's biological drive does dip by then.)
    sat_afternoon = (5.0 / 7.0) * 2 * math.pi
    sat_eve = ((5 + 0.75) / 7.0) * 2 * math.pi
    sun_noon = ((6 + 0.5) / 7.0) * 2 * math.pi
    thu_noon = (3.5 / 7.0) * 2 * math.pi
    assert infradian_modulated_baseline(sat_afternoon)[0] < 0
    assert infradian_modulated_baseline(sat_eve)[0] < -0.03  # deeply down
    assert infradian_modulated_baseline(sun_noon)[0] < -0.04  # near deepest
    assert infradian_modulated_baseline(thu_noon)[0] > 0      # Thursday still up
    # Other axes untouched
    assert peak[1] == 0.0 and peak[2] == 0.0 and peak[3] == 0.0


def test_denoising_avoids_suppression_kernel():
    """Paradigm sanity — kernel at chem-axis position repels state away
    (anti-attractor by structure). Per docs/fep-subtractive-derivation.md
    § 2.2 (q ∝ exp(-i)) and § 4.2 (anti-attractor structural).

    Uses saturated kernel (weight=1.0, structural max) с default width.
    No magic gain knob — math runs unscaled."""
    from core.diffusion_dynamics import denoising_step
    from core.state_vector import CHEM_AXES, StateVector
    from core.suppression_posterior import SuppressionPosterior
    rng = np.random.default_rng(seed=11)
    # Plant saturated kernel at chem[0] = 0.6 (gain axis); state starts at 0.5.
    posteriors = {
        CHEM_AXES[0]: SuppressionPosterior(
            kernel_centres=np.array([0.6]),
            kernel_weights=np.array([1.0]),  # saturated
            kernel_width=0.4,                # default width
            axis_name=CHEM_AXES[0],
        ),
    }
    state = StateVector(
        chem=np.array([0.5, 0.5, 0.5, 0.5, 0.5]),
        aux=np.zeros(3),
        body=np.zeros(3),
    )
    initial_dist = abs(state.chem[0] - 0.6)
    for _ in range(40):
        state = denoising_step(state, posteriors, gamma=0.5, dt=0.05,
                               sigma=0.0, rng=rng)
    final_dist = abs(state.chem[0] - 0.6)
    assert final_dist > initial_dist + 0.05, (
        f"expected state.chem[0] to drift away from 0.6; "
        f"initial_dist={initial_dist:.3f} final_dist={final_dist:.3f}"
    )
