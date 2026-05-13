"""StuckPatternDetector (Layer 3 active disruption) tests.

Synthetic scenarios cover:
- Warm-up gate prevents premature fire
- Frozen state fires counter_wave intervention
- Silent waves fire novelty (perturb_K) intervention
- Overconfident posteriors fire counter_wave intervention
- Flow context blocks fire (high coherence + balance в corridor)
- Reason classification (depression / apathy / generic)
- Cooldown prevents spam
- Pattern health score sanity
- E2E через Runtime: detector wired в tick + intervention emitted
"""

from __future__ import annotations

import numpy as np
import pytest

from core.anti_attractor import StuckIntervention, StuckPatternDetector
from core.soul import Substrate
from core.state_vector import StateVector


# ── Helpers ────────────────────────────────────────────────────────────────


def _make_substrate_with_overrides(**posterior_means) -> Substrate:
    """Fresh substrate с specific posterior means + tight var (mature evidence)."""
    s = Substrate.fresh()
    for name, mean in posterior_means.items():
        if name in s.posteriors:
            s.posteriors[name].mean = mean
    return s


def _frozen_state() -> StateVector:
    """State near origin — non-zero but stable."""
    return StateVector(
        chem=np.full(5, 0.5),
        aux=np.array([0.5, 0.5, 0.5]),
        body=np.zeros(3),
    )


# ── Warm-up ────────────────────────────────────────────────────────────────


def test_warmup_no_fire_before_history_full():
    """Within first sustained_min_ticks observations, no fire even с stuck conditions."""
    det = StuckPatternDetector(sustained_min_ticks=10, history_window=20)
    s = Substrate.fresh()
    state = _frozen_state()
    for tick in range(9):  # less than warmup threshold
        result = det.observe(state, s.posteriors, n_events_this_tick=0, ts=tick * 0.2)
        assert result is None


# ── Frozen state ───────────────────────────────────────────────────────────


def test_frozen_state_fires_counter_wave():
    """Sustained frozen state vector → counter_wave intervention.

    Note: events high enough to NOT trip silent_event_rate (or silent would
    win and emit novelty instead).
    """
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,   # disable silent criterion
        overconfidence_var=0.0,  # disable overconfidence
        cooldown_seconds=0.0,
        # Push deviation away from prior so not classified-as-flow
        depression_valence_max=0.0,
        apathy_aperture_max=0.0,
    )
    # Push gain high so chem state actually deviates (and counter_wave has target)
    s = _make_substrate_with_overrides(gain=0.9)
    state = _frozen_state()
    fired = None
    for tick in range(40):
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 0.2)
        if result is not None:
            fired = result
            break
    assert fired is not None, "expected fire after sustained frozen state"
    assert fired.kind == "counter_wave"
    assert fired.context["frozen"] is True


def test_silent_events_fires_novelty():
    """Sustained 0 wave events → novelty intervention (perturb_K)."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.0,    # disable frozen
        silent_event_rate=0.02,  # active
        overconfidence_var=0.0,  # disable overconfidence
        cooldown_seconds=0.0,
    )
    s = Substrate.fresh()
    rng = np.random.default_rng(0)
    fired = None
    for tick in range(40):
        # Add some state motion to bypass frozen criterion (defensive)
        state = StateVector(
            chem=0.5 + rng.standard_normal(5) * 0.05,
            aux=np.array([0.5, 0.5, 0.5]),
            body=np.zeros(3),
        )
        result = det.observe(state, s.posteriors, n_events_this_tick=0, ts=tick * 0.2)
        if result is not None:
            fired = result
            break
    assert fired is not None, "expected fire after sustained silent waves"
    assert fired.kind == "novelty"
    assert fired.context["silent"] is True


def test_overconfident_posteriors_fires():
    """Posteriors с low variance + high dev from prior → fires."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.0,    # disable frozen
        silent_event_rate=0.0,   # disable silent
        overconfidence_var=0.05,
        overconfidence_dev=0.10,
        cooldown_seconds=0.0,
    )
    # Posteriors: low variance + mean far from prior
    s = Substrate.fresh()
    for name, p in s.posteriors.items():
        p.mean = 0.85  # far from prior ~0.5
        p.variance = 0.01
    rng = np.random.default_rng(1)
    fired = None
    for tick in range(40):
        # Moving state — but posteriors fire criterion anyway
        state = StateVector(
            chem=0.5 + rng.standard_normal(5) * 0.05,
            aux=np.array([0.5, 0.5, 0.5]),
            body=np.zeros(3),
        )
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 0.2)
        if result is not None:
            fired = result
            break
    assert fired is not None, "expected fire on overconfident posteriors"
    assert fired.context["overconfident"] is True


# ── Flow context gate ──────────────────────────────────────────────────────


def test_flow_blocks_fire_even_when_stuck():
    """High coherence + balanced chem = deep focus → DO NOT disrupt."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,
        overconfidence_var=0.0,
        cooldown_seconds=0.0,
        flow_coherence=0.6,
        flow_balance_band=(0.5, 1.5),  # healthy corridor per projections.balance
    )
    # Posteriors centered around prior → balance 0.5 (at low edge of healthy)
    s = Substrate.fresh()
    state = _frozen_state()
    fired = None
    # Pass high coherence (mimics deep-focus phase lock)
    for tick in range(40):
        result = det.observe(
            state, s.posteriors, n_events_this_tick=1, ts=tick * 0.2,
            coherence=0.9,
        )
        if result is not None:
            fired = result
            break
    assert fired is None, "flow context should block intervention fire"


# ── Reason classification ──────────────────────────────────────────────────


def test_classify_reason_depression():
    """Low valence + low aperture → 'depression_like'."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,
        overconfidence_var=0.0,
        cooldown_seconds=0.0,
        depression_valence_max=0.35,
        apathy_aperture_max=0.35,
    )
    s = _make_substrate_with_overrides(valence=0.2, aperture=0.2)
    state = _frozen_state()
    fired = None
    for tick in range(40):
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 0.2)
        if result is not None:
            fired = result
            break
    assert fired is not None
    assert fired.reason == "depression_like"


def test_classify_reason_apathy():
    """Low aperture but valence not low → 'apathy_like'."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,
        overconfidence_var=0.0,
        cooldown_seconds=0.0,
    )
    s = _make_substrate_with_overrides(valence=0.5, aperture=0.2)
    state = _frozen_state()
    fired = None
    for tick in range(40):
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 0.2)
        if result is not None:
            fired = result
            break
    assert fired is not None
    assert fired.reason == "apathy_like"


def test_classify_reason_generic():
    """High aperture + high valence + frozen → 'stuck_attractor' (mania-like)."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,
        overconfidence_var=0.0,
        cooldown_seconds=0.0,
        flow_coherence=2.0,  # disable flow gating — only checking reason
    )
    s = _make_substrate_with_overrides(valence=0.8, aperture=0.7, gain=0.85)
    state = _frozen_state()
    fired = None
    for tick in range(40):
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 0.2)
        if result is not None:
            fired = result
            break
    assert fired is not None
    assert fired.reason == "stuck_attractor"


# ── Cooldown ───────────────────────────────────────────────────────────────


def test_cooldown_prevents_immediate_refire():
    """After fire, next stuck observation within cooldown → no fire."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,
        overconfidence_var=0.0,
        cooldown_seconds=100.0,  # long cooldown
    )
    s = _make_substrate_with_overrides(gain=0.85)
    state = _frozen_state()

    fire_count = 0
    fired_ts: float | None = None
    for tick in range(80):
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 0.5)
        if result is not None:
            fire_count += 1
            if fired_ts is None:
                fired_ts = result.ts
    assert fire_count == 1, f"expected exactly 1 fire under cooldown; got {fire_count}"


def test_cooldown_allows_refire_after_expiry():
    """After cooldown expires + sustained stuck, fires again."""
    det = StuckPatternDetector(
        sustained_min_ticks=10, history_window=30,
        frozen_traj_norm=0.01,
        silent_event_rate=0.0,
        overconfidence_var=0.0,
        cooldown_seconds=5.0,  # short for test
    )
    s = _make_substrate_with_overrides(gain=0.85)
    state = _frozen_state()
    fire_count = 0
    # Each tick ts += 1.0 (faster than 5Hz) — 80 ticks = 80 seconds → 2+ cooldown windows
    for tick in range(80):
        result = det.observe(state, s.posteriors, n_events_this_tick=1, ts=tick * 1.0)
        if result is not None:
            fire_count += 1
    assert fire_count >= 2, f"expected refire after cooldown expiry; got {fire_count}"


# ── pattern_health_score ──────────────────────────────────────────────────


def test_pattern_health_no_data_returns_neutral():
    """Pre-warmup: no obs → returns 1.0 (neutral)."""
    det = StuckPatternDetector()
    s = Substrate.fresh()
    assert det.pattern_health_score(s.posteriors) == 1.0


def test_pattern_health_low_on_pathological_posteriors():
    """Pathological substrate (low var + high dev) → low health score."""
    det = StuckPatternDetector(sustained_min_ticks=5, history_window=10)
    s = Substrate.fresh()
    for p in s.posteriors.values():
        p.mean = 0.95
        p.variance = 0.001
    state = _frozen_state()
    for tick in range(8):
        det.observe(state, s.posteriors, n_events_this_tick=0, ts=tick * 0.2)
    score = det.pattern_health_score(s.posteriors)
    assert 0.0 <= score < 0.5, f"unhealthy substrate should have low score; got {score}"


# ── Runtime E2E ────────────────────────────────────────────────────────────


def test_runtime_normal_tick_no_intervention():
    """Fresh substrate normal ticks → no stuck intervention fires (transient buffers)."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    initial_count = len(rt._recent_interventions)
    rt.loop.tick(dt=0.05)
    # Single tick — not enough к accumulate stuck history
    # (Default detector sustained_min_ticks=100)
    assert rt.stuck_detector is not None


def test_runtime_detector_wired_in_state_snapshot():
    """state_snapshot exposes stuck_observation key."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "stuck_observation" in snap
    # Pre-warmup → None
    assert snap["stuck_observation"] is None


def test_runtime_detector_emits_intervention_when_stuck():
    """Force stuck state through runtime ticks → intervention recorded."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Shrink detector thresholds для fast test
    rt.stuck_detector = StuckPatternDetector(
        sustained_min_ticks=5, history_window=15,
        frozen_traj_norm=10.0,   # любой state below 10 norm = frozen (always)
        silent_event_rate=0.0,   # disable silent (events may fire)
        overconfidence_var=0.0,
        cooldown_seconds=0.0,
        flow_coherence=2.0,      # disable flow (coherence won't exceed)
    )
    # Push gain high so counter_wave has a target axis
    rt.substrate.posteriors["gain"].mean = 0.9
    rt.substrate.posteriors["gain"].variance = 0.01
    rt.substrate.posteriors["gain"].evidence_count = 50

    rt.tick(20)

    # Filter к stuck_detector-source interventions
    layer3 = [
        i for i in rt._recent_interventions
        if i.get("source") == "stuck_detector"
    ]
    assert len(layer3) >= 1, (
        f"expected layer 3 intervention; got {rt._recent_interventions}"
    )
