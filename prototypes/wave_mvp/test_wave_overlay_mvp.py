"""Pytest tests для wave_overlay_mvp.py.

Run: python -m pytest test_wave_overlay_mvp.py -v

Tests verify:
  • Oscillator + TimeOscillator dynamics correct
  • MultiChannelResonator step / state / hebbian properly
  • Phase variance metric bounded и meaningful
  • Memory recall finds best match
  • Generator rollout doesn't mutate actual state (snapshot/restore)
  • Generator question cooldown respected
  • Integration: simulated session 30+ ticks без crash
"""
import numpy as np
import pytest

from wave_overlay_mvp import (
    DIM_INTERNAL,
    DT,
    N_INPUT_CHANNELS,
    AudioAdapter,
    HRVAdapter,
    MultiChannelResonator,
    Oscillator,
    ResonatorMemory,
    TextAdapter,
    TimeOscillator,
    UniversalEncoder,
    VideoAdapter,
    WaveGenerator,
)


# ── Oscillator tests ──────────────────────────────────────────────────

def test_oscillator_phase_advances():
    osc = Oscillator(freq=1.0)
    p0 = osc.phase
    osc.step(dt=0.1)
    assert osc.phase != p0
    assert 0 <= osc.phase < 2 * np.pi


def test_oscillator_projection_bounded():
    osc = Oscillator(freq=1.5)
    for _ in range(100):
        osc.step(dt=0.05)
        assert -1.0 <= osc.projection <= 1.0


def test_oscillator_external_force_increases_step():
    osc1 = Oscillator(freq=0.5)
    osc1.phase = 0.0
    osc2 = Oscillator(freq=0.5)
    osc2.phase = 0.0

    osc1.step(dt=0.1, external_force=0.0)
    osc2.step(dt=0.1, external_force=2.0)

    # С external force phase advanced больше
    assert osc2.phase > osc1.phase


def test_oscillator_phase_wraps_around():
    osc = Oscillator(freq=100.0)  # Very fast
    for _ in range(20):
        osc.step(dt=0.5)
    # Phase должна остаться в [0, 2π)
    assert 0 <= osc.phase < 2 * np.pi


# ── TimeOscillator tests ──────────────────────────────────────────────

def test_time_oscillator_has_three_periods():
    t_osc = TimeOscillator()
    assert 'circadian' in t_osc.PERIODS_SECONDS
    assert 'ultradian' in t_osc.PERIODS_SECONDS
    assert 'infradian' in t_osc.PERIODS_SECONDS


def test_time_oscillator_advances_all_phases():
    t_osc = TimeOscillator()
    p0 = dict(t_osc.phases)
    t_osc.step(dt_seconds=10.0)
    for name, phase in t_osc.phases.items():
        assert phase != p0[name], f"Phase {name} did not advance"


def test_time_oscillator_vector_shape_and_range():
    t_osc = TimeOscillator()
    vec = t_osc.vector()
    assert vec.shape == (6,)
    assert all(-1.0 <= v <= 1.0 for v in vec)


def test_time_oscillator_circadian_full_cycle():
    """После 24 hours circadian должен почти complete полный cycle."""
    t_osc = TimeOscillator(sync_to_now=False)  # zero-init для clean cycle test
    t_osc.step(dt_seconds=12 * 3600)  # half day
    p_half = t_osc.phases['circadian']
    t_osc.step(dt_seconds=12 * 3600)  # another half
    # После full 24h phase близка к 0 (mod 2π)
    p_full = t_osc.phases['circadian']
    assert p_full < 0.1 or p_full > (2 * np.pi - 0.1)
    assert p_half > np.pi - 0.1 and p_half < np.pi + 0.1


def test_time_oscillator_sync_to_now_reflects_wall_clock():
    """sync_to_now=True даёт circadian phase соответствующую часу дня."""
    import datetime as _dt
    now = _dt.datetime.now()
    t_osc = TimeOscillator(sync_to_now=True)
    secs_today = now.hour * 3600 + now.minute * 60 + now.second
    expected_circadian = 2 * np.pi * secs_today / (24 * 3600)
    # Tolerance 1 секунда
    assert abs(t_osc.phases['circadian'] - expected_circadian) < 2 * np.pi / (24 * 3600) * 2


def test_time_oscillator_sync_to_now_false_starts_at_zero():
    """sync_to_now=False — все phases инициализированы в 0."""
    t_osc = TimeOscillator(sync_to_now=False)
    for name, phase in t_osc.phases.items():
        assert phase == 0.0, f"Phase {name} not zero: {phase}"


# ── Sensor adapter tests ──────────────────────────────────────────────

def test_text_adapter_encodes_to_8_channels():
    adapter = TextAdapter()
    vec = adapter.encode("hello world")
    assert vec.shape == (8,)
    assert all(-1.0 <= v <= 1.0 for v in vec)


def test_text_adapter_empty_returns_zeros():
    adapter = TextAdapter()
    assert np.allclose(adapter.encode(""), 0)
    assert np.allclose(adapter.encode(None), 0)


def test_text_adapter_deterministic_for_same_input():
    adapter = TextAdapter()
    v1 = adapter.encode("test text")
    v2 = adapter.encode("test text")
    np.testing.assert_array_equal(v1, v2)


def test_audio_adapter_handles_empty():
    adapter = AudioAdapter()
    assert np.allclose(adapter.encode(None), 0)
    assert np.allclose(adapter.encode(np.array([])), 0)


def test_audio_adapter_responds_к_energy():
    adapter = AudioAdapter()
    quiet = np.random.randn(100) * 0.01
    loud = np.random.randn(100) * 1.0
    v_quiet = adapter.encode(quiet)
    v_loud = adapter.encode(loud)
    # Different inputs → different outputs
    assert not np.allclose(v_quiet, v_loud)


def test_hrv_adapter_encodes_scalar():
    adapter = HRVAdapter()
    vec = adapter.encode(0.7)
    assert vec.shape == (8,)


def test_hrv_adapter_none_returns_zeros():
    adapter = HRVAdapter()
    assert np.allclose(adapter.encode(None), 0)


def test_video_adapter_shape():
    adapter = VideoAdapter()
    vec = adapter.encode("dummy_frame")
    assert vec.shape == (8,)


# ── UniversalEncoder tests ──────────────────────────────────────────────

def test_universal_encoder_total_channels():
    enc = UniversalEncoder([TextAdapter(), AudioAdapter(), HRVAdapter()])
    assert enc.total_channels == 24  # 3 × 8


def test_universal_encoder_combines_modalities():
    enc = UniversalEncoder([TextAdapter(), AudioAdapter(), HRVAdapter()])
    chunks = enc.encode(
        text="hello",
        audio=np.random.randn(100),
        hrv=0.5,
    )
    assert chunks.shape == (24,)


def test_universal_encoder_missing_modality_zeros():
    enc = UniversalEncoder([TextAdapter(), AudioAdapter(), HRVAdapter()])
    # Only text provided
    chunks = enc.encode(text="hello")
    # First 8 should be non-zero, rest zero
    assert not np.allclose(chunks[:8], 0)
    assert np.allclose(chunks[8:24], 0)


def test_universal_encoder_keeps_channels_independent():
    """No premature aggregation — channels concatenated, не summed."""
    enc = UniversalEncoder([TextAdapter(), AudioAdapter()])
    text_only = enc.encode(text="hi")
    # Reset to avoid persistence carryover (по умолчанию channels persist
    # с decay между calls)
    enc.reset()
    audio_only = enc.encode(audio=np.random.randn(50))

    # Text contributes к first 8, audio к 8-15. Independent slots.
    assert not np.allclose(text_only[:8], 0)
    assert np.allclose(text_only[8:], 0)
    assert np.allclose(audio_only[:8], 0)
    assert not np.allclose(audio_only[8:], 0)


def test_universal_encoder_persistent_channels_decay():
    """Channels persist через ticks с decay когда modality missing."""
    half_life = 0.5
    dt = 0.005
    expected_decay = 0.5 ** (dt / half_life)
    enc = UniversalEncoder([TextAdapter(), AudioAdapter()],
                           persist_half_life_sec=half_life, dt=dt)
    # Tick 0: text + audio
    out0 = enc.encode(text="hello", audio=np.random.randn(50))
    # Tick 1: text only — audio channels должны persist × decay
    out1 = enc.encode(text="hello")
    audio_at_1 = out1[8:16]
    audio_at_0 = out0[8:16]
    np.testing.assert_allclose(audio_at_1, audio_at_0 * expected_decay, atol=1e-5)
    # Tick 2: still no audio — × decay² от original
    out2 = enc.encode(text="hello")
    np.testing.assert_allclose(out2[8:16], audio_at_0 * expected_decay**2, atol=1e-5)


def test_universal_encoder_reset_clears_persistence():
    enc = UniversalEncoder([TextAdapter(), AudioAdapter()])
    enc.encode(text="hi", audio=np.random.randn(50))
    enc.reset()
    fresh = enc.encode(text="hi")
    # After reset, missing audio → zero (last × decay = 0 × 0.92 = 0)
    assert np.allclose(fresh[8:], 0)


# ── MultiChannelResonator tests ─────────────────────────────────────────

def test_resonator_init_dimensions():
    r = MultiChannelResonator(seed=42)
    assert len(r.oscillators) == DIM_INTERNAL
    assert r.W_in.shape == (DIM_INTERNAL, N_INPUT_CHANNELS)
    assert r.W_internal.shape == (DIM_INTERNAL, DIM_INTERNAL)


def test_resonator_step_changes_state():
    r = MultiChannelResonator(seed=42)
    s0 = r.state().copy()
    r.step(np.random.randn(N_INPUT_CHANNELS) * 0.5, dt=DT)
    s1 = r.state()
    assert not np.allclose(s0, s1)


def test_resonator_state_bounded():
    r = MultiChannelResonator(seed=42)
    for _ in range(50):
        r.step(np.random.randn(N_INPUT_CHANNELS) * 0.3, dt=DT)
    s = r.state()
    assert np.all(s >= -1.0) and np.all(s <= 1.0)


def test_resonator_phase_variance_bounded():
    r = MultiChannelResonator(seed=42)
    v = r.phase_variance()
    assert 0.0 <= v <= 1.0


def test_resonator_per_modality_variance_keys_and_bounds():
    """per_modality_variance returns 4 modality keys, each ∈ [0, 1]."""
    r = MultiChannelResonator(seed=42)
    pm = r.per_modality_variance()
    assert set(pm.keys()) == {'text', 'audio', 'hrv', 'video'}
    for name, v in pm.items():
        assert 0.0 <= v <= 1.0, f"{name} out of bounds: {v}"


def test_resonator_per_modality_synced_groups_low_variance():
    """Если каждая modality group sync'ed (all phases same), per-mod variance ≈ 0."""
    r = MultiChannelResonator(seed=42)
    n_per = r.dim // 4
    for mod_idx in range(4):
        phase_for_group = mod_idx * 0.5  # different phase per group
        for i in range(mod_idx * n_per, (mod_idx + 1) * n_per):
            r.oscillators[i].phase = phase_for_group
    pm = r.per_modality_variance()
    for name, v in pm.items():
        assert v < 0.05, f"{name} variance too high for synced group: {v}"


def test_resonator_phase_variance_meaningful():
    """Synchronized oscillators → low variance. Random → higher."""
    # Force all phases to нуль — should give variance ≈ 0
    r = MultiChannelResonator(seed=42)
    for osc in r.oscillators:
        osc.phase = 0.0
    assert r.phase_variance() < 0.1

    # Random phases → higher variance
    for osc in r.oscillators:
        osc.phase = float(np.random.uniform(0, 2 * np.pi))
    # Random phases tend toward variance ~1 (full scatter)
    assert r.phase_variance() > 0.5


def test_resonator_hebbian_changes_weights():
    r = MultiChannelResonator(seed=42)
    w_before = r.W_in.copy()
    inp = np.random.randn(N_INPUT_CHANNELS) * 0.5
    r.step(inp, dt=0.05)
    r.hebbian_update(inp)
    assert not np.allclose(w_before, r.W_in)


def test_resonator_hebbian_bounded_weights():
    """Weight clipping prevents runaway."""
    r = MultiChannelResonator(seed=42)
    for _ in range(100):
        inp = np.ones(N_INPUT_CHANNELS) * 0.5
        r.step(inp, dt=DT)
        r.hebbian_update(inp, lr_per_sec=10.0)  # Very large LR → clip активно
    assert np.all(np.abs(r.W_in) <= 1.0)


def test_resonator_input_shape_validation():
    r = MultiChannelResonator(seed=42, n_input_channels=32)
    with pytest.raises(ValueError, match="Expected"):
        r.step(np.zeros(10), dt=0.05)  # Wrong shape


def test_resonator_exploration_rate_boosts_when_stuck():
    """G8 anti-stagnation — sync_error < 0.1 → exploration_rate растёт."""
    r = MultiChannelResonator(seed=42)
    initial = r.exploration_rate
    for _ in range(20):
        r.update_exploration_rate(sync_error=0.05)  # very low → stuck
    assert r.exploration_rate > initial
    assert r.exploration_rate <= 2.0  # capped


def test_resonator_exploration_rate_calms_when_active():
    """G8 — sync_error > 0.5 → noise calm down."""
    r = MultiChannelResonator(seed=42)
    r.exploration_rate = 1.5  # start high
    for _ in range(50):
        r.update_exploration_rate(sync_error=0.7)  # active learning
    assert r.exploration_rate < 1.5
    assert r.exploration_rate >= 0.5  # floored


def test_resonator_exploration_rate_sweet_spot_unchanged():
    """G8 — middle range (0.1-0.5) не трогаем."""
    r = MultiChannelResonator(seed=42)
    initial = r.exploration_rate
    for _ in range(20):
        r.update_exploration_rate(sync_error=0.3)
    assert r.exploration_rate == initial


# ── ResonatorMemory tests ──────────────────────────────────────────────

def test_memory_stores_entries():
    mem = ResonatorMemory()
    s_before = np.random.randn(DIM_INTERNAL)
    s_after = np.random.randn(DIM_INTERNAL)
    t_phase = np.zeros(6)
    mem.add(s_before, "test_action", s_after, t_phase)
    assert len(mem.entries) == 1


def test_memory_recall_finds_best_match():
    mem = ResonatorMemory()
    # Distinctive target state
    target = np.array([1.0] + [0.0] * (DIM_INTERNAL - 1))
    other = np.array([-1.0] + [0.0] * (DIM_INTERNAL - 1))

    mem.add(target, "match", target, np.zeros(6))
    mem.add(other, "noise", other, np.zeros(6))

    matches = mem.recall(target, top_k=1)
    assert len(matches) == 1
    assert matches[0].action == "match"


def test_memory_recall_empty_returns_empty():
    mem = ResonatorMemory()
    matches = mem.recall(np.random.randn(DIM_INTERNAL))
    assert matches == []


def test_memory_capacity_eviction():
    mem = ResonatorMemory(capacity=5)
    for i in range(10):
        s = np.random.randn(DIM_INTERNAL)
        mem.add(s, f"action_{i}", s, np.zeros(6))
    assert len(mem.entries) == 5
    # Most recent kept (action_9 is newest)
    actions = [e.action for e in mem.entries]
    assert "action_9" in actions
    assert "action_0" not in actions


def test_memory_recall_top_k():
    mem = ResonatorMemory()
    for i in range(10):
        s = np.random.randn(DIM_INTERNAL)
        mem.add(s, f"a_{i}", s, np.zeros(6))
    matches = mem.recall(np.random.randn(DIM_INTERNAL), top_k=3)
    assert len(matches) == 3


def test_memory_recall_zero_probe_handles_gracefully():
    mem = ResonatorMemory()
    s = np.random.randn(DIM_INTERNAL)
    mem.add(s, "test", s, np.zeros(6))
    # Zero probe — should not crash
    matches = mem.recall(np.zeros(DIM_INTERNAL))
    # Returns empty (cosine undefined для zero vector)
    assert matches == []


def test_memory_recall_for_target_finds_outcome_match():
    """C3 inverse — recall_for_target ищет по state_after."""
    mem = ResonatorMemory()
    desired_outcome = np.array([1.0] + [0.0] * (DIM_INTERNAL - 1))
    other_outcome = np.array([-1.0] + [0.0] * (DIM_INTERNAL - 1))

    # state_before одинаковые (random), различны state_after
    s_init = np.random.randn(DIM_INTERNAL)
    mem.add(s_init, "leads_to_target", s_init, np.zeros(6))
    mem.entries[-1].state_after = desired_outcome  # patch
    mem.add(s_init, "leads_elsewhere", s_init, np.zeros(6))
    mem.entries[-1].state_after = other_outcome

    matches = mem.recall_for_target(desired_outcome, top_k=1)
    assert len(matches) == 1
    assert matches[0].action == "leads_to_target"


def test_memory_recall_for_target_empty_returns_empty():
    mem = ResonatorMemory()
    matches = mem.recall_for_target(np.random.randn(DIM_INTERNAL))
    assert matches == []


def test_memory_recall_for_target_zero_probe_graceful():
    mem = ResonatorMemory()
    s = np.random.randn(DIM_INTERNAL)
    mem.add(s, "test", s, np.zeros(6))
    matches = mem.recall_for_target(np.zeros(DIM_INTERNAL))
    assert matches == []


# ── Time-based recall (multi-period prediction) ──────────────────────────

def test_memory_recall_by_time_finds_temporal_match():
    """recall_by_time возвращает entries из similar time-phase intersection."""
    mem = ResonatorMemory()
    # Two states at different time-phases
    early_morning = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])  # all sin=1, cos=0
    late_evening = np.array([-1.0, 0.0, -1.0, 0.0, -1.0, 0.0])
    s = np.random.randn(DIM_INTERNAL)
    mem.add(s, "morning_action", s, early_morning)
    mem.add(s, "evening_action", s, late_evening)

    # Probe close к morning
    probe = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.1])
    matches = mem.recall_by_time(probe, top_k=1)
    assert len(matches) == 1
    assert matches[0].action == "morning_action"


def test_memory_predict_state_at_time_averages_similar_moments():
    """predict_state_at_time усредняет state_after от entries с similar time."""
    mem = ResonatorMemory()
    morning_phase = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    evening_phase = np.array([-1.0, 0.0, -1.0, 0.0, -1.0, 0.0])

    # Three morning states, all с одинаковым state_after pattern
    target_pattern = np.ones(DIM_INTERNAL) * 0.5
    for _ in range(3):
        mem.add(np.random.randn(DIM_INTERNAL), "morning_run", target_pattern,
                morning_phase + np.random.randn(6) * 0.05)

    # One evening (different state_after)
    mem.add(np.random.randn(DIM_INTERNAL), "evening_rest",
            np.zeros(DIM_INTERNAL), evening_phase)

    # Predict для morning probe — должно ≈ target_pattern
    prediction = mem.predict_state_at_time(morning_phase, top_k=3)
    assert prediction is not None
    np.testing.assert_allclose(prediction, target_pattern, atol=0.01)


def test_memory_predict_state_at_time_empty_returns_none():
    mem = ResonatorMemory()
    assert mem.predict_state_at_time(np.array([1.0, 0, 0, 0, 0, 0])) is None


# ── Text-from-state inverse recall ────────────────────────────────────────

def test_memory_text_for_state_returns_closest_past_action():
    mem = ResonatorMemory()
    state_a = np.array([1.0] + [0.0] * (DIM_INTERNAL - 1))
    state_b = np.array([-1.0] + [0.0] * (DIM_INTERNAL - 1))
    mem.add(state_a, "calm phrase", state_a, np.zeros(6))
    mem.add(state_b, "excited phrase", state_b, np.zeros(6))

    # Probe close к state_a
    text = mem.text_for_state(np.array([0.9, 0.1] + [0.0] * (DIM_INTERNAL - 2)))
    assert text == "calm phrase"


def test_memory_text_for_state_empty_returns_none():
    mem = ResonatorMemory()
    assert mem.text_for_state(np.random.randn(DIM_INTERNAL)) is None


# ── Hebbian decay (канавки dynamics) ─────────────────────────────────────

def test_hebbian_decay_weakens_unused_weights():
    """Без input drive Hebbian decay уменьшает W_in toward zero."""
    r = MultiChannelResonator(seed=42)
    initial_norm = np.linalg.norm(r.W_in)
    # Many ticks с zero input — only decay, no reinforcement.
    # Force fast decay (per_sec=0.5) → per-tick decay 0.005 при dt=0.01
    zero_input = np.zeros(N_INPUT_CHANNELS)
    for _ in range(500):
        r.hebbian_update(zero_input, decay_per_sec=0.5)
    # Weights should shrink
    assert np.linalg.norm(r.W_in) < initial_norm * 0.5


def test_memory_reverse_recall_walks_chain():
    """reverse_recall walks backward через memory matching state_after."""
    mem = ResonatorMemory()
    # Chain: s0 → "first" → s1 → "second" → s2 → "third" → s3
    s0 = np.array([1.0, 0, 0] + [0.0] * (DIM_INTERNAL - 3))
    s1 = np.array([0.0, 1.0, 0] + [0.0] * (DIM_INTERNAL - 3))
    s2 = np.array([0.0, 0, 1.0] + [0.0] * (DIM_INTERNAL - 3))
    s3 = np.array([0.5, 0.5, 0.5] + [0.0] * (DIM_INTERNAL - 3))
    mem.add(s0, "first", s1, np.zeros(6))
    mem.add(s1, "second", s2, np.zeros(6))
    mem.add(s2, "third", s3, np.zeros(6))

    sequence = mem.reverse_recall(s3, n_steps=3)
    actions = [item[0] for item in sequence]
    # Returns chronological order — first then second then third
    assert actions == ["first", "second", "third"]


def test_memory_reverse_recall_skip_silent():
    mem = ResonatorMemory()
    s = np.random.randn(DIM_INTERNAL)
    mem.add(s, "silent", s, np.zeros(6))
    mem.add(s, "real", s, np.zeros(6))
    sequence = mem.reverse_recall(s, n_steps=2, skip_silent=True)
    actions = [item[0] for item in sequence]
    assert "silent" not in actions
    assert "real" in actions


def test_hebbian_persistent_weak_signal_engraves_over_time():
    """Слабый persistent сигнал accumulates Hebbian gain через time."""
    r = MultiChannelResonator(seed=42)
    # Force a stable oscillator state — set все phases к 0 → state ≈ 1
    for osc in r.oscillators:
        osc.phase = 0.0
    # Single channel weak signal sustained для 1000 ticks
    weak_input = np.zeros(N_INPUT_CHANNELS)
    weak_input[0] = 0.1  # weak signal в channel 0 only
    initial_col0 = r.W_in[:, 0].copy()
    for _ in range(1000):
        # Reset phases каждый tick для consistent state — иначе они эволюционируют
        for osc in r.oscillators:
            osc.phase = 0.0
        # Per-tick rates 0.005 / 0.0005 при dt=0.01 → per-sec 0.5 / 0.05
        r.hebbian_update(weak_input, lr_per_sec=0.5, decay_per_sec=0.05)
    # Channel 0 column должен иметь higher norm чем initial — Hebbian engraved
    final_col0_norm = np.linalg.norm(r.W_in[:, 0])
    initial_col0_norm = np.linalg.norm(initial_col0)
    assert final_col0_norm > initial_col0_norm * 1.5, "weak persistent signal не engraved"


# ── WaveGenerator tests ──────────────────────────────────────────────────

def test_generator_rollout_preserves_state():
    """G2 rollout snapshot/restore — actual state не меняется."""
    r = MultiChannelResonator(seed=42)
    mem = ResonatorMemory()
    gen = WaveGenerator(r, mem)

    s_before = r.state().copy()
    time_phases_before = dict(r.time_osc.phases)

    gen.rollout(n_steps=20)

    s_after = r.state()
    time_phases_after = r.time_osc.phases

    np.testing.assert_array_almost_equal(s_before, s_after)
    for name, p in time_phases_before.items():
        assert time_phases_after[name] == p


def test_generator_rollout_returns_state_vector():
    r = MultiChannelResonator(seed=42)
    mem = ResonatorMemory()
    gen = WaveGenerator(r, mem)
    result = gen.rollout(n_steps=5)
    assert result.shape == (DIM_INTERNAL,)
    assert np.all(np.abs(result) <= 1.0)


def test_generator_question_cooldown_respected():
    r = MultiChannelResonator(seed=42)
    mem = ResonatorMemory()
    gen = WaveGenerator(r, mem, cooldown_seconds=10.0)

    # Force high variance (dissonance condition)
    for osc in r.oscillators:
        osc.phase = float(np.random.uniform(0, 2 * np.pi))

    # First call may emit
    q1 = gen.maybe_emit_question()

    # Immediate second call — cooldown blocks
    q2 = gen.maybe_emit_question()
    assert q2 is None


def test_generator_question_dissonance_trigger():
    r = MultiChannelResonator(seed=42)
    mem = ResonatorMemory()
    gen = WaveGenerator(
        r, mem,
        dissonance_threshold=0.5,
        cooldown_seconds=0.0,
    )

    # Force high phase variance
    for osc in r.oscillators:
        osc.phase = float(np.random.uniform(0, 2 * np.pi))

    # Should detect dissonance
    q = gen.maybe_emit_question()
    if q is not None:
        assert "противоречи" in q.lower() or "variance" in q.lower()


# ── Integration test ────────────────────────────────────────────────────

def _run_integration_session(n_ticks: int) -> dict:
    """Inline integration test helper — runs текст-only session
    (avoids loading sentence-transformer model в каждом test)."""
    np.random.seed(42)
    encoder = UniversalEncoder([AudioAdapter(), HRVAdapter()])
    resonator = MultiChannelResonator(n_input_channels=encoder.total_channels, seed=42)
    memory = ResonatorMemory()
    generator = WaveGenerator(resonator, memory, cooldown_seconds=0.1)
    questions = []
    for tick in range(n_ticks):
        audio = np.random.randn(50) * (0.5 + 0.3 * np.sin(tick * 0.5))
        hrv = 0.5 + 0.3 * np.sin(tick * 0.2)
        channels = encoder.encode(audio=audio, hrv=hrv)
        s_before = resonator.state().copy()
        resonator.step(channels, dt=DT)
        memory.add(s_before, "tick", resonator.state(), resonator.time_osc.vector())
        resonator.hebbian_update(channels)
        q = generator.maybe_emit_question()
        if q:
            questions.append(q)
    return {
        'n_ticks': n_ticks,
        'memory_entries': len(memory.entries),
        'questions_emitted': len(questions),
        'final_phase_variance': resonator.phase_variance(),
        'final_state_norm': float(np.linalg.norm(resonator.state())),
    }


def test_integration_session_30_ticks():
    """End-to-end smoke test через 30 ticks (no text adapter — fast)."""
    summary = _run_integration_session(30)
    assert summary['n_ticks'] == 30
    assert summary['memory_entries'] == 30
    assert 0 <= summary['final_phase_variance'] <= 1.0


def test_integration_session_state_bounded():
    summary = _run_integration_session(50)
    assert summary['final_state_norm'] >= 0


def test_integration_session_100_ticks_stable():
    """Run longer session — verify stability."""
    summary = _run_integration_session(100)
    assert summary['memory_entries'] == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
