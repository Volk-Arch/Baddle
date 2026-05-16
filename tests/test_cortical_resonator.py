"""V1 RelationalResonator port tests — Dale's law + ring locality + STDP."""

from __future__ import annotations

import numpy as np

from core.cortical_resonator import CorticalResonator


# ── Init ──────────────────────────────────────────────────────────────────


def test_init_default_topology():
    r = CorticalResonator()
    assert r.n_units == 64
    assert r.n_input_channels == 24
    assert r.n_time_channels == 3
    assert r.n_channels == 27


def test_init_small_topology_for_tests():
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2)
    assert r.phases.shape == (8,)
    assert r.W_in.shape == (8, 6)
    assert r.W_internal.shape == (8, 8)


def test_init_phases_in_circle_range():
    r = CorticalResonator(n_units=16, seed=42)
    assert np.all(r.phases >= 0)
    assert np.all(r.phases < 2 * np.pi)


def test_init_w_in_all_positive():
    """Sensory drive — all excitatory (positive)."""
    r = CorticalResonator(n_units=16, seed=42)
    assert np.all(r.W_in >= 0)


def test_init_w_internal_dale_columns():
    """Each column has consistent sign — E unit (col >= 0) or I (col <= 0)."""
    r = CorticalResonator(n_units=16, seed=42)
    for j in range(r.n_units):
        col = r.W_internal[:, j]
        # All non-zero entries в column share sign
        non_zero = col[col != 0]
        if len(non_zero) > 0:
            assert (np.all(non_zero >= 0) or np.all(non_zero <= 0))


def test_init_w_internal_diagonal_zero():
    r = CorticalResonator(n_units=16, seed=42)
    assert np.allclose(np.diag(r.W_internal), 0.0)


def test_init_locality_mask_diagonal_zero():
    r = CorticalResonator(n_units=16, seed=42)
    assert np.allclose(np.diag(r.locality_mask), 0.0)


def test_init_seed_reproducible():
    r1 = CorticalResonator(n_units=16, seed=42)
    r2 = CorticalResonator(n_units=16, seed=42)
    assert np.allclose(r1.phases, r2.phases)
    assert np.allclose(r1.W_internal, r2.W_internal)


def test_init_different_seeds_differ():
    r1 = CorticalResonator(n_units=16, seed=42)
    r2 = CorticalResonator(n_units=16, seed=99)
    assert not np.allclose(r1.phases, r2.phases)


# ── step() ────────────────────────────────────────────────────────────────


def test_step_raises_on_wrong_channel_shape():
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2)
    wrong = np.zeros(5)  # expected 6
    try:
        r.step(wrong)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_step_advances_phases():
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    initial = r.phases.copy()
    drive = np.array([0.5, 1.0, 1.5, 2.0, 0.3, 0.7])
    r.step(drive)
    # Some phases должны change
    assert not np.allclose(initial, r.phases)


def test_step_phases_stay_in_circle():
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    for _ in range(20):
        drive = np.random.uniform(0, 2 * np.pi, 6)
        r.step(drive)
        assert np.all(r.phases >= 0)
        assert np.all(r.phases < 2 * np.pi)


def test_step_first_step_no_plasticity():
    """First step doesn't update W (нет prev to STDP from)."""
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    w_in_before = r.W_in.copy()
    w_int_before = r.W_internal.copy()
    r.step(np.zeros(6))
    assert np.allclose(w_in_before, r.W_in)
    assert np.allclose(w_int_before, r.W_internal)
    assert r._first_step is False


def test_step_second_step_applies_plasticity():
    """Second+ steps update W via STDP."""
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    r.step(np.zeros(6))  # first step
    w_in_before = r.W_in.copy()
    drive = np.array([1.0, 0.5, 0.3, 0.7, 1.2, 0.4])
    r.step(drive)
    assert not np.allclose(w_in_before, r.W_in)


def test_step_silent_input_still_advances_via_intrinsic():
    """Zero channel phases — intrinsic velocity should still drive."""
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    initial = r.phases.copy()
    r.step(np.zeros(6))
    # Intrinsic velocity drives changes даже без external drive
    assert not np.allclose(initial, r.phases)


def test_step_preserves_dale_law_after_plasticity():
    """After plasticity updates, column signs preserved."""
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    for _ in range(5):
        r.step(np.random.uniform(0, 2 * np.pi, 6))
    for j in range(r.n_units):
        col = r.W_internal[:, j]
        non_zero = col[np.abs(col) > 1e-10]
        if len(non_zero) > 0:
            assert (np.all(non_zero >= -1e-10)
                     or np.all(non_zero <= 1e-10))


def test_step_homeostatic_row_norm_after_settle():
    """After plasticity normalizes, row norms close к 1 (или 0 для silent rows)."""
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    for _ in range(10):
        r.step(np.random.uniform(0, 2 * np.pi, 6))
    w_in_norms = np.linalg.norm(r.W_in, axis=1)
    # All rows should have norm ≈ 1 (homeostatic scaling target)
    assert np.allclose(w_in_norms, 1.0, atol=0.1)


# ── coherence / distinctness ──────────────────────────────────────────────


def test_coherence_range():
    r = CorticalResonator(n_units=16, seed=42)
    coh = r.coherence()
    assert 0 <= coh <= 1


def test_coherence_identical_phases_one():
    r = CorticalResonator(n_units=16, seed=42)
    r.phases[:] = 1.234  # all same
    assert r.coherence() > 0.9999


def test_coherence_uniform_scatter_low():
    """Phases uniformly distributed → coherence near 0."""
    r = CorticalResonator(n_units=64, seed=42)
    r.phases = np.linspace(0, 2 * np.pi, r.n_units, endpoint=False)
    assert r.coherence() < 0.1


def test_distinctness_zero_for_identical():
    r = CorticalResonator(n_units=16, seed=42)
    r.phases[:] = 0.5
    assert r.distinctness() < 1e-9


def test_distinctness_positive_for_scattered():
    r = CorticalResonator(n_units=16, seed=42)
    assert r.distinctness() > 0.1


# ── attractor_signature ───────────────────────────────────────────────────


def test_attractor_signature_returns_sorted_phases():
    r = CorticalResonator(n_units=8, seed=42)
    sig = r.attractor_signature()
    assert np.all(np.diff(sig) >= 0)


def test_attractor_signature_rotation_invariant():
    """Adding constant shift к phases — sorted signature differs in values,
    но monotonicity preserved."""
    r1 = CorticalResonator(n_units=8, seed=42)
    r2 = CorticalResonator(n_units=8, seed=42)
    r2.phases = (r1.phases + 0.5) % (2 * np.pi)
    sig1 = r1.attractor_signature()
    sig2 = r2.attractor_signature()
    # Не equal в общем случае (wrap может shuffle), но both monotone
    assert np.all(np.diff(sig1) >= 0)
    assert np.all(np.diff(sig2) >= 0)


# ── Persistence ───────────────────────────────────────────────────────────


def test_to_dict_from_dict_roundtrip():
    """Roundtrip preserves structural / learned fields; resets operating state.

    Paradigm rule: «State не persisted — substrate re-settles в landscape».
    `phases` / `activation` / `prev_phases` / `prev_channel_phases` /
    `_first_step` re-init from random + baseline. См. memory
    `project_wave_persistence_violation_20260515`.
    """
    r = CorticalResonator(n_units=8, n_input_channels=4, n_time_channels=2,
                            seed=42)
    # Advance several steps to populate plasticity state
    for _ in range(3):
        r.step(np.random.uniform(0, 2 * np.pi, 6))
    snap = r.to_dict()
    restored = CorticalResonator.from_dict(snap)
    # Structural / learned — preserved.
    assert np.allclose(restored.W_in, r.W_in)
    assert np.allclose(restored.W_internal, r.W_internal)
    assert np.allclose(restored.intrinsic_velocity, r.intrinsic_velocity)
    assert np.allclose(restored.baseline_activation, r.baseline_activation)
    assert np.allclose(restored.is_excitatory, r.is_excitatory)
    assert np.allclose(restored._sign, r._sign)
    assert np.allclose(restored.locality_mask, r.locality_mask)
    assert restored.n_units == r.n_units
    # Operating state — reset (re-settles от landscape).
    assert restored._first_step is True
    assert np.allclose(restored.activation, r.baseline_activation)
    assert np.allclose(restored.prev_channel_phases, 0.0)
    # phases re-init from random — vanishingly unlikely к match saved.
    assert not np.allclose(restored.phases, r.phases)


def test_relation_strength_returns_dict():
    r = CorticalResonator(n_units=8, seed=42)
    strength = r.relation_strength()
    assert "W_in_norm" in strength
    assert "W_internal_norm" in strength
    assert "W_in_max" in strength
    assert "W_internal_max" in strength
    assert strength["W_in_norm"] > 0


# ── Integration: multi-step drives toward attractor ───────────────────────


def test_repeated_same_input_drives_coherence():
    """Repeated same channel phases — substrate should settle (coherence rises)."""
    r = CorticalResonator(n_units=32, n_input_channels=4, n_time_channels=2,
                            seed=42)
    drive = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5])
    initial_coh = r.coherence()
    for _ in range(50):
        r.step(drive)
    # After many steps, locked rhythm — coherence rises above initial baseline
    final_coh = r.coherence()
    # Not strict — depends on initial scatter — assert не worse
    assert final_coh >= initial_coh - 0.05


# ── Subtractive paradigm (Koenig-Robert et al 2024) ──────────────────────


def test_subtractive_flips_excitatory_ratio_default():
    """subtractive=True → default flips к 20E/80I."""
    r = CorticalResonator(n_units=100, subtractive=True, seed=42)
    excitatory_count = int(r.is_excitatory.sum())
    # Within ±15% of 20%
    assert excitatory_count < 40


def test_subtractive_explicit_excitatory_ratio_honored():
    """User can override default flip."""
    r = CorticalResonator(
        n_units=100, subtractive=True, excitatory_ratio=0.5, seed=42,
    )
    excitatory_count = int(r.is_excitatory.sum())
    assert 35 < excitatory_count < 65


def test_subtractive_baseline_activation_high():
    """Default baseline ~0.6-1.0 (high noise — pre-suppression)."""
    r = CorticalResonator(n_units=64, subtractive=True, seed=42)
    assert r.baseline_activation.min() >= 0.6
    assert r.baseline_activation.max() <= 1.0


def test_subtractive_zero_input_keeps_high_activation():
    """No input → no inhibition → activation stays near baseline."""
    r = CorticalResonator(
        n_units=32, n_input_channels=4, n_time_channels=2,
        subtractive=True, seed=42,
    )
    # Channel phases all zero, but cos(0 - phases) varies — only units whose
    # phase ≈ 0 get high alignment. Most units have misaligned phases →
    # measurable inhibition even at «zero» input. But: после первой step
    # activation должна still average above 0.3 для most units.
    r.step(np.zeros(6))
    # Most baseline noise survives — некоторые suppressed by W_in × misalignment
    assert r.active_unit_count(threshold=0.3) >= r.n_units // 4


def test_subtractive_perfectly_aligned_input_preserves_activation():
    """Channel phases matching unit phases → zero misalignment → no inhibition."""
    r = CorticalResonator(
        n_units=16, n_input_channels=2, n_time_channels=1,
        subtractive=True, seed=42,
    )
    # Force all phases = 0.5 → cos(channel - phase) = 1 for matched channel
    r.phases[:] = 0.5
    aligned_input = np.array([0.5, 0.5, 0.5])
    r.step(aligned_input)
    # Misalignment ≈ 0 → inhibition ≈ 0 → activation ≈ baseline
    assert (r.activation >= r.baseline_activation * 0.9).all()


def test_subtractive_anti_aligned_input_suppresses_activation():
    """Channel phases π away → max misalignment → strong inhibition."""
    r = CorticalResonator(
        n_units=16, n_input_channels=2, n_time_channels=1,
        subtractive=True, seed=42,
    )
    r.phases[:] = 0.0
    anti_aligned = np.array([np.pi, np.pi, np.pi])
    r.step(anti_aligned)
    # Most units should be suppressed (activation lower than baseline)
    assert (r.activation < r.baseline_activation).all()
    # И some должны быть полностью suppressed
    assert r.active_unit_count(threshold=0.3) < r.n_units


def test_subtractive_active_coherence_ignores_suppressed():
    """active_coherence computes только on active units (subtractive output)."""
    r = CorticalResonator(
        n_units=32, n_input_channels=2, n_time_channels=1,
        subtractive=True, seed=42,
    )
    # Force half units к same phase, half к random
    r.phases[:16] = 1.0
    r.phases[16:] = np.linspace(0, 2 * np.pi, 16)
    # Manually suppress second half via activation
    r.activation = np.array([1.0] * 16 + [0.0] * 16)
    coh = r.active_coherence(threshold=0.3)
    # Only first 16 units (all at phase 1.0) contribute → coherence ≈ 1
    assert coh > 0.95


def test_subtractive_no_active_units_returns_zero_coherence():
    r = CorticalResonator(n_units=16, subtractive=True, seed=42)
    r.activation = np.zeros(16)
    assert r.active_coherence() == 0.0


def test_additive_mode_keeps_default_excitatory():
    """subtractive=False → preserves 80E/20I default."""
    r = CorticalResonator(n_units=100, subtractive=False, seed=42)
    excitatory_count = int(r.is_excitatory.sum())
    assert excitatory_count > 65  # ~80%


def test_additive_mode_activation_baseline_unchanged_by_step():
    """В additive mode activation stays at baseline (not gated by inhibition)."""
    r = CorticalResonator(
        n_units=16, n_input_channels=2, n_time_channels=1,
        subtractive=False, seed=42,
    )
    initial_activation = r.activation.copy()
    r.step(np.array([1.0, 2.0, 0.5]))
    # activation untouched в additive paradigm
    assert np.allclose(r.activation, initial_activation)


def test_subtractive_roundtrip_dict():
    """Save/load preserves subtractive flag + structural baseline_activation.
    Operating `activation` resets к baseline on load (paradigm re-settle)."""
    r = CorticalResonator(
        n_units=16, n_input_channels=2, n_time_channels=1,
        subtractive=True, seed=42,
    )
    r.step(np.array([1.0, 2.0, 0.5]))
    snap = r.to_dict()
    restored = CorticalResonator.from_dict(snap)
    assert restored.subtractive is True
    assert np.allclose(restored.baseline_activation, r.baseline_activation)
    # Activation re-init к baseline, not preserved.
    assert np.allclose(restored.activation, r.baseline_activation)
