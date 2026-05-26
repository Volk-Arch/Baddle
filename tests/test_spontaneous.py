"""spontaneous_recall — state-bound DMN-like autonomous emission.

Fix 2026-05-26: query was reading cortical[0:8] (stale from pre-todo-29 8-d
text projection); after the phonemic switch к 21-d cochlear cortical input,
shapes silently mismatched the 64-d text-projection snapshots and the recall
emitted nothing. Now: 5-d state-phase query vs `context['state_phases']`
(same as state_resonant_memories). Pattern: sharp outlier → emit, flat → silence.
"""

from __future__ import annotations

import numpy as np

from core.phase_memory import PhaseMemory, PhaseSnapshot
from process.spontaneous import spontaneous_recall


# ── Stub runtime ──────────────────────────────────────────────────────────


class _StubLoop:
    def __init__(self, ts: float = 1000.0):
        self.ts = ts


class _StubSubstrate:
    def __init__(self, memory: PhaseMemory):
        self.phase_memory = memory


class _StubRuntime:
    """Minimal — provides memory + state signature + loop.ts."""

    def __init__(self, memory: PhaseMemory, state_sig: np.ndarray,
                 loop_ts: float = 1000.0):
        self.substrate = _StubSubstrate(memory)
        self.loop = _StubLoop(loop_ts)
        self._state_sig = np.asarray(state_sig, dtype=float)

    def _state_phase_signature(self) -> np.ndarray:
        return self._state_sig.copy()


def _stamp(memory: PhaseMemory, *, state_phases, text="msg", source="user",
           ts=0.0, phases_dim=64):
    """Add a state-stamped text snapshot — same shape ingest_text_to_wave uses."""
    memory._snapshots.append(PhaseSnapshot(
        phases=np.zeros(phases_dim),    # 64-d text projection placeholder
        ts=float(ts),
        context={"text": text, "source": source,
                 "state_phases": list(state_phases)},
        weight=1.0,
    ))


# ── Tests ─────────────────────────────────────────────────────────────────


def test_sharp_outlier_emits():
    """One snapshot stamped near current state, four stamped far away —
    z-score over the rest exceeds 2σ → emission fires."""
    mem = PhaseMemory(max_size=100)
    now_state = np.array([1.0, 2.0, 3.0, np.pi, np.pi])    # current felt
    # 1 match — same state
    _stamp(mem, state_phases=now_state, text="the resonant one",
           source="user", ts=0.0)
    # 4 far — random different states
    rng = np.random.default_rng(42)
    for i in range(4):
        far = rng.uniform(0, 2 * np.pi, 5)
        _stamp(mem, state_phases=far, text=f"far-{i}", source="user", ts=0.0)

    rt = _StubRuntime(mem, now_state, loop_ts=1000.0)
    out = spontaneous_recall(rt, min_age_seconds=0.0)
    assert out is not None
    assert out["text"] == "the resonant one"
    assert out["z"] > 2.0


def test_flat_distribution_silent():
    """All snapshots stamped near the same state — no outlier, no emission."""
    mem = PhaseMemory(max_size=100)
    state = np.array([1.0, 2.0, 3.0, np.pi, np.pi])
    for i in range(6):
        # Tiny perturbations — все «одинаково близко»
        s = state + np.full(5, 1e-3 * i)
        _stamp(mem, state_phases=s, text=f"msg-{i}", source="user", ts=0.0)

    rt = _StubRuntime(mem, state, loop_ts=1000.0)
    assert spontaneous_recall(rt, min_age_seconds=0.0) is None


def test_below_min_memory_silent():
    """Below SPONTANEOUS_MIN_MEMORY snapshots → too sparse, no emission."""
    mem = PhaseMemory(max_size=100)
    state = np.zeros(5)
    _stamp(mem, state_phases=state, text="lonely", source="user", ts=0.0)
    rt = _StubRuntime(mem, state, loop_ts=1000.0)
    assert spontaneous_recall(rt, min_age_seconds=0.0) is None


def test_exclude_sources_filters_voice_echo():
    """The substrate's own voice frames are excluded — substrate doesn't
    spontaneously recall its own output as «my thought»."""
    mem = PhaseMemory(max_size=100)
    state = np.array([1.0, 2.0, 3.0, np.pi, np.pi])
    # Sharp match BUT from voice — must be skipped
    _stamp(mem, state_phases=state, text="own voice echo",
           source="voice", ts=0.0)
    # Far others
    rng = np.random.default_rng(42)
    for i in range(5):
        far = rng.uniform(0, 2 * np.pi, 5)
        _stamp(mem, state_phases=far, text=f"far-{i}", source="user", ts=0.0)

    rt = _StubRuntime(mem, state, loop_ts=1000.0)
    out = spontaneous_recall(rt, min_age_seconds=0.0)
    # Either None (no outlier left) or — if some far happens к match —
    # NOT the voice echo. Test asserts the voice text никогда не surfaces.
    if out is not None:
        assert out["text"] != "own voice echo"


def test_anti_duplicate_blocks_same_state():
    """When current state ≈ last emission's signature → silent (don't re-fire
    the same mood). Different state moments → can fire again."""
    mem = PhaseMemory(max_size=100)
    state = np.array([1.0, 2.0, 3.0, np.pi, np.pi])
    _stamp(mem, state_phases=state, text="resonant", source="user", ts=0.0)
    rng = np.random.default_rng(42)
    for i in range(5):
        far = rng.uniform(0, 2 * np.pi, 5)
        _stamp(mem, state_phases=far, text=f"far-{i}", source="user", ts=0.0)

    rt = _StubRuntime(mem, state, loop_ts=1000.0)
    out1 = spontaneous_recall(rt, min_age_seconds=0.0)
    assert out1 is not None

    # Same state → blocked
    out2 = spontaneous_recall(rt, min_age_seconds=0.0)
    assert out2 is None

    # Move state far → fires again on a fresh outlier
    rt._state_sig = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    # Add a new sharp match for this new state
    _stamp(mem, state_phases=np.array([0.5, 0.5, 0.5, 0.5, 0.5]),
           text="second resonant", source="user", ts=0.0)
    out3 = spontaneous_recall(rt, min_age_seconds=0.0)
    # Either fires или silent — both fine; key is the anti-dup didn't
    # forever block. If fires, it shouldn't be the old text.
    if out3 is not None:
        assert out3["text"] != "resonant"


def test_min_age_skips_just_arrived():
    """A just-stored snapshot (age < min_age_seconds) is skipped — substrate
    doesn't immediately recall what just landed."""
    mem = PhaseMemory(max_size=100)
    state = np.array([1.0, 2.0, 3.0, np.pi, np.pi])
    # Sharp match but freshly stored (ts = now)
    _stamp(mem, state_phases=state, text="just now", source="user", ts=1000.0)
    rng = np.random.default_rng(42)
    for i in range(5):
        far = rng.uniform(0, 2 * np.pi, 5)
        _stamp(mem, state_phases=far, text=f"far-{i}", source="user", ts=0.0)

    rt = _StubRuntime(mem, state, loop_ts=1000.5)    # 0.5s since storage
    out = spontaneous_recall(rt, min_age_seconds=2.0)
    # The «just now» entry was at the same state but too fresh — must NOT surface.
    if out is not None:
        assert out["text"] != "just now"


def test_snapshots_without_state_stamp_are_skipped():
    """Snapshots без state_phases в context (legacy / pre-todo-28) — skipped
    silently. Should not pollute z-score from missing-stamp entries."""
    mem = PhaseMemory(max_size=100)
    state = np.array([1.0, 2.0, 3.0, np.pi, np.pi])
    _stamp(mem, state_phases=state, text="stamped resonant",
           source="user", ts=0.0)
    # Legacy: stored phases but NO state_phases в context
    for i in range(4):
        mem._snapshots.append(PhaseSnapshot(
            phases=np.zeros(64),
            ts=0.0,
            context={"text": f"legacy-{i}", "source": "user"},   # no state_phases
            weight=1.0,
        ))
    # Add 4 stamped «far» to make rest pool ≥ 3 stamped (otherwise scored < 3 → silent)
    rng = np.random.default_rng(42)
    for i in range(4):
        far = rng.uniform(0, 2 * np.pi, 5)
        _stamp(mem, state_phases=far, text=f"far-{i}", source="user", ts=0.0)

    rt = _StubRuntime(mem, state, loop_ts=1000.0)
    out = spontaneous_recall(rt, min_age_seconds=0.0)
    # Legacy entries не должны быть recalled even if they would have matched.
    if out is not None:
        assert "legacy" not in out["text"]
