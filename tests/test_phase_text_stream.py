"""StreamingPhaseAdapter + Runtime.consume_streaming — V1 per-word flow."""

import numpy as np

from adapters.phase_text_stream import StreamingPhaseAdapter
from adapters.text import TextEncoder


# ── StreamingPhaseAdapter unit tests ──────────────────────────────────


def test_empty_queue_no_pending():
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.2, n_phases=3)
    assert not s.has_pending()
    assert s.current_word is None


def test_push_text_queues_words():
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.2, n_phases=3)
    n = s.push_text("alpha beta gamma")
    assert n == 3
    assert s.queue_size == 3
    assert s.has_pending()


def test_tick_advances_to_first_word():
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.5, n_phases=3)  # 2 ticks/word
    s.push_text("alpha beta")
    p = s.tick()
    assert s.current_word == "alpha"
    assert p.shape == (3,)
    assert (p >= 0).all() and (p <= 2 * np.pi).all()


def test_slerp_continuous_across_word_boundary():
    """Phase shouldn't jump discontinuously at word transitions."""
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.1, n_phases=3)  # 10 ticks/word
    s.push_text("alpha beta")
    phases = [s.tick() for _ in range(20)]
    # Consecutive ticks shouldn't have phase jumps > π/2 в any channel
    # (raised-cosine slerp = smooth at endpoints)
    for i in range(1, len(phases)):
        diff = np.abs(phases[i] - phases[i - 1])
        # Wrap к [0, π]
        diff = np.minimum(diff, 2 * np.pi - diff)
        assert (diff < np.pi / 2).all(), (
            f"Phase jumped at tick {i}: prev={phases[i-1]}, curr={phases[i]}"
        )


def test_at_peak_fires_midword():
    """at_peak true exactly at ticks_per_word // 2."""
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.2, n_phases=3)  # 5 ticks/word
    s.push_text("alpha beta")
    peak_ticks = []
    for i in range(10):
        s.tick()
        if s.at_peak():
            peak_ticks.append((i, s.current_word))
    # Should peak once per word (5 ticks → middle tick 2)
    assert len(peak_ticks) == 2
    assert peak_ticks[0][1] == "alpha"
    assert peak_ticks[1][1] == "beta"


def test_queue_drains_then_pending_false():
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.5, n_phases=3)  # 2 ticks/word
    s.push_text("one two")
    # Drain — 2 words × 2 ticks + 2 ticks for trailing zero-decay slot
    for _ in range(6):
        s.tick()
    assert not s.has_pending()


def test_reset_clears_state():
    enc = TextEncoder()
    s = StreamingPhaseAdapter(enc, words_per_tick=0.2, n_phases=3)
    s.push_text("x y z")
    s.tick()
    s.reset()
    assert not s.has_pending()
    assert s.current_word is None
    assert s.queue_size == 0


# ── Runtime.consume_streaming integration ─────────────────────────────


def test_runtime_consume_streaming_creates_word_snapshots():
    """ingest_book pushes к streaming, consume_streaming creates word snapshots."""
    from api.runtime import Runtime
    rt = Runtime()
    # ingest_book pushes "Привет мир." → 2 words к streaming queue
    rt.ingest_book("Привет мир.", source="t")
    before = len(rt.substrate.phase_memory)
    # 5 ticks per word × 2 words = 10 steps to fully drain
    snaps = rt.consume_streaming(n_steps=10)
    assert snaps >= 2, f"Expected ≥2 word snapshots, got {snaps}"
    word_snaps = [
        s for s in rt.substrate.phase_memory._snapshots
        if s.context.get("kind") == "word"
    ]
    assert len(word_snaps) >= 2
    # Text bound к each word individually
    texts = {s.context.get("text") for s in word_snaps}
    assert "Привет" in texts or any("Привет" in t for t in texts if t)


def test_runtime_consume_streaming_advances_loop_ts():
    """consume_streaming должен advance loop.ts на каждом step."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.ingest_book("одно слово два три четыре.", source="t")
    ts_before = rt.loop.ts
    rt.consume_streaming(n_steps=5)
    assert rt.loop.ts > ts_before


def test_runtime_consume_streaming_changes_couplings_w():
    """Hebbian boost at_peak → W matrix changes."""
    from api.runtime import Runtime
    rt = Runtime()
    w_before = rt.substrate.couplings.w.copy()
    rt.ingest_book("один два три.", source="t")
    rt.consume_streaming(n_steps=15)
    delta = np.abs(rt.substrate.couplings.w - w_before)
    assert delta.mean() > 0, "W unchanged after streaming"


def test_runtime_consume_streaming_noop_when_empty():
    """No queued words → consume returns 0, no error."""
    from api.runtime import Runtime
    rt = Runtime()
    snaps = rt.consume_streaming(n_steps=10)
    assert snaps == 0


def test_runtime_chat_pushes_text_to_streaming():
    """chat() приcoединяет text + response к streaming queue."""
    from api.runtime import Runtime
    rt = Runtime()
    # Chat без LLM — response empty, но user text всё равно pushed
    rt.streaming_adapter.reset()
    before_q = rt.streaming_adapter.queue_size
    try:
        rt.chat("привет мир")
    except Exception:
        pass  # LLM may fail — we just check streaming push happened
    assert rt.streaming_adapter.queue_size > before_q
