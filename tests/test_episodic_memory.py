"""Episodic text memory (V1 restore) — committed dialogue is stored at higher phase
dim WITH a felt-state stamp; recall surfaces «this came up when I felt X»."""
from api.runtime import Runtime
from process.chat import ingest_text_to_wave
from process.llm_gateway import _wave_resonance_lines
from adapters.phase_text import TEXT_PHASE_DIM


def test_text_snapshots_higher_dim_and_felt_stamped():
    rt = Runtime(auto_load=False)
    rt.loop.state.aux[0] = 0.5   # pleasant felt state at store time
    ingest_text_to_wave(
        rt,
        "Сегодня отличный прогресс. Волновая память ожила. Это приятно осознавать.",
        source="user",
    )
    felt = [s for s in rt.substrate.phase_memory._snapshots
            if (s.context or {}).get("felt")]
    assert felt, "no felt-stamped text snapshot stored"
    s0 = felt[0]
    assert s0.phases.shape[0] == TEXT_PHASE_DIM      # higher-d, not the old 8
    assert s0.context["felt"]["valence"] == 0.5      # the moment's valence bound in
    assert "named_state" in s0.context["felt"]


def test_recall_surfaces_the_felt_stamp():
    rt = Runtime(auto_load=False)
    rt.loop.state.aux[0] = 0.5
    ingest_text_to_wave(
        rt,
        "Волновая память про прогресс. Конус резонирует ярко. Состояние ясно осознаётся.",
        source="user",
    )
    lines = _wave_resonance_lines(
        "прогресс волновой памяти", rt, rt.substrate, rt.text_encoder,
        top_k=3, min_similarity=-1.0,
    )
    assert lines, "no resonance lines surfaced"
    assert any("тогда:" in ln for ln in lines)       # episodic stamp shown to the LLM


def test_parse_time_filter_tod_and_date():
    from process.search_memory import _parse_time_filter
    assert 8 in _parse_time_filter("что я говорил утром")["hours"]
    assert 19 in _parse_time_filter("вечером было")["hours"]
    assert _parse_time_filter("просто вопрос") is None
    tf = _parse_time_filter("что было вчера")
    assert "since" in tf and "until" in tf


def test_snap_in_time_filters_by_felt_stamp():
    from types import SimpleNamespace
    from process.search_memory import _snap_in_time
    morning = SimpleNamespace(context={"felt": {"hour": 8, "wall_ts": 1000.0}})
    evening = SimpleNamespace(context={"felt": {"hour": 20, "wall_ts": 2000.0}})
    tf = {"hours": set(range(5, 12))}
    assert _snap_in_time(morning, tf)
    assert not _snap_in_time(evening, tf)
    # date window
    assert _snap_in_time(morning, {"since": 500.0, "until": 1500.0})
    assert not _snap_in_time(evening, {"since": 500.0, "until": 1500.0})


def test_state_resonance_ranks_by_felt_closeness():
    from process.search_memory import state_resonant_memories
    rt = Runtime(auto_load=False)
    rt.loop.state.aux[0] = -0.6                       # heavy mood at store
    ingest_text_to_wave(rt, "Было тяжело и тревожно в тот момент.", source="user")
    rt.loop.state.aux[0] = 0.6                        # pleasant mood at store
    ingest_text_to_wave(rt, "А потом стало радостно и совсем легко.", source="user")
    rt.loop.state.aux[0] = -0.55                      # now I feel heavy again
    res = state_resonant_memories(rt, top_k=2)
    assert res, "no state-resonant memories"
    assert "тяжело" in res[0]["text"]                # the heavy memory surfaces first
