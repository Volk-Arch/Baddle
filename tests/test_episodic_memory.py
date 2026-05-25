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
