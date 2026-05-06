"""W16.2 — analogy injection layer tests.

Покрывает:
  - QUESTIONS library structure (target_state из 8-region map)
  - pick_analogy (rate limiting, axis routing)
  - _resonance_score (dismissive/length/markers)
  - apply_response (chem blend, log entry)
  - 3 detectors (empty_state / axis_mismatch / phase_mismatch)
  - POST /analogy/answer endpoint round-trip
"""
from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

import pytest

from src.substrate.rgk import РГК
from src.substrate.user_state_map import _STATES
from src.transfer.analogies import (
    QUESTIONS,
    Question,
    pick_analogy,
    apply_response,
    apply_response_async,
    get_question,
    _resonance_score,
    _cosine_sim,
    _target_seed_text,
    can_emit,
    mark_emitted,
    questions_for_deficit,
    _LAST_EMITTED,
    _LAST_EMITTED_KEY,
    _DAILY_COUNT,
    _TARGET_EMB_CACHE,
    MAX_PROBES_PER_DAY,
)


@pytest.fixture(autouse=True)
def _reset_rate_limit_state(monkeypatch, tmp_path):
    """Каждый тест начинает с чистым rate-limit state + temp log file +
    очищенным target embedding cache. По умолчанию api_get_embedding мокаем
    в empty list — это форсит fallback на length-based scoring (старое
    поведение). Embedding-specific tests сами override этот mock."""
    _LAST_EMITTED.clear()
    _LAST_EMITTED_KEY.clear()
    _DAILY_COUNT.clear()
    _TARGET_EMB_CACHE.clear()
    log_file = tmp_path / "analogies_log.jsonl"
    monkeypatch.setattr("src.transfer.analogies.ANALOGIES_LOG_FILE", log_file)
    # JsonlStore primitive держит свою копию path — патчим тоже (Crystal
    # Pass 2026-05-01 pattern, см. conftest.py).
    from src.transfer import analogies as _analogies
    monkeypatch.setattr(_analogies._store, "path", log_file)
    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", lambda text: [])
    yield log_file


# ── Question library ────────────────────────────────────────────────────────

def test_questions_target_states_valid():
    """Каждый question.target_state_key должен быть валидным ключом 8-region."""
    valid_keys = {entry[0] for entry in _STATES}
    for q in QUESTIONS:
        assert q.target_state_key in valid_keys, \
            f"Question {q.key} → invalid state {q.target_state_key}"


def test_questions_have_unique_keys():
    keys = [q.key for q in QUESTIONS]
    assert len(keys) == len(set(keys))


def test_questions_cover_all_5_axes():
    """Axis-mismatch вопросы должны покрывать все 5 chem-axes."""
    axis_kinds = {q.deficit_kind for q in QUESTIONS if q.deficit_kind.startswith("axis_")}
    expected = {
        "axis_dopamine_gain",
        "axis_serotonin_hysteresis",
        "axis_norepinephrine_aperture",
        "axis_acetylcholine_plasticity",
        "axis_gaba_damping",
    }
    assert axis_kinds == expected


def test_questions_for_deficit_filters():
    empty = questions_for_deficit("empty")
    assert len(empty) >= 4
    for q in empty:
        assert q.deficit_kind == "empty"


# ── Resonance scoring ──────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("",                     0.0),
    ("ок",                    0.0),     # < 5 chars
    ("просто",                0.3),     # 6 chars
    ("я хочу что-то понять",  0.3),     # 19 chars (< 30)
    ("я хочу разобраться с этим проектом сейчас", 0.5),  # 41 chars (30..80)
    ("a" * 100,                0.8),     # long
    ("не знаю",               0.0),     # dismissive short
    ("не знаю, реально не понимаю что вообще происходит", 0.2),  # dismissive but long
])
def test_resonance_score(text, expected):
    assert _resonance_score(text) == expected


# ── apply_response: chem blend ──────────────────────────────────────────────

def test_apply_response_blends_chem():
    """High-engagement answer → chem сдвигается к target_state."""
    r = РГК()
    # User in apathy: low DA
    r.user.gain.value = 0.2
    r.user.plasticity.value = 0.3

    q = get_question("empty_important")  # target = flow (high DA, high ACh)
    text = "хочу разобраться что для меня действительно важно сейчас"
    result = apply_response(q, text, r)

    assert result["accepted"] is True
    assert result["target_state"] == "flow"
    # DA должен подрасти к flow.da=0.70 (но не до конца — alpha=0.75)
    assert r.user.gain.value > 0.2
    assert r.user.gain.value < 0.70
    # ACh тоже должен подрасти к flow.ach=0.70
    assert r.user.plasticity.value > 0.3


def test_apply_response_skips_when_not_accepted():
    """Resonance < 0.3 → нет blend (dismissive/empty answer)."""
    r = РГК()
    before_da = r.user.gain.value = 0.4

    q = get_question("empty_important")
    result = apply_response(q, "не знаю", r)

    assert result["accepted"] is False
    assert r.user.gain.value == before_da   # без change


def test_apply_response_writes_log(tmp_path, monkeypatch):
    """answer event пишется в jsonl с before/after axes."""
    log_file = tmp_path / "log.jsonl"
    monkeypatch.setattr("src.transfer.analogies.ANALOGIES_LOG_FILE", log_file)
    from src.transfer import analogies as _analogies
    monkeypatch.setattr(_analogies._store, "path", log_file)

    r = РГК()
    q = get_question("empty_ideal_day")
    apply_response(q, "хочу больше времени с семьёй и любимое дело", r)

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    answer_events = [json.loads(l) for l in lines if json.loads(l).get("event") == "answer"]
    assert len(answer_events) == 1
    e = answer_events[0]
    assert e["question_key"] == "empty_ideal_day"
    assert "axes_before" in e and "axes_after" in e
    assert "resonance" in e


# ── apply_response_async (TD #3 — optimistic + background blend) ────────


def test_apply_response_async_returns_immediately(_reset_rate_limit_state):
    """Sync path возвращает estimated state с background=True flag."""
    r = РГК()
    q = get_question("empty_important")
    result = apply_response_async(q, "достаточно длинное сообщение про важное", r)

    assert result["background"] is True
    assert result["axes_updated"] == []
    assert result["axes_after"] == {}
    # Length-based fast estimate accepts (>= 0.3 для длины 30+)
    assert result["accepted"] is True
    assert result["target_state"] == "flow"
    assert "da" in result["axes_before"]


def test_apply_response_async_doesnt_block_on_embedding_api(monkeypatch):
    """Main thread не ждёт ~2-3s embedding API. Fast estimate возвращается
    < 0.5s даже когда api_get_embedding emulates 2s latency."""
    import time
    embedding_calls = []

    def slow_embedding(text):
        embedding_calls.append(text)
        time.sleep(2.0)
        return [0.1] * 8

    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", slow_embedding)

    r = РГК()
    q = get_question("empty_important")
    t0 = time.time()
    result = apply_response_async(q, "длинное достаточное сообщение", r)
    elapsed = time.time() - t0

    assert elapsed < 0.5, f"main thread blocked: {elapsed:.2f}s"
    assert result["background"] is True


def test_apply_response_async_background_writes_log(_reset_rate_limit_state):
    """Daemon thread eventually calls apply_response → log entry."""
    import time
    log_file = _reset_rate_limit_state
    r = РГК()
    q = get_question("empty_important")
    apply_response_async(q, "длинное сообщение про мотивацию и желания", r)

    # Wait для daemon thread (mocked api_get_embedding → fast)
    deadline = time.time() + 5.0
    while time.time() < deadline:
        if log_file.exists() and log_file.read_text(encoding="utf-8").strip():
            break
        time.sleep(0.05)

    assert log_file.exists()
    lines = [
        json.loads(l) for l in log_file.read_text(encoding="utf-8").strip().split("\n")
    ]
    answer_events = [e for e in lines if e.get("event") == "answer"]
    assert len(answer_events) == 1
    assert answer_events[0]["question_key"] == "empty_important"


def test_apply_response_async_background_blends_chem(_reset_rate_limit_state):
    """Background applies real blend в rgk.user после async return."""
    import time
    r = РГК()
    r.user.gain.value = 0.2
    r.user.plasticity.value = 0.3
    q = get_question("empty_important")  # target = flow (high DA, high ACh)
    apply_response_async(q, "хочу разобраться что для меня важно сейчас", r)

    deadline = time.time() + 5.0
    while time.time() < deadline:
        if r.user.gain.value > 0.21:  # blend visible
            break
        time.sleep(0.05)

    # Background нагнал — chem moved toward flow
    assert r.user.gain.value > 0.2
    assert r.user.plasticity.value > 0.3


# ── Rate limiting ───────────────────────────────────────────────────────────

def test_rate_limit_same_deficit_24h():
    """Один и тот же deficit_kind не повторяется в 24-часовом окне."""
    q1 = pick_analogy("empty", now=1000)
    assert q1 is not None
    mark_emitted(q1, now=1000)

    # 1 час спустя — same deficit blocked
    q2 = pick_analogy("empty", now=1000 + 3600)
    assert q2 is None

    # 25 часов спустя — снова можно
    q3 = pick_analogy("empty", now=1000 + 25 * 3600)
    assert q3 is not None


def test_rate_limit_daily_cap_blocks_third():
    """Daily cap = 2: третий probe в день блокируется."""
    now = 1000
    q1 = pick_analogy("empty", now=now)
    mark_emitted(q1, now=now)
    q2 = pick_analogy("phase", now=now)
    mark_emitted(q2, now=now)
    # Третий — должен быть None даже на новом deficit
    q3 = pick_analogy("axis", now=now, axis_name="dopamine_gain")
    assert q3 is None


def test_can_emit_initial():
    """Чистый state — все deficit kinds могут эмитить."""
    assert can_emit("empty") is True
    assert can_emit("phase") is True
    assert can_emit("axis_dopamine_gain") is True


# ── pick_analogy axis routing ──────────────────────────────────────────────

def test_pick_analogy_axis_routes_correctly():
    q = pick_analogy("axis", axis_name="dopamine_gain")
    assert q is not None
    assert q.deficit_kind == "axis_dopamine_gain"


def test_pick_analogy_unknown_deficit_returns_none():
    q = pick_analogy("nonexistent_kind")
    assert q is None


# ── Detectors ──────────────────────────────────────────────────────────────

def _build_ctx(rgk: РГК, now: float = 1000):
    """Минимальный DetectorContext для probe детекторов."""
    from src.process.detectors import DetectorContext
    loop = MagicMock()
    return DetectorContext(now=now, rgk=rgk, loop=loop, dmn_eligible=True)


def test_detect_empty_state_probe_fires_on_empty():
    """No goals + empty profile → probe."""
    from src.process.detectors import detect_empty_state_probe

    r = РГК()
    ctx = _build_ctx(r)

    with patch("src.storage.goals_store.list_goals", return_value=[]), \
         patch("src.storage.user_profile.load_profile",
               return_value={"categories": {}, "context": {}}):
        sig = detect_empty_state_probe(ctx)
    assert sig is not None
    assert sig.type == "analogy_probe"
    assert sig.content["card"]["deficit_kind"] == "empty"


def test_detect_empty_state_probe_skips_with_goals():
    from src.process.detectors import detect_empty_state_probe

    r = РГК()
    ctx = _build_ctx(r)

    with patch("src.storage.goals_store.list_goals",
               return_value=[{"id": "g1", "text": "foo"}]):
        sig = detect_empty_state_probe(ctx)
    assert sig is None


def test_detect_axis_mismatch_probe_fires():
    """sync_error_wave.max_value > 0.4 → probe для max_axis."""
    from src.process.detectors import detect_axis_mismatch_probe

    r = РГК()
    ctx = _build_ctx(r)

    with patch.object(r, "sync_error_wave", return_value={
        "max_value": 0.5,
        "max_axis": "dopamine_gain",
        "axes": {},
    }):
        sig = detect_axis_mismatch_probe(ctx)
    assert sig is not None
    assert sig.type == "analogy_probe"
    assert sig.content["card"]["deficit_kind"] == "axis_dopamine_gain"


def test_detect_axis_mismatch_skips_below_threshold():
    from src.process.detectors import detect_axis_mismatch_probe

    r = РГК()
    ctx = _build_ctx(r)

    with patch.object(r, "sync_error_wave", return_value={
        "max_value": 0.3, "max_axis": "dopamine_gain", "axes": {},
    }):
        sig = detect_axis_mismatch_probe(ctx)
    assert sig is None


def test_detect_phase_mismatch_fires_at_2():
    from src.process.detectors import detect_phase_mismatch_probe

    r = РГК()
    ctx = _build_ctx(r)

    with patch.object(r, "phase_per_axis", return_value={
        "_mismatch_count": 2, "_snapshot_age_s": 60.0,
    }):
        sig = detect_phase_mismatch_probe(ctx)
    assert sig is not None
    assert sig.content["card"]["deficit_kind"] == "phase"


def test_detect_phase_mismatch_skips_at_1():
    from src.process.detectors import detect_phase_mismatch_probe

    r = РГК()
    ctx = _build_ctx(r)

    with patch.object(r, "phase_per_axis", return_value={
        "_mismatch_count": 1, "_snapshot_age_s": 60.0,
    }):
        sig = detect_phase_mismatch_probe(ctx)
    assert sig is None


# ── Round-robin ───────────────────────────────────────────────────────────

def test_round_robin_picks_next_question():
    """Empty state имеет 4 questions. После emit q1, через 24+ч pick должен
    дать q2, не q1."""
    empty_qs = questions_for_deficit("empty")
    assert len(empty_qs) >= 2
    q1, q2 = empty_qs[0], empty_qs[1]

    # First emit
    picked1 = pick_analogy("empty", now=1000)
    mark_emitted(picked1, now=1000)
    assert picked1.key == q1.key

    # 25 часов спустя — round-robin к next
    picked2 = pick_analogy("empty", now=1000 + 25 * 3600)
    assert picked2.key == q2.key


def test_round_robin_wraps_around():
    """После последнего question возвращаемся к первому."""
    empty_qs = questions_for_deficit("empty")
    n = len(empty_qs)
    now = 1000
    keys_emitted = []
    for i in range(n + 1):
        q = pick_analogy("empty", now=now)
        keys_emitted.append(q.key)
        mark_emitted(q, now=now)
        now += 25 * 3600  # 25h later, past cooldown
    # После n emits возвращаемся к первому
    assert keys_emitted[0] == keys_emitted[n]


# ── New detectors: valence + physical ─────────────────────────────────────

def test_detect_valence_drift_fires_when_negative():
    from src.process.detectors import detect_valence_drift_probe

    r = РГК()
    r.valence.value = -0.4
    ctx = _build_ctx(r)

    sig = detect_valence_drift_probe(ctx)
    assert sig is not None
    assert sig.content["card"]["deficit_kind"] == "valence"


def test_detect_valence_drift_skips_at_neutral():
    from src.process.detectors import detect_valence_drift_probe

    r = РГК()
    r.valence.value = 0.1
    ctx = _build_ctx(r)

    sig = detect_valence_drift_probe(ctx)
    assert sig is None


def test_detect_physical_strain_fires_all_conditions():
    """NE high + HRV low + capacity pressure ≥ 0.66 → physical strain probe."""
    from src.process.detectors import detect_physical_strain_probe

    r = РГК()
    r.user.aperture.value = 0.85   # NE high
    r.hrv_coherence = 0.3          # HRV low
    ctx = _build_ctx(r)

    # Slice 1 alignment: detector reads pressure (continuous decision layer),
    # не zone label.
    with patch.object(r, "project", return_value={"pressure": 0.8}):
        sig = detect_physical_strain_probe(ctx)
    assert sig is not None
    assert sig.content["card"]["deficit_kind"] == "physical"


def test_detect_physical_strain_skips_partial():
    """Без всех 3 conditions → None."""
    from src.process.detectors import detect_physical_strain_probe

    r = РГК()
    r.user.aperture.value = 0.85
    r.hrv_coherence = 0.3
    ctx = _build_ctx(r)

    # Capacity pressure low (зона была бы green) — fail condition
    with patch.object(r, "project", return_value={"pressure": 0.2}):
        sig = detect_physical_strain_probe(ctx)
    assert sig is None


def test_detect_physical_strain_skips_no_hrv():
    """Без HRV (coherence=None) → None."""
    from src.process.detectors import detect_physical_strain_probe

    r = РГК()
    r.user.aperture.value = 0.85
    r.hrv_coherence = None
    ctx = _build_ctx(r)

    sig = detect_physical_strain_probe(ctx)
    assert sig is None


# ── Embedding-based resonance ─────────────────────────────────────────────

def test_cosine_sim_basics():
    assert _cosine_sim([1, 0], [1, 0]) == 1.0
    assert _cosine_sim([1, 0], [0, 1]) == 0.0
    assert abs(_cosine_sim([1, 1], [1, 0]) - 0.7071) < 0.01
    assert _cosine_sim([], [1]) == 0.0
    assert _cosine_sim([0, 0], [1, 1]) == 0.0


def test_target_seed_text_combines_label_and_advice():
    # explore region: label="Исследование", advice="Любопытство, аналогии..."
    seed = _target_seed_text("explore")
    assert "Исследование" in seed
    assert "Любопытство" in seed


def test_target_seed_text_unknown_returns_empty():
    assert _target_seed_text("nonexistent") == ""


def test_resonance_embedding_high_similarity(monkeypatch):
    """Когда user_emb близок к target_seed_emb → высокий resonance."""
    target_vec = [1.0, 0.0, 0.0]
    user_vec   = [0.95, 0.05, 0.0]   # very close

    def fake_embed(text):
        # Если text содержит "Поток" — это target seed; иначе — user answer
        if "Поток" in text or "Optim" in text:
            return target_vec
        return user_vec

    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", fake_embed)
    score = _resonance_score("ясно вижу куда двигаться, всё на месте, фокус есть",
                              target_state_key="flow")
    # cos_sim(user_vec, target_vec) ≈ 0.998, but capped at 0.9
    assert score == pytest.approx(0.9, abs=0.05)


def test_resonance_embedding_orthogonal(monkeypatch):
    """Когда user_emb перпендикулярен target_seed_emb → 0."""
    def fake_embed(text):
        if "Поток" in text:
            return [1.0, 0.0]
        return [0.0, 1.0]

    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", fake_embed)
    score = _resonance_score("совсем не то, другая тема", target_state_key="flow")
    assert score == 0.0


def test_resonance_embedding_negative_clamped(monkeypatch):
    """Cos_sim < 0 → clamp к 0 (не negative resonance)."""
    def fake_embed(text):
        if "Поток" in text:
            return [1.0, 0.0]
        return [-1.0, 0.0]   # cos_sim = -1

    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", fake_embed)
    score = _resonance_score("какой-то противоположный смысл", target_state_key="flow")
    assert score == 0.0


def test_resonance_embedding_fallback_on_api_failure(monkeypatch):
    """API возвращает [] → fallback на length-based."""
    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", lambda t: [])
    # 35 chars → length-based бы дал 0.5
    score = _resonance_score("a" * 35, target_state_key="flow")
    assert score == 0.5


def test_resonance_engagement_gate_blocks_dismissive(monkeypatch):
    """Dismissive markers → 0.2 cap, embedding не вызывается."""
    called = {"count": 0}
    def fake_embed(text):
        called["count"] += 1
        return [1.0]

    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", fake_embed)
    score = _resonance_score("не знаю что вообще ответить, кажется без разницы",
                              target_state_key="flow")
    assert score == 0.2
    # Embedding не должно было даже запрашиваться — engagement gate сработал first
    assert called["count"] == 0


def test_resonance_engagement_gate_blocks_short(monkeypatch):
    """len < 5 → 0.0, embedding не вызывается."""
    called = {"count": 0}
    monkeypatch.setattr("src.llm.api_backend.api_get_embedding",
                          lambda t: (called.__setitem__("count", called["count"] + 1) or [1]))
    score = _resonance_score("ok", target_state_key="flow")
    assert score == 0.0
    assert called["count"] == 0


def test_resonance_target_cache_avoids_repeat_target_calls(monkeypatch):
    """Target seed embedding кэшируется — не пересчитывается между calls."""
    call_log = []
    def fake_embed(text):
        call_log.append(text[:10])
        return [1.0, 0.0]

    monkeypatch.setattr("src.llm.api_backend.api_get_embedding", fake_embed)
    # First call для flow target — должен embed target seed + user answer
    _resonance_score("первое сообщение длинное", target_state_key="flow")
    n1 = len(call_log)
    # Second call — target уже кэширован, только user answer embedded
    _resonance_score("второе сообщение длинное", target_state_key="flow")
    n2 = len(call_log)
    assert n2 - n1 == 1   # только user answer


def test_apply_response_uses_target_state(monkeypatch):
    """apply_response передаёт question.target_state_key в _resonance_score."""
    captured = {}
    def fake_score(text, target_state_key=None):
        captured["target"] = target_state_key
        captured["text"] = text
        return 0.5

    monkeypatch.setattr("src.transfer.analogies._resonance_score", fake_score)
    r = РГК()
    q = get_question("axis_da_low")   # target_state_key = "flow"
    apply_response(q, "длинный ответ про мотивацию и желания", r)

    assert captured["target"] == "flow"
