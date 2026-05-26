"""maybe_evening_briefing — gating + recap + chat post (stub runtime).

Evening briefing = substrate's end-of-day recap EVERY day (tone by mood). It
writes a meta_reflection node (RAG) and posts a 'briefing' to chat (voice-gated).
Stub runtime so no sentence-transformer load; time-of-day via the `now` param.
"""

import datetime as _dt

from process.introspection import (
    _EVENING_MIN_SAMPLES,
    _evening_recap,
    maybe_evening_briefing,
)


# ── Stubs ──────────────────────────────────────────────────────────────────


class _StubDailyChemLog:
    def __init__(self, entry):
        self._entry = entry

    def recent(self, days=1):
        return [self._entry] if self._entry else []


class _StubEventCompressor:
    def __init__(self, days=None):
        self._days = days or []

    def recent_days(self, days=1):
        return self._days


class _StubLLM:
    def __init__(self, resp="Сегодня всё валилось из рук, так и не въехал."):
        self.resp = resp
        self.calls = 0
        self.last_prompt = None

    def chat(self, **kw):
        self.calls += 1
        self.last_prompt = kw.get("user_message")
        return self.resp


class _StubCognitionLoad:
    def __init__(self, defer=False):
        self._defer = defer

    def should_defer_llm(self, ts, energy=0.5):
        return self._defer


class _StubSubstrate:
    def __init__(self, assertiveness=0.5):
        self.energy = 0.5
        self.assertiveness = assertiveness


class _StubTextEncoder:
    def __init__(self):
        self.created = []

    def to_graph_node(self, graph, text, node_type=None, topic=None,
                      confidence=None, extras=None):
        nid = len(self.created) + 1
        self.created.append({
            "id": nid, "text": text, "type": node_type,
            "topic": topic, "confidence": confidence,
            "extras": extras or {},
        })
        return nid


class _StubLoop:
    ts = 1000.0
    state = object()


class _StubRuntime:
    def __init__(self, entry, *, llm_active=True, defer=False, ev_days=None,
                 resp="Тяжёлый день, ничего не сложилось.", assertiveness=0.5):
        self.daily_chem_log = _StubDailyChemLog(entry)
        self.event_compressor = _StubEventCompressor(ev_days)
        self.llm_gateway = _StubLLM(resp)
        self.cognition_load = _StubCognitionLoad(defer)
        self.substrate = _StubSubstrate(assertiveness)
        self.text_encoder = _StubTextEncoder()
        self.loop = _StubLoop()
        self.graph = object()
        self.events = []
        self._llm = llm_active

    def _llm_active(self):
        return self._llm

    def _emit_event(self, kind, payload):
        self.events.append((kind, payload))


def _entry(date, valence_mean=-0.1, sample_count=50, completed=0,
           energy_mean=0.4, chem_means=None):
    return {
        "date": date,
        "valence_mean": valence_mean,
        "energy_mean": energy_mean,
        "balance_mean": 1.0,
        "chem_means": chem_means or [0.3, 0.6, 0.4, 0.3, 0.6],
        "sample_count": sample_count,
        "completed_count": completed,
    }


_EVENING = _dt.datetime(2026, 5, 20, 22, 0)  # 22:00 — inside evening window
_TODAY = _EVENING.date().isoformat()


# ── Tests ──────────────────────────────────────────────────────────────────


def test_recaps_low_day_and_posts_to_chat():
    rt = _StubRuntime(_entry(_TODAY, valence_mean=-0.1))
    nid = maybe_evening_briefing(rt, now=_EVENING)
    assert nid == 1
    node = rt.text_encoder.created[0]
    assert node["type"] == "meta_reflection"
    assert node["topic"] == "evening_briefing"
    assert node["extras"]["via"] == "evening_briefing"
    assert node["extras"]["low"] is True
    assert rt._last_evening_briefing_date == _TODAY
    assert rt.events and rt.events[0][0] == "briefing"
    assert rt.events[0][1]["when"] == "evening"


def test_recaps_good_day_too():
    # NEW vs the old low-day journal: good days ALSO get a recap (positive tone).
    rt = _StubRuntime(_entry(_TODAY, valence_mean=0.2))
    nid = maybe_evening_briefing(rt, now=_EVENING)
    assert nid == 1
    assert rt.text_encoder.created[0]["extras"]["low"] is False
    assert rt.llm_gateway.calls == 1
    assert "удалось" in rt.llm_gateway.last_prompt   # good-day framing


def test_silent_writes_node_but_no_chat_post():
    rt = _StubRuntime(_entry(_TODAY), assertiveness=0.1)   # silent
    nid = maybe_evening_briefing(rt, now=_EVENING)
    assert nid == 1                     # reflection node still written (RAG)
    assert not rt.events                # but nothing posted to chat


def test_skips_thin_day():
    rt = _StubRuntime(_entry(_TODAY, sample_count=_EVENING_MIN_SAMPLES - 1))
    assert maybe_evening_briefing(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0


def test_skips_outside_evening():
    rt = _StubRuntime(_entry(_TODAY))
    midday = _dt.datetime(2026, 5, 20, 14, 0)
    assert maybe_evening_briefing(rt, now=midday) is None
    assert rt.llm_gateway.calls == 0


def test_once_per_day():
    rt = _StubRuntime(_entry(_TODAY))
    assert maybe_evening_briefing(rt, now=_EVENING) == 1
    assert maybe_evening_briefing(rt, now=_EVENING) is None   # marker blocks
    assert rt.llm_gateway.calls == 1


def test_skips_when_llm_inactive():
    rt = _StubRuntime(_entry(_TODAY), llm_active=False)
    assert maybe_evening_briefing(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0


def test_skips_when_overloaded():
    rt = _StubRuntime(_entry(_TODAY), defer=True)
    assert maybe_evening_briefing(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0


def test_event_context_folds_in():
    ev = [{
        "date": _TODAY,
        "events_by_kind": {"dissonance": 4},
        "interventions_by_reason": {"4f_flight": 2, "4f_freeze": 1},
    }]
    rt = _StubRuntime(_entry(_TODAY), ev_days=ev)
    assert maybe_evening_briefing(rt, now=_EVENING) == 1
    prompt = rt.llm_gateway.last_prompt
    assert "сбивался (4)" in prompt
    assert "бросал начатое (2)" in prompt
    assert "замирал (1)" in prompt


def test_evening_recap_compose_is_gate_free():
    # _evening_recap (used by the manual endpoint) composes without gates.
    rt = _StubRuntime(_entry(_TODAY))
    out = _evening_recap(rt, _entry(_TODAY))
    assert out is not None
    text, meta = out
    assert text and meta["low"] is True


def test_confidence_scales_with_valence_magnitude():
    # Confidence ∝ |valence_mean| · 2 (clamped к 1.0) — the emotional signal
    # magnitude that triggers the recap is the same primitive the recap's
    # weight is proportional к. Replaces the old fixed 0.7.
    rt_wobble = _StubRuntime(_entry(_TODAY, valence_mean=0.1))
    rt_strong = _StubRuntime(_entry(_TODAY, valence_mean=-0.4))
    rt_peak   = _StubRuntime(_entry(_TODAY, valence_mean=0.9))

    maybe_evening_briefing(rt_wobble, now=_EVENING)
    maybe_evening_briefing(rt_strong, now=_EVENING)
    maybe_evening_briefing(rt_peak, now=_EVENING)

    wobble_conf = rt_wobble.text_encoder.created[0]["confidence"]
    strong_conf = rt_strong.text_encoder.created[0]["confidence"]
    peak_conf   = rt_peak.text_encoder.created[0]["confidence"]

    assert wobble_conf == 0.2          # |0.1| * 2
    assert strong_conf == 0.8          # |−0.4| * 2
    assert peak_conf == 1.0            # |0.9| * 2 clamped
    # No more fixed 0.7 на all reflections — the magnitude carries through.
    assert wobble_conf < strong_conf < peak_conf
