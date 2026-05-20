"""maybe_reflect_on_day — gating + materialization logic (stub runtime).

Day-journal = substrate's «дни не вышли» end-of-day reflection. Tested with
a stub runtime so no sentence-transformer load (per test discipline). Time-
of-day gate driven via the `now` param.
"""

import datetime as _dt

from process.introspection import maybe_reflect_on_day, _DAY_JOURNAL_MIN_SAMPLES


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
    energy = 0.5


class _StubTextEncoder:
    def __init__(self):
        self.created = []

    def to_graph_node(self, graph, text, node_type=None, topic=None,
                      confidence=None, extras=None):
        nid = len(self.created) + 1
        self.created.append({
            "id": nid, "text": text, "type": node_type,
            "topic": topic, "extras": extras or {},
        })
        return nid


class _StubLoop:
    ts = 1000.0
    state = object()


class _StubRuntime:
    def __init__(self, entry, *, llm_active=True, defer=False,
                 ev_days=None, resp="Тяжёлый день, ничего не сложилось."):
        self.daily_chem_log = _StubDailyChemLog(entry)
        self.event_compressor = _StubEventCompressor(ev_days)
        self.llm_gateway = _StubLLM(resp)
        self.cognition_load = _StubCognitionLoad(defer)
        self.substrate = _StubSubstrate()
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


def test_fires_on_low_valence_day():
    rt = _StubRuntime(_entry(_TODAY, valence_mean=-0.1))
    nid = maybe_reflect_on_day(rt, now=_EVENING)
    assert nid == 1
    node = rt.text_encoder.created[0]
    assert node["type"] == "meta_reflection"
    assert node["topic"] == "day_journal"
    assert node["extras"]["via"] == "day_journal"
    assert node["extras"]["date"] == _TODAY
    # marker set + event emitted
    assert rt._last_day_journal_date == _TODAY
    assert rt.events and rt.events[0][0] == "day_journal"


def test_skips_good_day():
    rt = _StubRuntime(_entry(_TODAY, valence_mean=0.2))
    assert maybe_reflect_on_day(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0  # no LLM spent on a good day


def test_skips_thin_day():
    rt = _StubRuntime(_entry(_TODAY, sample_count=_DAY_JOURNAL_MIN_SAMPLES - 1))
    assert maybe_reflect_on_day(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0


def test_skips_outside_evening():
    rt = _StubRuntime(_entry(_TODAY))
    midday = _dt.datetime(2026, 5, 20, 14, 0)
    assert maybe_reflect_on_day(rt, now=midday) is None
    assert rt.llm_gateway.calls == 0


def test_once_per_day():
    rt = _StubRuntime(_entry(_TODAY))
    assert maybe_reflect_on_day(rt, now=_EVENING) == 1
    # second call same day — marker blocks it, no second LLM call
    assert maybe_reflect_on_day(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 1


def test_skips_when_llm_inactive():
    rt = _StubRuntime(_entry(_TODAY), llm_active=False)
    assert maybe_reflect_on_day(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0


def test_skips_when_overloaded():
    rt = _StubRuntime(_entry(_TODAY), defer=True)
    assert maybe_reflect_on_day(rt, now=_EVENING) is None
    assert rt.llm_gateway.calls == 0


def test_event_context_folds_in():
    ev = [{
        "date": _TODAY,
        "events_by_kind": {"dissonance": 4},
        "interventions_by_reason": {"4f_flight": 2, "4f_freeze": 1},
    }]
    rt = _StubRuntime(_entry(_TODAY), ev_days=ev)
    nid = maybe_reflect_on_day(rt, now=_EVENING)
    assert nid == 1
    # the prompt the substrate saw is grounded in the day's rough events
    prompt = rt.llm_gateway.last_prompt
    assert "сбивался (4)" in prompt
    assert "бросал начатое (2)" in prompt
    assert "замирал (1)" in prompt
