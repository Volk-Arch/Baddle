"""maybe_rephrase_stale — autonomous rephrase of a dormant node (stub runtime,
real ActionGraph). baddle revisits an old node it hasn't touched in a while and
rephrases it (same meaning, fresh surface)."""

import datetime as _dt
import time as _time

import process.introspection as ins
from memory.graph import ActionGraph


class _LLM:
    def __init__(self, resp="переформулированная мысль"):
        self.resp = resp
        self.calls = 0

    def chat(self, **kw):
        self.calls += 1
        return self.resp


class _Enc:
    def encode(self, text):
        return [0.1, 0.2, 0.3]


class _Cog:
    def __init__(self, defer=False):
        self._defer = defer

    def should_defer_llm(self, ts, energy=0.5):
        return self._defer


class _Sub:
    energy = 0.5


class _Loop:
    ts = 1000.0
    state = object()


class _RT:
    def __init__(self, *, llm=True, defer=False):
        self.graph = ActionGraph()
        self.llm_gateway = _LLM()
        self.text_encoder = _Enc()
        self.cognition_load = _Cog(defer)
        self.substrate = _Sub()
        self.loop = _Loop()
        self._llm = llm
        self.events = []

    def _llm_active(self):
        return self._llm

    def _emit_event(self, kind, payload):
        self.events.append((kind, payload))


def _old_iso(hours):
    return (_dt.datetime.now(_dt.timezone.utc)
            - _dt.timedelta(hours=hours)).isoformat()


def _add(rt, text="старая мысль", node_type="scout_seed", age_h=10, conf=0.5):
    nid = rt.graph.add_node(text, node_type=node_type, confidence=conf,
                            embedding=[0.0, 1.0])
    rt.graph.get_node(nid).created_at = _old_iso(age_h)
    return nid


def test_rephrases_oldest_dormant_node():
    rt = _RT()
    nid = _add(rt, "старая мысль", age_h=10)
    out = ins.maybe_rephrase_stale(rt)
    assert out == nid
    n = rt.graph.get_node(nid)
    assert n.text == "переформулированная мысль"
    assert "старая мысль" in n.extras.get("rephrase_history", [])
    assert n.extras.get("rephrased_ts")
    assert rt.events and rt.events[0][0] == "rephrase"


def test_skips_fresh_node():
    rt = _RT()
    _add(rt, age_h=1)                      # younger than _REPHRASE_MIN_AGE
    assert ins.maybe_rephrase_stale(rt) is None
    assert rt.llm_gateway.calls == 0


def test_skips_recently_rephrased_node():
    rt = _RT()
    nid = _add(rt, age_h=10)
    rt.graph.get_node(nid).extras["rephrased_ts"] = _time.time()  # just touched
    assert ins.maybe_rephrase_stale(rt) is None
    assert rt.llm_gateway.calls == 0


def test_rt_cooldown_blocks_second():
    rt = _RT()
    _add(rt, "первая", age_h=10)
    assert ins.maybe_rephrase_stale(rt) is not None
    _add(rt, "вторая", age_h=10)
    assert ins.maybe_rephrase_stale(rt) is None      # 2h rt-cooldown


def test_skips_when_llm_inactive():
    rt = _RT(llm=False)
    _add(rt, age_h=10)
    assert ins.maybe_rephrase_stale(rt) is None
    assert rt.llm_gateway.calls == 0


def test_skips_when_overloaded():
    rt = _RT(defer=True)
    _add(rt, age_h=10)
    assert ins.maybe_rephrase_stale(rt) is None
    assert rt.llm_gateway.calls == 0


def test_skips_non_rephrasable_type():
    rt = _RT()
    _add(rt, node_type="baddle_response", age_h=10)   # substrate's own reply
    assert ins.maybe_rephrase_stale(rt) is None
    assert rt.llm_gateway.calls == 0


def test_skips_prune_candidate_low_confidence():
    # A node already below the prune confidence floor is left to die — no point
    # spending an LLM call; rephrase refreshes still-valuable dormant thoughts.
    rt = _RT()
    _add(rt, age_h=40, conf=0.1)
    assert ins.maybe_rephrase_stale(rt) is None
    assert rt.llm_gateway.calls == 0


def test_rephrase_preserves_prune_clock():
    # Igor's concern: rephrase must NOT refresh last_accessed, else a rephrased
    # node would look fresh to pruning and never decay/prune.
    rt = _RT()
    nid = _add(rt, age_h=40, conf=0.6)
    node = rt.graph.get_node(nid)
    node.last_accessed = _old_iso(40)             # genuinely old → prune-eligible
    before_la, before_created = node.last_accessed, node.created_at
    assert ins.maybe_rephrase_stale(rt) == nid    # it IS rephrased
    node = rt.graph.get_node(nid)
    assert node.last_accessed == before_la        # but the prune clock is intact
    assert node.created_at == before_created
