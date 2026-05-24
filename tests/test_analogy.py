"""Analogy tuning-fork engine — provenance + phase-portrait resonance +
familiarity ranking (stub runtime, real ActionGraph + real PhaseTextAdapter,
no sentence-transformer load).

The v2 criterion: an analogy is built from the user's OWN well-known nodes
whose phase portrait reproduces the target's. No chem-blend (single resonator).
"""

import hashlib

import numpy as np

import process.analogy as A
from adapters.phase_text import PhaseTextAdapter
from memory.graph import ActionGraph


class _Enc:
    """Deterministic 384-d stub encoder — no sentence-transformer load."""

    def encode(self, text):
        seed = int.from_bytes(
            hashlib.sha1(str(text).encode("utf-8")).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(384)

    def to_graph_node(self, graph, text, node_type="user_message", topic="chat",
                      confidence=0.5, extras=None):
        """Mirror TextEncoder.to_graph_node (encode + add_node) — no ST."""
        emb = self.encode(text)
        return graph.add_node(
            text=text, node_type=node_type, confidence=confidence,
            embedding=emb.tolist(), topic=topic, extras=extras,
        )


class _RT:
    def __init__(self, llm=False):
        self.graph = ActionGraph()
        self.text_encoder = _Enc()
        self._cortical_text_adapter = PhaseTextAdapter(n_phases=8)
        self._llm = llm

    def _llm_active(self):
        return self._llm


def _add(rt, text, node_type="user_message", conf=0.6, emb=None, extras=None):
    if emb is None:
        emb = rt.text_encoder.encode(text)
    return rt.graph.add_node(
        text, node_type=node_type, confidence=conf,
        embedding=np.asarray(emb, dtype=float).tolist(),
        extras=extras,
    )


def test_provenance_excludes_substrate_internal():
    rt = _RT()
    target = "квантовая запутанность"
    temb = rt.text_encoder.encode(target)
    # All three share the target's embedding (resonance 1.0) — only the user's
    # own node may act as a tuning fork.
    _add(rt, "моя работа", node_type="user_message", emb=temb)
    _add(rt, "мысль substrate", node_type="scout_seed", emb=temb)
    _add(rt, "ответ substrate", node_type="baddle_response", emb=temb)
    forks = A.find_tuning_forks(rt, target, top_k=5)
    assert len(forks) == 1
    assert forks[0]["type"] == "user_message"
    assert forks[0]["resonance"] >= 0.999


def test_origin_user_counts_as_known():
    rt = _RT()
    temb = rt.text_encoder.encode("T")
    nid = _add(rt, "цель пользователя", node_type="goal", conf=0.7,
               emb=temb, extras={"origin": "user"})
    forks = A.find_tuning_forks(rt, "T", top_k=5)
    assert any(f["node_id"] == nid for f in forks)


def test_ranks_by_familiarity_when_resonance_tied():
    rt = _RT()
    temb = rt.text_encoder.encode("T")
    _add(rt, "знаю слабее", node_type="user_message", conf=0.5, emb=temb)
    high = _add(rt, "знаю лучше", node_type="book_text", conf=0.95, emb=temb)
    forks = A.find_tuning_forks(rt, "T", top_k=5)
    assert forks[0]["node_id"] == high
    assert forks[0]["familiarity"] > forks[1]["familiarity"]


def test_min_resonance_floor_filters_unrelated():
    rt = _RT()
    temb = rt.text_encoder.encode("T")
    near = _add(rt, "близко", node_type="user_message", emb=temb)  # portrait == target
    far = _add(rt, "совсем другое", node_type="user_message")       # different portrait
    # High floor — only the identical-portrait node reproduces the target.
    forks = A.find_tuning_forks(rt, "T", top_k=5, min_resonance=0.999)
    assert [f["node_id"] for f in forks] == [near]
    # Floor 0 — both surface.
    forks_all = A.find_tuning_forks(rt, "T", top_k=5, min_resonance=0.0)
    assert {f["node_id"] for f in forks_all} == {near, far}


def test_skips_self_and_empty():
    rt = _RT()
    assert A.find_tuning_forks(rt, "", top_k=3) == []

    rt2 = _RT()
    temb = rt2.text_encoder.encode("зеркало")
    _add(rt2, "зеркало", node_type="user_message", emb=temb)        # == target → excluded
    other = _add(rt2, "другое знакомое", node_type="user_message", emb=temb)
    forks = A.find_tuning_forks(rt2, "зеркало", top_k=3, min_resonance=0.0)
    ids = [f["node_id"] for f in forks]
    assert other in ids
    assert all(f["text"] != "зеркало" for f in forks)


def test_encode_embedding_matches_encode():
    enc = _Enc()
    adapter = PhaseTextAdapter(n_phases=8)
    text = "проверка эквивалентности"
    via_text = adapter.encode(text, enc)
    via_emb = adapter.encode_embedding(enc.encode(text))
    assert np.allclose(via_text, via_emb)


def test_explain_degrades_when_no_known_nodes():
    rt = _RT(llm=True)  # LLM on, but no known nodes → never reaches the LLM
    out = A.explain_by_analogy(rt, "что угодно", top_k=3)
    assert out["forks"] == []
    assert out["reason"] == "no_known_nodes"
    assert out["explanation"] is None


def test_explain_offline_returns_forks_only():
    rt = _RT(llm=False)
    temb = rt.text_encoder.encode("T")
    _add(rt, "знакомое", node_type="user_message", emb=temb)
    out = A.explain_by_analogy(rt, "T", top_k=3)
    assert out["reason"] == "llm_offline"
    assert out["explanation"] is None
    assert len(out["forks"]) == 1


def test_anchor_routes_fork_search():
    """Manual anchor draws forks from the anchor's domain, not the target's."""
    rt = _RT(llm=False)
    a_emb = rt.text_encoder.encode("опора-домен")
    t_emb = rt.text_encoder.encode("цель-понятие")
    node_a = _add(rt, "узел из опоры", node_type="user_message", emb=a_emb)
    node_b = _add(rt, "узел из цели", node_type="user_message", emb=t_emb)
    # Auto (no anchor): search == target → the target-portrait node ranks top.
    auto = A.explain_by_analogy(rt, "цель-понятие", top_k=2)
    assert auto["forks"][0]["node_id"] == node_b
    assert auto["anchor"] == ""
    # Manual anchor: search == anchor → the anchor-portrait node ranks top.
    manual = A.explain_by_analogy(rt, "цель-понятие", anchor_text="опора-домен", top_k=2)
    assert manual["anchor"] == "опора-домен"
    assert manual["forks"][0]["node_id"] == node_a


# ── Probe — deficit detection + state-fork + gating ─────────────────────────

import types  # noqa: E402


def test_detect_deficit_picks_dominant(monkeypatch):
    import process.self_goals as sg
    monkeypatch.setattr(sg, "_drive_pressures", lambda r: {
        "neglect": 0.7, "valence_debt": 0.2, "energy_low": 0.1,
        "balance_off": 0.0, "curiosity": 0.0,
    })
    rt = _RT()
    rt.substrate = types.SimpleNamespace(
        wave_observer=types.SimpleNamespace(_coh_history=[0.9] * 64))
    kind, level = A.detect_deficit(rt)
    assert kind == "neglect"
    assert level == 0.7


def test_detect_deficit_divergence_when_coherence_low(monkeypatch):
    import process.self_goals as sg
    monkeypatch.setattr(sg, "_drive_pressures", lambda r: {
        "neglect": 0.1, "valence_debt": 0.1, "energy_low": 0.0})
    rt = _RT()
    rt.substrate = types.SimpleNamespace(
        wave_observer=types.SimpleNamespace(_coh_history=[0.05] * 64))
    kind, level = A.detect_deficit(rt)
    assert kind == "divergence"
    assert level == 1.0


def test_tuning_fork_for_state_filters_and_ranks():
    rt = _RT()
    rt._current_phase_signature = lambda: np.zeros(8)
    rt.find_resonant = lambda **kw: [
        {"similarity": 0.9, "text": "моё знакомое",
         "payload": {"node_id": 1, "node_type": "user_message", "confidence": 0.8}},
        {"similarity": 0.95, "text": "мысль substrate",
         "payload": {"node_id": 2, "node_type": "scout_seed", "confidence": 0.9}},
        {"similarity": 0.7, "text": "книга",
         "payload": {"node_id": 3, "node_type": "book_text", "confidence": 0.6}},
    ]
    forks = A.tuning_fork_for_state(rt, top_k=5)
    ids = [f["node_id"] for f in forks]
    assert 2 not in ids                       # scout_seed excluded (provenance)
    assert set(ids) == {1, 3}
    assert ids[0] == 1                         # 0.9×0.8 > 0.7×0.6


def _probe_rt(monkeypatch, *, assertiveness=0.5, llm=True, defer=False,
              drives=None, coh=None, forks=None, chat_resp="зову тебя"):
    rt = _RT(llm=llm)
    rt.substrate = types.SimpleNamespace(
        assertiveness=assertiveness, energy=0.5,
        wave_observer=types.SimpleNamespace(
            _coh_history=coh if coh is not None else [0.9] * 64))
    rt.cognition_load = types.SimpleNamespace(should_defer_llm=lambda *a, **k: defer)
    rt.loop = types.SimpleNamespace(ts=1000.0, state=object())
    rt.llm_gateway = types.SimpleNamespace(chat=lambda *a, **k: chat_resp)
    rt._last_analogy_probe_ts = 0.0
    rt.events = []
    rt._emit_event = lambda kind, payload: rt.events.append((kind, payload))
    import process.self_goals as sg
    monkeypatch.setattr(sg, "_drive_pressures",
                        lambda r: drives or {"neglect": 0.0, "valence_debt": 0.0,
                                             "energy_low": 0.0})
    monkeypatch.setattr(A, "tuning_fork_for_state",
                        lambda r, top_k=3: forks if forks is not None else [])
    return rt


def test_maybe_probe_silent_assertiveness(monkeypatch):
    rt = _probe_rt(monkeypatch, assertiveness=0.0, drives={"neglect": 0.9},
                   forks=[{"text": "x", "node_id": 1, "resonance": 0.9}])
    assert A.maybe_probe(rt) is None
    assert rt.events == []


def test_maybe_probe_llm_off(monkeypatch):
    rt = _probe_rt(monkeypatch, llm=False, drives={"neglect": 0.9},
                   forks=[{"text": "x", "node_id": 1, "resonance": 0.9}])
    assert A.maybe_probe(rt) is None


def test_maybe_probe_below_deficit_floor(monkeypatch):
    rt = _probe_rt(monkeypatch,
                   drives={"neglect": 0.1, "valence_debt": 0.1, "energy_low": 0.0},
                   forks=[{"text": "x", "node_id": 1, "resonance": 0.9}])
    assert A.maybe_probe(rt) is None


def test_maybe_probe_fires_and_emits(monkeypatch):
    rt = _probe_rt(monkeypatch, drives={"neglect": 0.9},
                   forks=[{"text": "мой git", "node_id": 1, "resonance": 0.9}],
                   chat_resp="скучаю — помнишь свой git?")
    out = A.maybe_probe(rt)
    assert out == "скучаю — помнишь свой git?"
    assert rt.events and rt.events[0][0] == "analogy_probe"
    assert rt.events[0][1]["deficit"] == "neglect"
    assert rt._last_analogy_probe_ts > 0


def test_maybe_probe_cooldown_blocks(monkeypatch):
    rt = _probe_rt(monkeypatch, drives={"neglect": 0.9},
                   forks=[{"text": "x", "node_id": 1, "resonance": 0.9}])
    rt._last_analogy_probe_ts = _time_now()
    assert A.maybe_probe(rt) is None


def test_maybe_probe_force_bypasses_gates(monkeypatch):
    # cooldown just fired + below-floor deficit — force still reaches out.
    rt = _probe_rt(monkeypatch, drives={"neglect": 0.0},
                   forks=[{"text": "x", "node_id": 1, "resonance": 0.9}],
                   chat_resp="привет")
    rt._last_analogy_probe_ts = _time_now()
    assert A.maybe_probe(rt, force=True) == "привет"


def _time_now():
    import time
    return time.time()


# ── Internal bridge — analogical transfer inside the graph ──────────────────

def _bridge_rt(*, llm=True, defer=False, coh=None, chat_resp="это как знакомое"):
    rt = _RT(llm=llm)
    rt.substrate = types.SimpleNamespace(
        energy=0.5, assertiveness=0.5,
        wave_observer=types.SimpleNamespace(
            _coh_history=coh if coh is not None else [0.05] * 64))
    rt.cognition_load = types.SimpleNamespace(should_defer_llm=lambda *a, **k: defer)
    rt.loop = types.SimpleNamespace(ts=1000.0, state=object())
    rt.llm_gateway = types.SimpleNamespace(chat=lambda *a, **k: chat_resp)
    rt._last_bridge_ts = 0.0
    rt.events = []
    rt._emit_event = lambda kind, payload: rt.events.append((kind, payload))
    rt._record_s2 = lambda kind: None
    return rt


def test_bridge_skips_when_not_stuck():
    rt = _bridge_rt(coh=[0.9] * 64)              # coherence high → not stuck
    _add(rt, "застрял", node_type="scout_seed")
    assert A.maybe_bridge(rt) is None


def test_bridge_skips_without_target():
    rt = _bridge_rt(coh=[0.05] * 64)             # stuck, but nothing in progress
    assert A.maybe_bridge(rt) is None


def test_bridge_skips_without_fork():
    rt = _bridge_rt(coh=[0.05] * 64)
    _add(rt, "застрял", node_type="scout_seed")  # target, but no user-corpus fork
    assert A.maybe_bridge(rt) is None


def test_bridge_creates_node_and_edges():
    rt = _bridge_rt(coh=[0.05] * 64, chat_resp="это как твой git")
    tgt = _add(rt, "распределённые системы", node_type="scout_seed")
    temb = rt.text_encoder.encode("распределённые системы")
    fork = _add(rt, "git и ветки", node_type="user_message", emb=temb)
    nid = A.maybe_bridge(rt)
    assert nid is not None
    node = rt.graph.get_node(nid)
    assert node.type == "analogy_bridge"
    assert node.text == "это как твой git"
    edges = rt.graph.get_edges("branched_from")
    assert (tgt, nid) in edges                   # bridged from the stuck target
    assert (fork, nid) in edges                  # …and from the familiar fork
    assert rt.events and rt.events[0][0] == "bridge"


def test_bridge_node_is_internal_not_a_chat_emission():
    from process.emissions import EMISSION_GRAPH_TYPES
    assert "analogy_bridge" not in EMISSION_GRAPH_TYPES


def test_bridge_decays_like_other_thoughts():
    from process.pruning import DECAYABLE_TYPES
    assert "analogy_bridge" in DECAYABLE_TYPES
