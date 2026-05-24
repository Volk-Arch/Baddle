"""Card-as-branch-point — branch_from_card threads a reply from a card node and
records a branched_from edge (stub rt.chat, real ActionGraph, no ST load)."""

import process.chat as chatmod
from memory.graph import ActionGraph


class _StubEnc:
    """Stub text encoder — to_graph_node without sentence-transformer."""

    def to_graph_node(self, graph, text, node_type="user_message", topic="chat",
                      confidence=0.5, extras=None):
        return graph.add_node(
            text, node_type=node_type, confidence=confidence,
            embedding=[0.0], topic=topic, extras=extras)


class _ChatRT:
    """Minimal rt — a real graph + a chat() that mimics rt.chat (creates a
    user_message then a baddle_response node) without LLM / ST."""

    def __init__(self, llm=False):
        self.graph = ActionGraph()
        self.chat_calls = []
        self.think_calls = []
        self._llm = llm
        self.text_encoder = _StubEnc()

    def _llm_active(self):
        return self._llm

    def state_snapshot(self):
        return {}

    def think(self, query, mode_id=None, args=None):
        self.think_calls.append({"query": query, "mode_id": mode_id})
        nid = self.graph.add_node(
            "итог режима", node_type="consolidated", embedding=[0.0])
        return {"final_text": "итог режима: " + query, "final_node_id": nid}

    def chat(self, text, prev_session_indices=None, prefer_chat=False,
             history_override=None, focus_thread=False):
        self.chat_calls.append({
            "text": text, "prev": prev_session_indices,
            "prefer_chat": prefer_chat, "history": history_override,
            "focus": focus_thread,
        })
        uid = self.graph.add_node(text, node_type="user_message", embedding=[0.0])
        rid = self.graph.add_node(
            "ответ substrate", node_type="baddle_response", embedding=[0.0])
        return ("ответ substrate", {"ok": True}, rid, [], [])


def _card(rt, text="мысль substrate", node_type="scout_seed"):
    return rt.graph.add_node(text, node_type=node_type, embedding=[0.0])


def test_branch_creates_edge_and_parent_extra():
    rt = _ChatRT()
    card = _card(rt)
    out = chatmod.branch_from_card(rt, card, "продолжи про это")
    assert out is not None
    uid = out["branch_node_id"]
    assert uid is not None
    # reply threaded from the card
    assert rt.chat_calls[0]["prev"] == [card]
    # branched_from edges: card → user node, and user node → the reply (so the
    # thread tree holds the full side conversation).
    edges = rt.graph.get_edges("branched_from")
    assert (card, uid) in edges
    assert (uid, out["response_id"]) in edges
    bn = rt.graph.get_node(uid)
    assert bn.type == "user_message"
    assert bn.extras.get("parent_card_id") == card
    assert out["response"] == "ответ substrate"


def test_branch_unknown_node_returns_none():
    rt = _ChatRT()
    assert chatmod.branch_from_card(rt, 999, "x") is None
    assert rt.chat_calls == []          # never reached chat


def test_branch_deleted_node_returns_none():
    rt = _ChatRT()
    card = _card(rt)
    rt.graph.get_node(card).scope = "deleted"
    assert chatmod.branch_from_card(rt, card, "x") is None
    assert rt.chat_calls == []


# ── card_resonance — «что срезонировало» continuation ───────────────────────

def test_card_resonance_excludes_self_and_signal():
    rt = _ChatRT()
    card = rt.graph.add_node(
        "ядро", node_type="baddle_response", embedding=[0.0],
        extras={"phases_at_creation": [0.1, 0.2]})
    rt.find_resonant = lambda **kw: [
        {"similarity": 0.95, "text": "signal:novelty",
         "payload": {"node_id": 99, "node_type": "signal"}},
        {"similarity": 0.9, "text": "ядро",
         "payload": {"node_id": card, "node_type": "baddle_response"}},  # self
        {"similarity": 0.8, "text": "связанная мысль",
         "payload": {"node_id": 5, "node_type": "scout_seed"}},
        {"similarity": 0.7, "text": "ещё одна",
         "payload": {"node_id": 6, "node_type": "pump_thought"}},
    ]
    items = chatmod.card_resonance(rt, card, top_k=5)
    ids = [it["node_id"] for it in items]
    assert card not in ids        # self excluded
    assert 99 not in ids          # signal excluded (text startswith "signal:")
    assert ids == [5, 6]
    assert items[0]["similarity"] == 0.8


def test_card_resonance_semantic_fallback_when_no_phases():
    rt = _ChatRT()
    card = rt.graph.add_node("без фаз", node_type="baddle_response",
                             embedding=[1.0, 0.0])  # no phases_at_creation
    other = rt.graph.add_node("похожее", node_type="scout_seed",
                              embedding=[1.0, 0.0])
    rt.find_resonant = lambda **kw: []
    rt.graph.retrieve_similar = lambda emb, **kw: [(other, 0.88), (card, 0.99)]
    items = chatmod.card_resonance(rt, card, top_k=5)
    ids = [it["node_id"] for it in items]
    assert other in ids
    assert card not in ids        # self excluded


def test_card_resonance_unknown_node_returns_none():
    rt = _ChatRT()
    assert chatmod.card_resonance(rt, 999) is None


def test_card_resonance_dedups_same_text():
    rt = _ChatRT()
    card = rt.graph.add_node(
        "ядро", node_type="baddle_response", embedding=[0.0],
        extras={"phases_at_creation": [0.1, 0.2]})
    rt.find_resonant = lambda **kw: [
        {"similarity": 0.9, "text": "повтор",
         "payload": {"node_id": 5, "node_type": "user_message"}},
        {"similarity": 0.85, "text": "повтор",        # same text → deduped
         "payload": {"node_id": 6, "node_type": "hypothesis"}},
        {"similarity": 0.8, "text": "иное",
         "payload": {"node_id": 7, "node_type": "scout_seed"}},
    ]
    ids = [it["node_id"] for it in chatmod.card_resonance(rt, card, top_k=5)]
    assert ids == [5, 7]


# ── card_thread — Slack-style thread navigation over branched_from ───────────

def test_card_thread_walks_root_and_subtree():
    rt = _ChatRT()
    card = rt.graph.add_node("корень", node_type="scout_seed", embedding=[0.0])
    u1 = rt.graph.add_node("вопрос 1", node_type="user_message", embedding=[0.0])
    b1 = rt.graph.add_node("ответ 1", node_type="baddle_response", embedding=[0.0])
    u2 = rt.graph.add_node("вопрос 2", node_type="user_message", embedding=[0.0])
    rt.graph.add_edge(card, u1, "branched_from")
    rt.graph.add_edge(u1, b1, "branched_from")
    rt.graph.add_edge(b1, u2, "branched_from")
    # from any thread node, the thread roots at `card` + holds the subtree.
    t = chatmod.card_thread(rt, b1)
    assert t["root_id"] == card
    assert t["focal_id"] == b1
    assert [n["id"] for n in t["nodes"]] == [card, u1, b1, u2]   # BFS depth order
    by_id = {n["id"]: n for n in t["nodes"]}
    assert by_id[card]["depth"] == 0 and by_id[u2]["depth"] == 3
    assert by_id[u1]["role"] == "user" and by_id[b1]["role"] == "baddle"
    assert by_id[card]["role"] == "node"          # scout_seed → generic


def test_card_thread_excludes_bridge_edges():
    rt = _ChatRT()
    card = rt.graph.add_node("корень", node_type="baddle_response", embedding=[0.0])
    u = rt.graph.add_node("ветка", node_type="user_message", embedding=[0.0])
    bridge = rt.graph.add_node("мост", node_type="analogy_bridge", embedding=[0.0])
    rt.graph.add_edge(card, u, "branched_from")        # thread edge
    rt.graph.add_edge(card, bridge, "branched_from")   # bridge edge → excluded
    ids = [n["id"] for n in chatmod.card_thread(rt, card)["nodes"]]
    assert u in ids
    assert bridge not in ids


def test_card_thread_unknown_node_returns_none():
    rt = _ChatRT()
    assert chatmod.card_thread(rt, 999) is None


# ── Phase B — thread-scoped LLM context + auto-collapse ─────────────────────

def test_thread_lineage_order():
    rt = _ChatRT()
    a = rt.graph.add_node("корень", node_type="baddle_response", embedding=[0.0])
    b = rt.graph.add_node("в1", node_type="user_message", embedding=[0.0])
    c = rt.graph.add_node("в2", node_type="baddle_response", embedding=[0.0])
    rt.graph.add_edge(a, b, "branched_from")
    rt.graph.add_edge(b, c, "branched_from")
    assert chatmod.thread_lineage(rt, c) == [a, b, c]   # root → … → node
    assert chatmod.thread_lineage(rt, a) == [a]         # root has no parent


def test_thread_history_full_under_budget():
    rt = _ChatRT()
    a = rt.graph.add_node("корень мысль", node_type="scout_seed", embedding=[0.0])
    b = rt.graph.add_node("мой вопрос", node_type="user_message", embedding=[0.0])
    rt.graph.add_edge(a, b, "branched_from")
    h = chatmod.thread_history(rt, b)
    assert [m["role"] for m in h] == ["assistant", "user"]  # emission root → assistant
    assert h[0]["content"] == "корень мысль"
    assert h[1]["content"] == "мой вопрос"


def test_thread_history_autocollapse_over_budget():
    rt = _ChatRT(llm=False)            # LLM off → truncation recap (deterministic)
    prev = rt.graph.add_node("X" * 400, node_type="baddle_response", embedding=[0.0])
    for i in range(20):
        u = rt.graph.add_node(("u%d " % i) * 60, node_type="user_message", embedding=[0.0])
        rt.graph.add_edge(prev, u, "branched_from")
        b = rt.graph.add_node(("b%d " % i) * 60, node_type="baddle_response", embedding=[0.0])
        rt.graph.add_edge(u, b, "branched_from")
        prev = b
    h = chatmod.thread_history(rt, prev, char_budget=1000, keep_recent=4)
    assert len(h) == 5                                   # 1 recap + 4 recent
    assert h[0]["content"].startswith("[Контекст этого треда")
    assert all(m["role"] in ("user", "assistant") for m in h)


def test_branch_passes_thread_history():
    rt = _ChatRT()
    card = rt.graph.add_node("карточка-мысль", node_type="scout_seed", embedding=[0.0])
    chatmod.branch_from_card(rt, card, "продолжи")
    hist = rt.chat_calls[0]["history"]
    assert hist is not None
    assert any("карточка-мысль" in (m["content"] or "") for m in hist)


def test_branch_enables_thread_focus():
    """Phase C — a thread reply requests the spotlight (suppress the rest)."""
    rt = _ChatRT()
    card = rt.graph.add_node("карточка", node_type="scout_seed", embedding=[0.0])
    chatmod.branch_from_card(rt, card, "вопрос")
    assert rt.chat_calls[0]["focus"] is True


def test_branch_via_mode_records_threaded_turn():
    """A mode branch runs rt.think(mode_id) and records a threaded question +
    answer (card → user_message → baddle_response), not a chat turn."""
    rt = _ChatRT()
    card = rt.graph.add_node("карточка", node_type="baddle_response", embedding=[0.0])
    out = chatmod.branch_from_card(rt, card, "разбери глубже", mode="horizon")
    assert out["mode"] == "horizon"
    assert rt.chat_calls == []                       # chat path not used
    assert rt.think_calls and rt.think_calls[0]["mode_id"] == "horizon"
    edges = rt.graph.get_edges("branched_from")
    uid, rid = out["branch_node_id"], out["response_id"]
    assert (card, uid) in edges and (uid, rid) in edges
    q = rt.graph.get_node(uid)
    assert q.type == "user_message" and q.extras.get("mode") == "horizon"
    assert rt.graph.get_node(rid).type == "baddle_response"
