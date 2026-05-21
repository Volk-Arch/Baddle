"""Card-as-branch-point — branch_from_card threads a reply from a card node and
records a branched_from edge (stub rt.chat, real ActionGraph, no ST load)."""

import process.chat as chatmod
from memory.graph import ActionGraph


class _ChatRT:
    """Minimal rt — a real graph + a chat() that mimics rt.chat (creates a
    user_message then a baddle_response node) without LLM / ST."""

    def __init__(self):
        self.graph = ActionGraph()
        self.chat_calls = []

    def chat(self, text, prev_session_indices=None, prefer_chat=False):
        self.chat_calls.append({
            "text": text, "prev": prev_session_indices, "prefer_chat": prefer_chat,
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
    # branched_from edge: card → the new user node
    assert (card, uid) in rt.graph.get_edges("branched_from")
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
