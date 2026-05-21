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
