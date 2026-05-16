"""Idea cultivation (candidate J) — drop a raw idea, develop via hybrid_think,
surface к workspace drafts.

Composes на cognitive_engine (Phase 3b) + workspace (Phase 3d). No new
substrate primitive; this tests the wiring + lifecycle.
"""
import pytest


class _FakeGateway:
    """Mirrors the test_cognitive_engine fake — deterministic chat replies,
    drained left к right; empty when exhausted."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0
        # Real LLMGateway has a `config` attr; substrate-modulation reads it.
        from process.llm_gateway import LLMConfig
        self.config = LLMConfig(substrate_modulation=False)

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        return self._responses.pop(0) if self._responses else ""


def test_cultivate_idea_empty_text_returns_error():
    from api.runtime import Runtime
    rt = Runtime()
    assert rt.cultivate_idea("") == {"error": "empty idea"}
    assert rt.cultivate_idea("   ") == {"error": "empty idea"}


def test_cultivate_idea_creates_seed_node():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([
        "развитие первое подробное достаточно длинное",
        "развитие второе подробное достаточно длинное",
    ])
    result = rt.cultivate_idea("новая идея о памяти", max_iter=2)
    seed = rt.graph.get_node(result["seed_id"])
    assert seed is not None
    assert seed.type == "raw_idea"
    assert seed.topic == "idea_pool"
    assert seed.text == "новая идея о памяти"
    # Cultivation closed the pool entry — pending flipped к False after run.
    assert seed.extras["idea_pool"] is True
    assert seed.extras["cultivation_pending"] is False


def test_cultivate_idea_returns_full_shape():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([
        "развитие первое подробное достаточно длинное",
    ])
    result = rt.cultivate_idea("тестовая идея", max_iter=1)
    for key in (
        "seed_id", "draft_id", "iterations", "final_text",
        "stop_reason", "cognitive_root_id",
    ):
        assert key in result
    assert result["iterations"] >= 1
    assert isinstance(result["final_text"], str)


def test_cultivate_idea_stages_draft_when_text_produced():
    from api.runtime import Runtime
    from memory.workspace import pending
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([
        "глубокое развитие первой мысли это длинный текст",
        "ещё глубже мысль развёрнутая до конца",
    ])
    result = rt.cultivate_idea("брось развей", max_iter=2)
    if result["final_text"]:
        assert result["draft_id"] is not None
        # Draft is in pending workspace, parented к seed
        drafts = pending(rt.graph)
        draft_ids = [d.id for d in drafts]
        assert result["draft_id"] in draft_ids
        draft = rt.graph.get_node(result["draft_id"])
        assert draft.extras.get("draft_parent_id") == result["seed_id"]
        # Seed remembers its cultivation
        seed = rt.graph.get_node(result["seed_id"])
        assert seed.extras["cultivation_draft_id"] == result["draft_id"]


def test_cultivate_idea_links_seed_to_cognitive_root():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["развитие подробное достаточно"])
    result = rt.cultivate_idea("связать узлы", max_iter=1)
    if result["cognitive_root_id"] is not None:
        # cultivated_into edge exists seed → cognitive root.
        edges = rt.graph.edges.get("cultivated_into") or []
        pair = (result["seed_id"], result["cognitive_root_id"])
        assert pair in edges or list(pair) in edges


def test_idea_pool_lists_seeds():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([
        "развитие 1", "развитие 2", "развитие 3",
    ])
    rt.cultivate_idea("первая идея", max_iter=1)
    rt.cultivate_idea("вторая идея", max_iter=1)
    pool = rt.idea_pool()
    assert len(pool) == 2
    texts = {p["text"] for p in pool}
    assert texts == {"первая идея", "вторая идея"}


def test_idea_pool_pending_only_filter():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["развитие подробное"])
    # Cultivated idea — pending flips к False
    rt.cultivate_idea("развитая идея", max_iter=1)
    # Manual raw seed без cultivation — stays pending
    rt.text_encoder.to_graph_node(
        rt.graph, "ждёт", node_type="raw_idea", topic="idea_pool",
        extras={"idea_pool": True, "cultivation_pending": True},
    )
    all_ideas = rt.idea_pool()
    pending_only = rt.idea_pool(pending_only=True)
    assert len(all_ideas) == 2
    assert len(pending_only) == 1
    assert pending_only[0]["text"] == "ждёт"


# ── /api/idea endpoint ───────────────────────────────────────────────────


def test_api_idea_rejects_empty():
    from api.app import app
    client = app.test_client()
    r = client.post("/api/idea", json={"text": ""})
    assert r.status_code == 400
    assert "error" in r.get_json()


def test_cultivate_idea_with_seed_id_no_duplicate():
    """Autonomous-picker path — pass existing seed_id, do NOT create a
    duplicate seed. Used by the tick-loop hook (`_pick_pool_seed` →
    `cultivate_idea(seed_id=…)`)."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["развитие подробное"])
    # Pre-existing pool seed
    seed_id = rt.text_encoder.to_graph_node(
        rt.graph, "ранее посаженная идея",
        node_type="raw_idea", topic="idea_pool",
        extras={"idea_pool": True, "cultivation_pending": True},
    )
    nodes_before = len(rt.graph.nodes)
    result = rt.cultivate_idea(seed_id=seed_id, max_iter=1)
    nodes_after = len(rt.graph.nodes)
    # No NEW raw_idea seed (existing one re-used). The cultivation does
    # create a hypothesis root + draft, so node count increases — but
    # only by hybrid_think outputs, not a duplicate seed.
    assert result["seed_id"] == seed_id
    pool_seeds = [n for n in rt.graph.nodes if n.type == "raw_idea"]
    assert len(pool_seeds) == 1  # not duplicated
    # Original seed marked cultivated
    seed = rt.graph.get_node(seed_id)
    assert seed.extras["cultivation_pending"] is False


def test_cultivate_idea_with_missing_seed_id_returns_error():
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([])
    assert rt.cultivate_idea(seed_id=9999) == {"error": "seed_id not found"}


def test_pick_pool_seed_returns_oldest_pending():
    """FIFO — substrate works через the backlog в drop order."""
    from api.runtime import Runtime
    rt = Runtime()
    # Seed 1 (older — earlier created_at)
    s1 = rt.text_encoder.to_graph_node(
        rt.graph, "первая",
        node_type="raw_idea", topic="idea_pool",
        extras={"idea_pool": True, "cultivation_pending": True},
    )
    # Manually backdate created_at for deterministic ordering
    rt.graph.get_node(s1).created_at = "2026-05-15T08:00:00+00:00"
    s2 = rt.text_encoder.to_graph_node(
        rt.graph, "вторая",
        node_type="raw_idea", topic="idea_pool",
        extras={"idea_pool": True, "cultivation_pending": True},
    )
    rt.graph.get_node(s2).created_at = "2026-05-15T09:00:00+00:00"
    assert rt._pick_pool_seed() == s1


def test_pick_pool_seed_empty_pool_returns_none():
    from api.runtime import Runtime
    rt = Runtime()
    assert rt._pick_pool_seed() is None


def test_pick_pool_seed_skips_cultivated_seeds():
    from api.runtime import Runtime
    rt = Runtime()
    cultivated = rt.text_encoder.to_graph_node(
        rt.graph, "уже развёрнуто",
        node_type="raw_idea", topic="idea_pool",
        extras={
            "idea_pool": True, "cultivation_pending": False,
            "cultivation_draft_id": 42,
        },
    )
    # Only cultivated seed in pool → None
    assert rt._pick_pool_seed() is None


def test_pick_pool_seed_skips_deleted():
    from api.runtime import Runtime
    rt = Runtime()
    s = rt.text_encoder.to_graph_node(
        rt.graph, "soft-deleted",
        node_type="raw_idea", topic="idea_pool",
        extras={"idea_pool": True, "cultivation_pending": True},
    )
    rt.graph.delete_node(s)
    assert rt._pick_pool_seed() is None


def test_api_idea_pool_endpoint():
    from api.app import app, get_runtime
    rt = get_runtime()
    rt.text_encoder.to_graph_node(
        rt.graph, "pool seed via endpoint test",
        node_type="raw_idea", topic="idea_pool",
        extras={"idea_pool": True, "cultivation_pending": True},
    )
    client = app.test_client()
    r = client.get("/api/idea/pool")
    assert r.status_code == 200
    data = r.get_json()
    assert "ideas" in data
    texts = [i["text"] for i in data["ideas"]]
    assert "pool seed via endpoint test" in texts
