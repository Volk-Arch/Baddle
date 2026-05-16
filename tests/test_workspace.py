"""Workspace — draft/confirm staging layer (Phase 3d chunk 1).

Pure functions over ActionGraph (stage/pending/commit/discard) + the
retrieve_similar workspace exclusion + Runtime wrappers + API endpoints +
persistence round-trip.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

import api.app as api_app
from api.app import app
from api.runtime import Runtime
from memory.graph import ActionGraph
from memory.workspace import (
    WORKSPACE_SCOPE,
    commit,
    discard,
    draft_to_dict,
    pending,
    stage,
)
from process.long_period_observer import LongPeriodObserver, _Observation


# ── Pure: stage ───────────────────────────────────────────────────────────


def test_stage_creates_workspace_scoped_node():
    g = ActionGraph()
    did = stage(g, "пользователь устал к вечеру")
    node = g.get_node(did)
    assert node is not None
    assert node.scope == WORKSPACE_SCOPE
    assert node.type == "observation_suggestion"
    assert node.text == "пользователь устал к вечеру"


def test_stage_sets_draft_metadata():
    g = ActionGraph()
    did = stage(g, "draft text", reason="stuck_detector fired", parent_id=7)
    extras = g.get_node(did).extras
    assert extras["draft_stage"] == "draft"
    assert extras["draft_reason"] == "stuck_detector fired"
    assert extras["draft_parent_id"] == 7
    assert "staged_at" in extras


def test_stage_custom_kind_and_embedding():
    g = ActionGraph()
    did = stage(g, "hyp", kind="hypothesis", embedding=[0.1, 0.2, 0.3])
    node = g.get_node(did)
    assert node.type == "hypothesis"
    assert node.embedding == [0.1, 0.2, 0.3]


def test_stage_omits_optional_metadata_when_absent():
    g = ActionGraph()
    extras = g.get_node(stage(g, "bare draft")).extras
    assert "draft_reason" not in extras
    assert "draft_parent_id" not in extras


# ── Pure: pending ─────────────────────────────────────────────────────────


def test_pending_lists_only_workspace_nodes():
    g = ActionGraph()
    g.add_node("committed thought", node_type="thought")
    d1 = stage(g, "draft one")
    d2 = stage(g, "draft two")
    ids = [n.id for n in pending(g)]
    assert ids == [d1, d2]


def test_pending_excludes_committed_and_discarded():
    g = ActionGraph()
    d1 = stage(g, "to commit")
    d2 = stage(g, "to discard")
    d3 = stage(g, "stays pending")
    commit(g, d1)
    discard(g, d2)
    assert [n.id for n in pending(g)] == [d3]


def test_pending_empty_on_fresh_graph():
    assert pending(ActionGraph()) == []


# ── Pure: commit ──────────────────────────────────────────────────────────


def test_commit_transitions_to_graph_scope():
    g = ActionGraph()
    did = stage(g, "draft")
    result = commit(g, did)
    assert result == did
    node = g.get_node(did)
    assert node.scope == "graph"
    assert node.extras["draft_stage"] == "confirmed"
    assert "committed_at" in node.extras


def test_commit_applies_text_edit_and_nulls_embedding():
    g = ActionGraph()
    did = stage(g, "original", embedding=[0.5, 0.5])
    commit(g, did, edits={"text": "edited"})
    node = g.get_node(did)
    assert node.text == "edited"
    assert node.embedding is None  # stale embedding cleared for re-encode


def test_commit_preserves_embedding_when_no_text_change():
    g = ActionGraph()
    did = stage(g, "same", embedding=[0.5, 0.5])
    commit(g, did, edits={"text": "same"})  # identical text → no-op
    assert g.get_node(did).embedding == [0.5, 0.5]


def test_commit_no_edits_preserves_embedding():
    g = ActionGraph()
    did = stage(g, "draft", embedding=[0.1, 0.9])
    commit(g, did)
    assert g.get_node(did).embedding == [0.1, 0.9]


def test_commit_links_parent_via_branched_from():
    g = ActionGraph()
    parent = g.add_node("источник наблюдения", node_type="thought")
    did = stage(g, "derived draft", parent_id=parent)
    commit(g, did)
    assert (parent, did) in g.get_edges("branched_from")


def test_commit_skips_parent_link_when_parent_missing():
    g = ActionGraph()
    did = stage(g, "draft", parent_id=999)  # nonexistent parent
    commit(g, did)
    assert g.get_edges("branched_from") == []


def test_commit_returns_none_for_nonexistent():
    assert commit(ActionGraph(), 42) is None


def test_commit_returns_none_for_already_committed():
    g = ActionGraph()
    did = stage(g, "draft")
    commit(g, did)
    assert commit(g, did) is None  # no longer scope=workspace


def test_commit_returns_none_for_plain_graph_node():
    g = ActionGraph()
    nid = g.add_node("regular node", node_type="thought")
    assert commit(g, nid) is None


# ── Pure: discard ─────────────────────────────────────────────────────────


def test_discard_marks_deleted():
    g = ActionGraph()
    did = stage(g, "draft")
    assert discard(g, did) is True
    node = g.get_node(did)
    assert node.scope == "deleted"
    assert node.extras["draft_stage"] == "discarded"
    assert "discarded_at" in node.extras


def test_discard_returns_false_for_nonexistent():
    assert discard(ActionGraph(), 42) is False


def test_discard_returns_false_for_committed_draft():
    g = ActionGraph()
    did = stage(g, "draft")
    commit(g, did)
    assert discard(g, did) is False


def test_discard_returns_false_for_plain_graph_node():
    g = ActionGraph()
    nid = g.add_node("regular node", node_type="thought")
    assert discard(g, nid) is False


# ── Pure: draft_to_dict ───────────────────────────────────────────────────


def test_draft_to_dict_shape():
    g = ActionGraph()
    did = stage(g, "draft text", reason="why", parent_id=3, confidence=0.7)
    d = draft_to_dict(g.get_node(did))
    assert d == {
        "id": did,
        "text": "draft text",
        "kind": "observation_suggestion",
        "confidence": 0.7,
        "reason": "why",
        "parent_id": 3,
        "staged_at": d["staged_at"],  # timestamp — just assert key present
    }


# ── retrieve_similar workspace exclusion ──────────────────────────────────


def test_retrieve_similar_excludes_workspace_by_default():
    g = ActionGraph()
    g.add_node("committed", node_type="thought", embedding=[1.0, 0.0])
    stage(g, "draft", embedding=[1.0, 0.0])
    results = g.retrieve_similar([1.0, 0.0], top_k=10, min_similarity=0.0)
    ids = [nid for nid, _ in results]
    assert ids == [0]  # only the committed node, not the workspace draft


def test_retrieve_similar_includes_workspace_when_explicit():
    g = ActionGraph()
    g.add_node("committed", node_type="thought", embedding=[1.0, 0.0])
    did = stage(g, "draft", embedding=[1.0, 0.0])
    results = g.retrieve_similar(
        [1.0, 0.0], top_k=10, min_similarity=0.0, scope=WORKSPACE_SCOPE,
    )
    ids = [nid for nid, _ in results]
    assert ids == [did]  # explicit scope query returns only the draft


def test_retrieve_similar_committed_draft_becomes_retrievable():
    g = ActionGraph()
    did = stage(g, "draft", embedding=[1.0, 0.0])
    assert g.retrieve_similar([1.0, 0.0], min_similarity=0.0) == []
    commit(g, did)
    results = g.retrieve_similar([1.0, 0.0], min_similarity=0.0)
    assert [nid for nid, _ in results] == [did]


# ── Runtime wrappers ──────────────────────────────────────────────────────


def test_stage_draft_encodes_embedding():
    rt = Runtime()
    did = rt.stage_draft("наблюдение про пользователя")
    node = rt.graph.get_node(did)
    assert node.scope == WORKSPACE_SCOPE
    assert node.embedding is not None and len(node.embedding) > 0


def test_commit_draft_tags_phases_and_keeps_embedding():
    rt = Runtime()
    did = rt.stage_draft("draft observation")
    nid = rt.commit_draft(did)
    assert nid == did
    node = rt.graph.get_node(did)
    assert node.scope == "graph"
    assert node.embedding is not None
    assert "phases_at_creation" in node.extras


def test_commit_draft_reencodes_on_text_edit():
    rt = Runtime()
    did = rt.stage_draft("original observation")
    rt.commit_draft(did, edits={"text": "rewritten observation"})
    node = rt.graph.get_node(did)
    assert node.text == "rewritten observation"
    assert node.embedding is not None  # re-encoded after edit nulled it


def test_commit_draft_returns_none_for_non_draft():
    rt = Runtime()
    assert rt.commit_draft(999) is None


def test_workspace_discard_after_runtime_stage():
    """Integration: Runtime.stage_draft → memory.workspace.discard (Runtime's
    `discard_draft` wrapper dropped 2026-05-15 per logic audit finding E)."""
    from memory.workspace import discard
    rt = Runtime()
    did = rt.stage_draft("draft to drop")
    assert discard(rt.graph, did) is True
    assert rt.graph.get_node(did).scope == "deleted"


def test_pending_json_returns_dicts():
    """`memory.workspace.pending_json` returns JSON-safe dicts for the UI
    surface (replaces dropped `Runtime.pending_drafts` wrapper)."""
    from memory.workspace import pending_json
    rt = Runtime()
    rt.stage_draft("first", reason="r1")
    rt.stage_draft("second")
    drafts = pending_json(rt.graph)
    assert len(drafts) == 2
    assert drafts[0]["text"] == "first"
    assert drafts[0]["reason"] == "r1"
    assert {"id", "text", "kind", "confidence", "reason",
            "parent_id", "staged_at"} == set(drafts[0].keys())


# ── Persistence round-trip ────────────────────────────────────────────────


def test_workspace_drafts_persist_in_bundle(tmp_path: Path):
    """Drafts are scope=workspace nodes — they ride the existing graph
    serialization, no bundle changes needed."""
    bundle = tmp_path / "baddle.json"
    rt = Runtime(data_path=bundle)
    did = rt.stage_draft("draft survives reload", reason="persistence test")
    rt.save()

    rt2 = Runtime(data_path=bundle)
    rt2.load()
    node = rt2.graph.get_node(did)
    assert node is not None
    assert node.scope == WORKSPACE_SCOPE
    assert node.text == "draft survives reload"
    assert node.extras["draft_reason"] == "persistence test"
    assert [n.id for n in pending(rt2.graph)] == [did]


# ── API endpoints ─────────────────────────────────────────────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_stage_returns_draft_id(client):
    r = client.post("/api/workspace/stage", json={"content": "наблюдение"})
    assert r.status_code == 200
    d = r.get_json()
    assert d["ok"] is True
    assert isinstance(d["draft_id"], int)


def test_api_stage_rejects_empty_content(client):
    r = client.post("/api/workspace/stage", json={"content": "  "})
    assert r.status_code == 400


def test_api_pending_lists_staged_drafts(client):
    client.post("/api/workspace/stage", json={
        "content": "draft A", "reason": "test reason",
    })
    r = client.get("/api/workspace/pending")
    d = r.get_json()
    assert len(d["drafts"]) == 1
    assert d["drafts"][0]["text"] == "draft A"
    assert d["drafts"][0]["reason"] == "test reason"


def test_api_commit_moves_draft_to_graph(client):
    stage_resp = client.post(
        "/api/workspace/stage", json={"content": "draft to commit"},
    ).get_json()
    did = stage_resp["draft_id"]
    r = client.post("/api/workspace/commit", json={"draft_id": did})
    assert r.status_code == 200
    assert r.get_json()["ok"] is True
    # No longer pending
    assert client.get("/api/workspace/pending").get_json()["drafts"] == []


def test_api_commit_with_text_edit(client):
    did = client.post(
        "/api/workspace/stage", json={"content": "original"},
    ).get_json()["draft_id"]
    r = client.post("/api/workspace/commit", json={
        "draft_id": did, "edits": {"text": "edited on commit"},
    })
    assert r.status_code == 200
    rt = api_app.get_runtime()
    assert rt.graph.get_node(did).text == "edited on commit"


def test_api_commit_missing_draft_id_returns_400(client):
    r = client.post("/api/workspace/commit", json={})
    assert r.status_code == 400


def test_api_commit_bad_draft_id_returns_404(client):
    r = client.post("/api/workspace/commit", json={"draft_id": 999})
    assert r.status_code == 404
    assert r.get_json()["ok"] is False


def test_api_discard_removes_draft(client):
    did = client.post(
        "/api/workspace/stage", json={"content": "draft to discard"},
    ).get_json()["draft_id"]
    r = client.post("/api/workspace/discard", json={"draft_id": did})
    assert r.status_code == 200
    assert r.get_json()["ok"] is True
    assert client.get("/api/workspace/pending").get_json()["drafts"] == []


def test_api_discard_bad_draft_id_returns_404(client):
    r = client.post("/api/workspace/discard", json={"draft_id": 999})
    assert r.status_code == 404


def test_api_discard_missing_draft_id_returns_400(client):
    r = client.post("/api/workspace/discard", json={})
    assert r.status_code == 400


# ── Observation suggestion emission (Phase 3d chunk 3) ────────────────────


def _observation(kind="balance_drift", text="баланс растёт за 3 дн"):
    return _Observation(kind=kind, text=text, ts=0.0, details={})


def test_stage_observation_draft_creates_workspace_draft():
    rt = Runtime()
    did = rt._stage_observation_draft(_observation())
    assert did is not None
    node = rt.graph.get_node(did)
    assert node.scope == WORKSPACE_SCOPE
    assert node.type == "observation_suggestion"
    assert node.text == "баланс растёт за 3 дн"


def test_stage_observation_draft_reason_includes_kind():
    rt = Runtime()
    did = rt._stage_observation_draft(_observation(kind="axis_drift"))
    assert rt.graph.get_node(did).extras["draft_reason"] == (
        "biological_antenna:axis_drift"
    )


def test_stage_observation_draft_dedups_pending():
    from memory.workspace import pending_json
    rt = Runtime()
    first = rt._stage_observation_draft(_observation())
    second = rt._stage_observation_draft(_observation())  # same text
    assert first is not None
    assert second is None
    assert len(pending_json(rt.graph)) == 1


def test_stage_observation_draft_redrafts_after_discard():
    from memory.workspace import discard
    rt = Runtime()
    first = rt._stage_observation_draft(_observation())
    discard(rt.graph, first)
    # No longer pending → same observation can be re-staged
    assert rt._stage_observation_draft(_observation()) is not None


def test_stage_observation_draft_skips_empty_text():
    rt = Runtime()
    assert rt._stage_observation_draft(_observation(text="  ")) is None
    assert rt._stage_observation_draft(SimpleNamespace()) is None


def test_tick_antenna_observation_becomes_draft():
    """End-to-end: a long-period observation surfacing during tick() is
    staged as a pending workspace draft."""
    rt = Runtime()
    # Fast-fire observer pre-loaded with a balance drift. Seeded sample
    # timestamps are days ahead of the tick clock, so the tick's own
    # maybe_sample stays gated out and analysis runs on exactly the two
    # seeded samples.
    obs = LongPeriodObserver(
        sample_interval_seconds=0.0,
        analysis_interval_seconds=0.0,
        emit_cooldown_seconds=0.0,
        min_samples_for_analysis=2,
        balance_drift_threshold=0.3,
    )
    posteriors = {"gain": SimpleNamespace(mean=0.5, variance=0.04)}
    day = 86400.0
    obs.maybe_sample(ts=0.0, posteriors=posteriors, balance=1.0)
    obs.maybe_sample(ts=7 * day, posteriors=posteriors, balance=1.5)
    rt.long_period_observer = obs

    rt.tick(1)

    from memory.workspace import pending_json
    drafts = pending_json(rt.graph)
    assert len(drafts) == 1
    assert drafts[0]["kind"] == "observation_suggestion"
    assert drafts[0]["reason"] == "biological_antenna:balance_drift"
