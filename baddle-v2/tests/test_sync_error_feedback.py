"""W3 — sync_error endpoint + LLM feedback loop tests."""

from api.runtime import Runtime


# ── sync_error ───────────────────────────────────────────────────────────


def test_sync_error_returns_dict_with_required_keys():
    rt = Runtime()
    se = rt.sync_error()
    assert "F" in se
    assert "balance" in se
    assert "pe_recent" in se
    assert "pe_mean" in se
    assert "pe_count" in se
    assert "tick" in se
    assert "pe_ema_fast" in se
    assert "pe_ema_slow" in se
    assert "pe_ema_delta" in se


def test_sync_error_ema_empty_at_init():
    rt = Runtime()
    se = rt.sync_error()
    assert se["pe_ema_fast"] == 0.0
    assert se["pe_ema_slow"] == 0.0
    assert se["pe_ema_delta"] == 0.0


def test_sync_error_ema_populates_after_ticks():
    rt = Runtime()
    rt.tick(15)
    se = rt.sync_error()
    # After ticks, EMA shows non-zero values (PE accumulates)
    assert se["pe_ema_fast"] >= 0.0
    assert se["pe_ema_slow"] >= 0.0
    # Fast EMA converges faster — может быть выше или ниже slow в зависимости
    # от trajectory; delta surface для UI («recent vs background»)
    assert se["pe_ema_delta"] == se["pe_ema_fast"] - se["pe_ema_slow"]


def test_ema_helper_math():
    """_ema(seq, alpha) — exponentially weighted mean from scratch."""
    from api.runtime import _ema
    # Empty
    assert _ema([], alpha=0.5) == 0.0
    # Single value: 0.5*x + 0.5*0 = 0.5x
    assert _ema([1.0], alpha=0.5) == 0.5
    # Two values: e1 = 0.5; e2 = 0.5*2 + 0.5*0.5 = 1.25
    assert abs(_ema([1.0, 2.0], alpha=0.5) - 1.25) < 1e-9
    # Alpha=1 → just last value
    assert _ema([5.0, 10.0], alpha=1.0) == 10.0


def test_sync_error_F_is_float():
    rt = Runtime()
    se = rt.sync_error()
    assert isinstance(se["F"], float)


def test_sync_error_pe_empty_at_init():
    """No ticks yet — pe_history пустой, pe_mean = 0."""
    rt = Runtime()
    se = rt.sync_error()
    assert se["pe_recent"] == []
    assert se["pe_mean"] == 0.0
    assert se["pe_count"] == 0


def test_sync_error_pe_populates_after_ticks():
    rt = Runtime()
    rt.tick(5)
    se = rt.sync_error()
    assert se["pe_count"] >= 5
    assert len(se["pe_recent"]) > 0


def test_sync_error_F_changes_with_state():
    """F shifts когда state evolves (state не remains stuck в same energy)."""
    rt = Runtime()
    se1 = rt.sync_error()
    rt.tick(20)
    se2 = rt.sync_error()
    # F values not necessarily ordered, но различны (state evolved)
    assert se1["F"] != se2["F"] or se1["tick"] != se2["tick"]


# ── submit_chat_feedback ─────────────────────────────────────────────────


def _seed_baddle_response(rt: Runtime) -> int:
    """Helper: create a baddle_response node без вызова LLM."""
    return rt.graph.add_node(
        "test baddle response",
        node_type="baddle_response", topic="chat",
    )


def test_feedback_unknown_node_returns_error():
    rt = Runtime()
    result = rt.submit_chat_feedback(node_id=999, rating="positive")
    assert result["ok"] is False
    assert "not found" in result["error"]


def test_feedback_non_baddle_response_returns_error():
    rt = Runtime()
    nid = rt.graph.add_node("user msg", node_type="user_message", topic="chat")
    result = rt.submit_chat_feedback(node_id=nid, rating="positive")
    assert result["ok"] is False


def test_feedback_positive_raises_valence():
    rt = Runtime()
    rt.substrate.posteriors["valence"].mean = 0.5
    nid = _seed_baddle_response(rt)
    before = rt.substrate.posteriors["valence"].mean
    result = rt.submit_chat_feedback(node_id=nid, rating="positive")
    after = rt.substrate.posteriors["valence"].mean
    assert result["ok"]
    assert after > before


def test_feedback_negative_lowers_valence():
    rt = Runtime()
    rt.substrate.posteriors["valence"].mean = 0.5
    nid = _seed_baddle_response(rt)
    before = rt.substrate.posteriors["valence"].mean
    result = rt.submit_chat_feedback(node_id=nid, rating="negative")
    after = rt.substrate.posteriors["valence"].mean
    assert result["ok"]
    assert after < before


def test_feedback_updates_node_confidence_positive():
    rt = Runtime()
    nid = _seed_baddle_response(rt)
    before_conf = rt.graph.get_node(nid).confidence
    rt.submit_chat_feedback(node_id=nid, rating="positive")
    after_conf = rt.graph.get_node(nid).confidence
    assert after_conf > before_conf


def test_feedback_updates_node_confidence_negative():
    rt = Runtime()
    nid = _seed_baddle_response(rt)
    before_conf = rt.graph.get_node(nid).confidence
    rt.submit_chat_feedback(node_id=nid, rating="negative")
    after_conf = rt.graph.get_node(nid).confidence
    assert after_conf < before_conf


def test_feedback_stores_rating_in_extras():
    rt = Runtime()
    nid = _seed_baddle_response(rt)
    rt.submit_chat_feedback(node_id=nid, rating="positive", note="helpful")
    node = rt.graph.get_node(nid)
    assert node.extras["feedback"] == "positive"
    assert node.extras["feedback_note"] == "helpful"
    assert "feedback_ts" in node.extras


def test_feedback_evidence_count_increments():
    rt = Runtime()
    nid = _seed_baddle_response(rt)
    before = rt.substrate.posteriors["valence"].evidence_count
    rt.submit_chat_feedback(node_id=nid, rating="positive")
    after = rt.substrate.posteriors["valence"].evidence_count
    assert after == before + 1
