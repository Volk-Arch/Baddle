"""Phase 3c chunk 4a — precision-weighted state map.

4F trauma-response decomposition + neuropsychiatric signature shifts + the
4 bipolar balance scales. Ported from V1 substrate/precision_map.py — pure
projections over chem axes + posterior precision.
"""

from core.precision_map import (
    ALL_ANCHORS,
    FOUR_F_KEYS,
    SIGNATURE_KEYS,
    _4F_ANCHORS,
    _SIGNATURE_ANCHORS,
    four_f_response,
    list_anchors,
    nearest_precision_label,
    precision_proximities,
    precision_scales,
    renormalised_subset,
    syndrome_proximities,
)


# ── Anchor data ──────────────────────────────────────────────────────────


def test_anchor_groups():
    assert len(_4F_ANCHORS) == 4
    assert len(_SIGNATURE_ANCHORS) == 6
    assert len(ALL_ANCHORS) == 10
    assert FOUR_F_KEYS == ("fight", "flight", "freeze", "fawn")
    assert len(SIGNATURE_KEYS) == 6


def test_anchor_chem_coords_in_unit_range():
    for anchor in ALL_ANCHORS:
        _key, *chem5, _sig, _emoji, _label, _advice = anchor
        assert len(chem5) == 5
        for c in chem5:
            assert 0.0 <= c <= 1.0


# ── precision_proximities ────────────────────────────────────────────────


def test_precision_proximities_sums_to_one():
    prox = precision_proximities(0.5, 0.5, 0.5, 0.5, 0.5)
    assert len(prox) == 10
    assert abs(sum(prox.values()) - 1.0) < 1e-9
    assert all(0.0 <= v <= 1.0 for v in prox.values())


def test_precision_proximities_peaks_at_nearest_anchor():
    # exactly at the `fight` anchor's chem coords → fight is the closest
    prox = precision_proximities(0.75, 0.45, 0.55, 0.40, 0.30)
    assert max(prox, key=prox.get) == "fight"


def test_precision_proximities_with_precision_dict_shifts_result():
    """A low-precision-everywhere posterior pulls toward flat_precision
    (its signature is all_precision_low)."""
    chem = (0.5, 0.5, 0.5, 0.5, 0.5)
    low = {"gain": 0.1, "valence": 0.1, "agency": 0.1}
    high = {"gain": 0.9, "valence": 0.9, "agency": 0.9}
    prox_low = precision_proximities(*chem, low)
    prox_high = precision_proximities(*chem, high)
    assert prox_low["flat_precision"] > prox_high["flat_precision"]


# ── four_f_response / syndrome_proximities ───────────────────────────────


def test_four_f_response_four_keys_sum_to_one():
    f = four_f_response(0.5, 0.5, 0.5, 0.5, 0.5)
    assert set(f) == set(FOUR_F_KEYS)
    assert abs(sum(f.values()) - 1.0) < 1e-3


def test_syndrome_proximities_six_keys_sum_to_one():
    s = syndrome_proximities(0.5, 0.5, 0.5, 0.5, 0.5)
    assert set(s) == set(SIGNATURE_KEYS)
    assert abs(sum(s.values()) - 1.0) < 1e-3


def test_renormalised_subset():
    prox = {"a": 0.2, "b": 0.2, "c": 0.6}
    sub = renormalised_subset(prox, ["a", "b"])
    assert abs(sum(sub.values()) - 1.0) < 1e-9
    assert sub["a"] == sub["b"] == 0.5


# ── nearest_precision_label ──────────────────────────────────────────────


def test_nearest_precision_label_at_fight_anchor():
    out = nearest_precision_label(0.75, 0.45, 0.55, 0.40, 0.30)
    assert out["key"] == "fight"
    assert "label" in out and "advice" in out and "emoji" in out
    assert out["distance"] >= 0.0


# ── precision_scales — the 4 bipolar balance scales ──────────────────────


def test_precision_scales_structure():
    scales = precision_scales(precision_proximities(0.5, 0.5, 0.5, 0.5, 0.5))
    assert len(scales) == 4
    for s in scales:
        assert {
            "key", "label", "left", "right", "position",
            "balanced", "dominant_side", "advice",
        } <= set(s)
        assert -1.0 <= s["position"] <= 1.0
        assert s["balanced"] == (abs(s["position"]) < 0.3)


def test_precision_scales_position_leans_left():
    # only the truth_source left anchors carry proximity → position −1
    prox = {a[0]: 0.0 for a in ALL_ANCHORS}
    prox["internal_dominance"] = 0.5
    prox["fight"] = 0.5
    ts = {s["key"]: s for s in precision_scales(prox)}["truth_source"]
    assert ts["position"] == -1.0
    assert ts["dominant_side"] == "left"
    assert ts["balanced"] is False


def test_precision_scales_balanced_when_even():
    # one left anchor + one right anchor, equal weight → position 0
    prox = {a[0]: 0.0 for a in ALL_ANCHORS}
    prox["internal_dominance"] = 0.5   # truth_source left
    prox["sensory_lock"] = 0.5         # truth_source right
    ts = {s["key"]: s for s in precision_scales(prox)}["truth_source"]
    assert ts["position"] == 0.0
    assert ts["balanced"] is True


# ── list_anchors ─────────────────────────────────────────────────────────


def test_list_anchors():
    anchors = list_anchors()
    assert len(anchors) == 10
    assert {a["category"] for a in anchors} == {"4f", "signature"}


# ── Runtime integration ──────────────────────────────────────────────────


def test_state_snapshot_includes_precision_map():
    from api.runtime import Runtime
    rt = Runtime()
    snap = rt.state_snapshot()
    assert set(snap["four_f_response"]) == set(FOUR_F_KEYS)
    assert set(snap["syndrome_proximities"]) == set(SIGNATURE_KEYS)
    assert len(snap["balance_scales"]) == 4
    assert abs(sum(snap["four_f_response"].values()) - 1.0) < 1e-3
