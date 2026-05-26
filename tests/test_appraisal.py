"""Directional appraisal — surprise → arousal (NE/ACh) + signed valence
(own ΔF + Yerkes-Dodson). Pure functions + the runtime application."""
import numpy as np

from core.appraisal import (
    VALENCE_YD_WEIGHT, appraise_valence, arousal_offsets,
    precision_weighted_surprise, yerkes_dodson,
)
from core.projections import RUSSELL_FELT_FLOOR, russell_emotion
from api.runtime import Runtime


def test_yerkes_dodson_inverted_u():
    assert abs(yerkes_dodson(0.3) - 1.0) < 1e-9        # peak at the optimum
    assert abs(yerkes_dodson(0.0)) < 1e-9              # 0 at zero
    assert abs(yerkes_dodson(0.6)) < 1e-9              # 0 at 2·optimum
    assert yerkes_dodson(0.9) < 0                       # negative past 2·optimum (overwhelm)


def test_arousal_scales_with_surprise():
    assert arousal_offsets(0.0) == (0.0, 0.0)
    ne, ach = arousal_offsets(1.0)
    assert ne > ach > 0                                 # NE leads, ACh smaller


def test_jolt_arousal_reaches_felt_floor():
    # A clear jolt (surprise ≈ 0.6) lifts russell arousal = (chem[2]−0.5)·2 = 2·NE·s
    # to the observability floor → felt at once (the startle), mirroring valence.
    ne, _ = arousal_offsets(0.6)
    assert 2.0 * ne >= RUSSELL_FELT_FLOOR


def test_valence_cold_start_is_yerkes_dodson():
    # delta_f = 0 (cold substrate) → valence is the Yerkes-Dodson term only.
    assert appraise_valence(0.3, 0.0) > 0               # moderate surprise → engaged
    assert appraise_valence(0.95, 0.0) < 0              # extreme surprise → unease


def test_valence_delta_f_friston_preference():
    # Moving toward the attractor (F↓, Δ<0) is pleasant; away (F↑) unpleasant.
    toward = appraise_valence(0.3, -0.5)
    away = appraise_valence(0.3, +0.5)
    assert toward > away


def test_peak_engagement_reaches_felt_floor():
    # The valence gain is anchored to the affect observability floor: a push at the
    # Yerkes-Dodson optimum must produce a valence that actually surfaces (not «нейтрально»).
    assert VALENCE_YD_WEIGHT >= RUSSELL_FELT_FLOOR          # linkage invariant
    assert appraise_valence(0.3, 0.0) >= RUSSELL_FELT_FLOOR  # peak valence crosses the floor


def test_engaged_push_lifts_valence_into_felt_range():
    # A single optimal-engagement push should move the FELT state across the floor →
    # russell_emotion stops reading «нейтрально» (the sign now colours the substrate).
    rt = Runtime(auto_load=False)
    rt._appraise_and_apply(0.3)
    assert float(rt.loop.state.aux[0]) >= RUSSELL_FELT_FLOOR * 0.9
    assert russell_emotion(rt.loop.state)["label_ru"] != "нейтрально"


def test_overwhelming_push_dips_valence_negative():
    # Extreme surprise (past 2·optimum) → Yerkes-Dodson negative → felt unease.
    rt = Runtime(auto_load=False)
    rt._appraise_and_apply(0.95)
    assert float(rt.loop.state.aux[0]) < 0


def test_precision_weighted_surprise_blends_by_focus():
    # Probe matches the «weather» (prox_global=+1) but jumps from the «thread»
    # (prox_context=-1): an OPEN substrate (focus=0) shrugs, a FOCUSED one jolts.
    assert precision_weighted_surprise(1.0, -1.0, 0.0) == 0.0   # trust the weather
    assert precision_weighted_surprise(1.0, -1.0, 1.0) == 1.0   # trust the thread
    assert abs(precision_weighted_surprise(1.0, -1.0, 0.5) - 0.5) < 1e-9
    # Clamps to [0,1] for out-of-range focus.
    assert 0.0 <= precision_weighted_surprise(-1.0, -1.0, 2.0) <= 1.0


def test_surprising_input_raises_arousal():
    rt = Runtime(auto_load=False)
    rt._cortical_text_adapter.encode = lambda t, e, v=np.zeros(8): v
    rt._absorb_input_surprise("a")                      # expectation = zeros
    rt._cortical_text_adapter.encode = lambda t, e, v=np.full(8, np.pi): v
    ap_before = float(rt.loop.state.chem[2])            # aperture (NE)
    rt._absorb_input_surprise("b")
    assert float(rt.loop.state.chem[2]) > ap_before     # surprise → arousal up
    assert "valence" in rt._last_input_surprise
