"""Live-typing tone — cortical coherence DRIFT couples CONTINUOUSLY into the felt
cone (engagement = tighten K, openness = loosen K). ΔK ∝ measured dR — no threshold,
no cooldown, no fixed delta (the appraisal pattern)."""
import time

from api.runtime import Runtime


def _present_typing(rt):
    rt._live_typing_active = True
    rt._last_user_activity_ts = time.time()
    rt._user_present_window_seconds = 90.0
    rt._last_cortical_tone = None


def _set_cortex(rt, R, D):
    cr = rt.substrate.cortical_resonator
    cr.coherence = lambda: R
    cr.distinctness = lambda: D


def _ksum(rt):
    # Off-diagonal coupling sum (diagonal is held at 0) — rises when K tightens.
    return float(rt.substrate.phase_dynamics.K.sum())


def test_engagement_tightens_k_on_rising_coherence():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._cortical_tone_coh_ema = 0.2          # low baseline
    _set_cortex(rt, R=0.6, D=0.2)            # coherence above its mean → dR > 0
    before = _ksum(rt)
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone["effect"] == "engagement"
    assert _ksum(rt) > before                # tightened (uniform +offset ∝ dR)


def test_openness_loosens_k_on_scattering_field():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._cortical_tone_coh_ema = 0.5          # baseline high
    _set_cortex(rt, R=0.3, D=0.45)           # coherence below its mean → dR < 0
    before = _ksum(rt)
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone["effect"] == "openness"
    assert _ksum(rt) < before                # loosened (signed negative magnitude)


def test_k_nudge_scales_with_drift():
    # The invariant that replaces the old threshold+cooldown: the coupling is
    # CONTINUOUS and proportional — a bigger coherence drift moves K more.
    def nudge(dR):
        rt = Runtime(auto_load=False)
        _present_typing(rt)
        rt._cortical_tone_coh_ema = 0.3
        _set_cortex(rt, R=0.3 + dR, D=0.2)
        before = _ksum(rt)
        rt._apply_cortical_tone()
        return abs(_ksum(rt) - before)

    assert nudge(0.4) > nudge(0.1) > 0.0


def test_no_tone_when_not_typing():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._live_typing_active = False           # buffer empty / not typing
    _set_cortex(rt, R=0.9, D=0.1)
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone is None


def test_no_tone_when_user_absent():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._last_user_activity_ts = time.time() - 1000.0  # away
    rt._cortical_tone_coh_ema = 0.2
    _set_cortex(rt, R=0.6, D=0.2)
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone is None
