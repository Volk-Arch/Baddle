"""Live-typing tone — cortical field response pre-tunes the felt cone
(engagement = converge, openness = diverge), gated + cooldown-bounded."""
import time

from api.runtime import Runtime


def _present_typing(rt):
    rt._live_typing_active = True
    rt._last_user_activity_ts = time.time()
    rt._user_present_window_seconds = 90.0
    rt._last_cortical_tone_ts = 0.0
    rt._cortical_tone_cooldown = 0.0
    rt._last_cortical_tone = None


def _set_cortex(rt, R, D):
    cr = rt.substrate.cortical_resonator
    cr.coherence = lambda: R
    cr.distinctness = lambda: D


def test_engagement_on_rising_coherence():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._cortical_tone_coh_ema = 0.2          # low baseline
    _set_cortex(rt, R=0.6, D=0.2)            # coherence jumps up → clicking
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone is not None
    assert rt._last_cortical_tone["effect"] == "engagement"


def test_openness_on_scattering_field():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._cortical_tone_coh_ema = 0.5          # baseline high
    _set_cortex(rt, R=0.3, D=0.45)           # coherence drops → field scatters
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone is not None
    assert rt._last_cortical_tone["effect"] == "openness"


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


def test_cooldown_blocks_second():
    rt = Runtime(auto_load=False)
    _present_typing(rt)
    rt._cortical_tone_cooldown = 999.0
    rt._cortical_tone_coh_ema = 0.2
    _set_cortex(rt, R=0.6, D=0.2)
    rt._apply_cortical_tone()
    first = rt._last_cortical_tone
    assert first is not None
    rt._cortical_tone_coh_ema = 0.2          # would fire again if not for cooldown
    rt._apply_cortical_tone()
    assert rt._last_cortical_tone is first    # unchanged within cooldown
