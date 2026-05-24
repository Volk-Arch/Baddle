"""substrate_llm_params — the full cone→optics map: Q-factor (cone sharpness)
projects onto every LLM sampling axis (aperture temp/top_p, depth top_k,
rotation frequency/presence penalty)."""

import core.projections as proj

_KEYS = {"temperature", "top_p", "top_k", "frequency_penalty", "presence_penalty"}


def test_sharp_cone_is_precise():
    p = proj.substrate_llm_params(1.0)            # high Q = laser / code
    assert set(p) == _KEYS
    assert p["temperature"] == 0.1               # clamp(1−1) → floor
    assert p["top_p"] == 0.95                     # clamp(1.0) → ceil
    assert p["top_k"] == proj._LLM_TOP_K_MIN      # focused, anti-hallucination
    assert p["frequency_penalty"] == 0.0          # no rotation needed
    assert p["presence_penalty"] == 0.0


def test_wide_cone_is_exploratory():
    p = proj.substrate_llm_params(0.0)            # low Q = brainstorm / DMN
    assert p["temperature"] == 1.0
    assert p["top_p"] == 0.7                       # clamp(0.5) → floor
    assert p["top_k"] == proj._LLM_TOP_K_MAX       # peek into the shadows
    assert p["frequency_penalty"] == proj._LLM_FREQ_PENALTY_MAX
    assert p["presence_penalty"] == proj._LLM_PRES_PENALTY_MAX


def test_monotonic_in_q():
    sharp = proj.substrate_llm_params(0.9)
    wide = proj.substrate_llm_params(0.1)
    assert wide["temperature"] > sharp["temperature"]
    assert wide["top_k"] > sharp["top_k"]
    assert wide["frequency_penalty"] > sharp["frequency_penalty"]
    assert wide["presence_penalty"] > sharp["presence_penalty"]
    assert wide["top_p"] < sharp["top_p"]


def test_clamps_out_of_range_q():
    assert proj.substrate_llm_params(5.0) == proj.substrate_llm_params(1.0)
    assert proj.substrate_llm_params(-5.0) == proj.substrate_llm_params(0.0)
