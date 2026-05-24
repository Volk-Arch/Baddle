"""Метрики-вопросы — the substrate can answer «почему ты так?» because the state
prefix now carries the driver (the «кто вносит вклад» attribution) in HUMAN words.

Contract test on the choke point: build_state_prefix names the guilty axis (human
label, no raw axis name, no number) when balance leaves its corridor, and stays
quiet in-corridor so normal replies don't carry telemetry. The actual phrasing of
the answer is the LLM's job (verified live), but the GROUNDING must be present.
"""
from __future__ import annotations

import numpy as np

from core.soul import Substrate
from core.state_vector import StateVector
from process.llm_gateway import build_state_prefix


def _state(da, hyst, ne, ach, gaba) -> StateVector:
    return StateVector(
        chem=np.array([da, hyst, ne, ach, gaba]),
        aux=np.array([0.5, 0.5, 0.0]),
        body=np.zeros(3),
    )


def test_prefix_names_driver_when_balance_down_ru():
    # ACh crashed → balance спад, guilty axis ACh → human «обучаемость низко».
    p = build_state_prefix(_state(0.6, 0.5, 0.6, 0.1, 0.5), Substrate.fresh(seed=0), lang="ru")
    assert "почему" in p
    assert "обучаемость" in p          # human label, not «ACh»
    assert "просел" in p               # band спад
    assert "ACh" not in p              # no raw axis name leaks


def test_prefix_quiet_when_balance_in_corridor():
    # balance 1.0 → норма → no «почему» line (normal replies stay clean).
    p = build_state_prefix(_state(1.0, 1.0, 1.0, 1.0, 1.0), Substrate.fresh(seed=0), lang="ru")
    assert "почему:" not in p


def test_prefix_driver_human_words_en():
    p = build_state_prefix(_state(0.6, 0.5, 0.6, 0.1, 0.5), Substrate.fresh(seed=0), lang="en")
    assert "why:" in p
    assert "learning" in p
    assert "balance down" in p


def test_prefix_overheat_names_driver():
    # All numerator high, denom low → balance перегрет → driver named.
    p = build_state_prefix(_state(1.4, 0.3, 1.4, 1.4, 0.3), Substrate.fresh(seed=0), lang="ru")
    assert "почему" in p
    assert "перегрет" in p
