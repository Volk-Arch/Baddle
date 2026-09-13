"""Cold-start priors for the posterior bank.

`median_baddle.json` next to this module holds one (mean, variance) per chem axis — the seed
`SuppressionPosterior.from_prior` reads to set the kernel bandwidth. The bank itself starts
EMPTY (max-entropy): no kernel is planted from the prior; kernels come only from lived outcomes.
"""
from __future__ import annotations

import json
from pathlib import Path

_PRIOR_FILE = Path(__file__).parent / "median_baddle.json"
_PRIOR_CACHE: dict | None = None


def _load_prior() -> dict:
    """Load median_baddle.json once. A missing file raises — the prior ships with the code."""
    global _PRIOR_CACHE
    if _PRIOR_CACHE is None:
        _PRIOR_CACHE = json.loads(_PRIOR_FILE.read_text(encoding="utf-8"))
    return _PRIOR_CACHE


def get_axis_prior(axis_name: str) -> tuple[float, float]:
    """(mean, variance) cold-start prior of a chem axis. An axis the file does not carry raises."""
    entry = _load_prior()["axes"][axis_name]
    return float(entry["mean"]), float(entry["variance"])


def make_default_posteriors() -> dict:
    """The posterior bank — one empty `SuppressionPosterior` per CHEM axis, cold-started from the
    prior. Chem only: these are the banks the SDE reads (`denoising_step`), the dialogue RPE absorbs
    into and `q_factor` averages; aux (valence/agency/burnout) has no bank — it relaxes toward the
    felt-sense."""
    from .state_vector import CHEM_AXES
    from .suppression_posterior import SuppressionPosterior
    return {name: SuppressionPosterior.from_prior(name) for name in CHEM_AXES}
