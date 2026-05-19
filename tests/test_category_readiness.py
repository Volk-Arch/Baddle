"""CategoryReadiness primitive — fuzzy formula + KDE math + persistence."""

from __future__ import annotations

import numpy as np
import pytest

from core.category_readiness import (
    CANONICAL_CATEGORIES,
    CATEGORY_FORMULAS,
    CategoryReadiness,
)


@pytest.fixture()
def cr():
    return CategoryReadiness()


# ── Prior formulas ──────────────────────────────────────────────────────


def test_all_canonical_categories_have_formula():
    assert set(CATEGORY_FORMULAS.keys()) == set(CANONICAL_CATEGORIES)
    assert len(CANONICAL_CATEGORIES) == 8


def test_work_formula_peaks_for_focused_engaged_state(cr):
    """Work readiness highest when DA high + 5HT high + NE mid + GABA low."""
    chem_work_ready = np.array([0.8, 0.8, 0.65, 0.5, 0.2])
    chem_overload = np.array([0.5, 0.3, 1.0, 0.5, 0.0])
    assert cr.readiness("work", chem_work_ready) > cr.readiness("work", chem_overload)


def test_creative_peaks_for_high_plasticity_low_5ht(cr):
    """Creative wants loose priors + high learning capacity."""
    chem_create = np.array([0.7, 0.3, 0.45, 0.85, 0.3])
    chem_routine = np.array([0.4, 0.85, 0.3, 0.3, 0.6])
    assert cr.readiness("creative", chem_create) > cr.readiness("creative", chem_routine)


def test_routine_peaks_for_calm_stable(cr):
    """Routine = high 5HT + GABA + low NE (autopilot)."""
    chem_routine = np.array([0.5, 0.85, 0.2, 0.4, 0.85])
    chem_focused = np.array([0.8, 0.8, 0.65, 0.5, 0.2])
    assert cr.readiness("routine", chem_routine) > cr.readiness("routine", chem_focused)


def test_unknown_category_returns_zero(cr):
    chem = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    assert cr.readiness("not_a_category", chem) == 0.0


def test_short_chem_returns_zero(cr):
    assert cr.readiness("work", [0.5, 0.5]) == 0.0


# ── Cold-start vs observations ──────────────────────────────────────────


def test_cold_start_pure_prior(cr):
    """Без observations, readiness == prior formula value."""
    chem = np.array([0.8, 0.8, 0.65, 0.5, 0.2])
    val_prior = float(CATEGORY_FORMULAS["work"](chem))
    val_cold = cr.readiness("work", chem)
    assert val_cold == pytest.approx(val_prior, abs=1e-9)


def test_observations_pull_readiness_toward_observed_kernels(cr):
    """After absorbing chem-during-work observations, readiness at
    similar chem rises (KDE component lights up)."""
    # Absorb 20 кernels clustered around а specific chem profile.
    cluster_centre = np.array([0.55, 0.55, 0.55, 0.55, 0.55])
    for _ in range(20):
        cr.absorb("work", cluster_centre + np.random.normal(0, 0.01, 5))

    val_at_cluster = cr.readiness("work", cluster_centre)
    val_far_away = cr.readiness("work", np.array([0.05, 0.05, 0.95, 0.95, 0.95]))
    assert val_at_cluster > val_far_away


def test_observation_count_tracks_per_cat(cr):
    cr.absorb("work", [0.5] * 5)
    cr.absorb("work", [0.6] * 5)
    cr.absorb("social", [0.4] * 5)
    assert cr.observation_count("work") == 2
    assert cr.observation_count("social") == 1
    assert cr.observation_count() == 3


def test_max_per_cat_caps_kernel_count(cr):
    cr.max_per_cat = 5
    for i in range(20):
        cr.absorb("work", [0.5] * 5)
    assert cr.observation_count("work") == 5


def test_absorb_invalid_cat_drops_silently(cr):
    cr.absorb("nonsense", [0.5] * 5)
    cr.absorb(None, [0.5] * 5)
    assert cr.observation_count() == 0


def test_short_chem_absorb_dropped(cr):
    cr.absorb("work", [0.5, 0.5])  # only 2 axes
    assert cr.observation_count("work") == 0


# ── readiness_all + normalisation ───────────────────────────────────────


def test_readiness_all_returns_all_canonical_cats(cr):
    chem = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    result = cr.readiness_all(chem)
    assert set(result.keys()) == set(CANONICAL_CATEGORIES)


def test_readiness_all_normalize_sums_к_one(cr):
    chem = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    result = cr.readiness_all(chem, normalize=True)
    assert sum(result.values()) == pytest.approx(1.0, abs=1e-6)


# ── Persistence round-trip ──────────────────────────────────────────────


def test_round_trip_preserves_observations():
    cr = CategoryReadiness()
    cr.absorb("work", [0.7, 0.6, 0.5, 0.4, 0.3])
    cr.absorb("work", [0.6, 0.7, 0.5, 0.5, 0.4])
    cr.absorb("creative", [0.8, 0.3, 0.5, 0.85, 0.3])

    cr2 = CategoryReadiness.from_dict(cr.to_dict())
    assert cr2.observation_count("work") == 2
    assert cr2.observation_count("creative") == 1
    test_chem = np.array([0.65, 0.65, 0.5, 0.45, 0.35])
    assert cr.readiness("work", test_chem) == pytest.approx(
        cr2.readiness("work", test_chem), abs=1e-9,
    )


def test_round_trip_filters_invalid_observations():
    """from_dict drops chem vectors с less than 5 axes."""
    d = {
        "observed": {
            "work": [[0.5, 0.5, 0.5, 0.5, 0.5], [0.3, 0.3]],  # second invalid
        }
    }
    cr = CategoryReadiness.from_dict(d)
    assert cr.observation_count("work") == 1


def test_round_trip_drops_unknown_cats():
    d = {"observed": {"alien": [[0.5] * 5]}}
    cr = CategoryReadiness.from_dict(d)
    assert cr.observation_count("alien") == 0
