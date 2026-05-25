"""Stylometry + identity channel — person-discriminative «hand» (style + cadence),
and the runtime unfamiliarity signal it drives."""
import numpy as np

from core.stylometry import (
    IDENTITY_DIM,
    STYLE_DIM,
    cadence_vector,
    form_distance,
    identity_vector,
    style_vector,
)
from api.runtime import Runtime


def test_style_vector_shape_and_determinism():
    v = style_vector("привет, как дела?")
    assert v.shape == (STYLE_DIM,)
    assert np.array_equal(v, style_vector("привет, как дела?"))


def test_style_distinguishes_hands():
    terse = style_vector("ок норм да")
    formal = style_vector("Здравствуйте! Не могли бы Вы, пожалуйста, уточнить детали?")
    assert form_distance(terse, formal) > 0.1


def test_cadence_vector():
    assert np.array_equal(cadence_vector(None), np.zeros(3))
    cv = cadence_vector({"mean": 250, "std": 100, "n": 10})
    assert cv.shape == (3,)
    assert np.all(cv >= 0) and np.all(cv <= 1)


def test_identity_vector_length_and_self_distance():
    v = identity_vector("привет", {"mean": 200, "std": 50})
    assert v.shape == (IDENTITY_DIM,)
    assert form_distance(v, v) == 0.0


def test_unfamiliarity_rises_for_a_different_hand():
    rt = Runtime(auto_load=False)
    rt._cortical_text_adapter.encode = lambda t, e: np.zeros(8)  # isolate identity
    for _ in range(4):
        rt._absorb_input_surprise("ок норм да збс")     # habituate a terse hand
    familiar = rt._identity_unfamiliarity
    rt._absorb_input_surprise(
        "Здравствуйте! Не могли бы Вы, пожалуйста, уточнить детали запроса?")
    assert rt._last_identity["form_surprise"] > 0.05
    assert rt._identity_unfamiliarity > familiar


def test_familiar_hand_stays_low():
    rt = Runtime(auto_load=False)
    rt._cortical_text_adapter.encode = lambda t, e: np.zeros(8)
    for _ in range(5):
        rt._absorb_input_surprise("ок норм да збс")
    assert rt._last_identity["form_surprise"] < 0.1
    assert rt._last_identity["familiar"] is True
