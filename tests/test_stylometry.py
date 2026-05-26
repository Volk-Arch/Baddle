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


def test_second_hand_spawns_profile_and_switch_recognised():
    # Multi-profile: a sustained 2nd hand becomes its OWN known profile (not perpetual
    # unfamiliarity); returning to the first hand is recognised as a switch. Cadence
    # (typing rhythm) is the discriminator — two people type at different speeds.
    rt = Runtime(auto_load=False)
    rt._cortical_text_adapter.encode = lambda t, e: np.zeros(8)  # isolate identity
    A, A_cad = "ок норм да збс", {"mean": 120, "std": 30}        # fast terse hand
    B, B_cad = ("Здравствуйте! Не могли бы Вы, пожалуйста, уточнить детали запроса?",
                {"mean": 420, "std": 160})                       # slow formal hand

    def push(text, cad):
        rt._pending_cadence = dict(cad)
        rt._absorb_input_surprise(text)

    for _ in range(4):                          # hand A → one known profile
        push(A, A_cad)
    assert rt._last_identity["n_profiles"] == 1
    assert rt._last_identity["active_profile"] == 0
    assert rt._last_identity["familiar"] is True
    for _ in range(5):                          # hand B sustained → a 2nd profile is born
        push(B, B_cad)
    assert rt._last_identity["n_profiles"] == 2
    assert rt._last_identity["active_profile"] == 1
    push(A, A_cad)                              # back to A → recognised as a switch
    assert rt._last_identity["active_profile"] == 0
    assert rt._last_identity["switched"] is True
    assert rt._last_identity["familiar"] is True


def test_identity_profiles_persist_across_save_load(tmp_path):
    # Known «hands» survive a restart — recognition isn't relearned from scratch.
    A, A_cad = "ок норм да збс", {"mean": 120, "std": 30}
    B, B_cad = ("Здравствуйте! Не могли бы Вы, пожалуйста, уточнить детали запроса?",
                {"mean": 420, "std": 160})

    def push(rt_, text, cad):
        rt_._cortical_text_adapter.encode = lambda t, e: np.zeros(8)
        rt_._pending_cadence = dict(cad)
        rt_._absorb_input_surprise(text)

    rt = Runtime(auto_load=False)
    for _ in range(4):
        push(rt, A, A_cad)
    for _ in range(5):
        push(rt, B, B_cad)
    assert rt._last_identity["n_profiles"] == 2
    saved_sig0 = rt._identity_profiles[0]["sig"].copy()

    path = tmp_path / "bundle.json"
    assert rt.save(str(path))["ok"] is True

    rt2 = Runtime(auto_load=False)               # fresh boot, then hydrate
    assert rt2.load(str(path))["ok"] is True
    assert len(rt2._identity_profiles) == 2
    assert np.allclose(rt2._identity_profiles[0]["sig"], saved_sig0)

    push(rt2, A, A_cad)                           # the first hand is still known
    assert rt2._last_identity["familiar"] is True
    assert rt2._last_identity["n_profiles"] == 2  # no spurious new profile
