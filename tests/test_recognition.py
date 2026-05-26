"""Recognition voice — when the hand reads unfamiliar, the substrate's state
prefix invites it to gently question «is this really you?» (spoken FROM state)."""
from types import SimpleNamespace

from core.soul import Substrate
from core.state_vector import StateVector
from process.llm_gateway import build_state_prefix


def _prefix(identity):
    sub = Substrate.fresh()
    state = StateVector()
    rt = SimpleNamespace(_last_identity=identity, _fragility_latest=None)
    return build_state_prefix(state, sub, runtime=rt, lang="ru")


def test_unfamiliar_hand_voices_recognition():
    p = _prefix({"familiar": False, "unfamiliarity": 0.4})
    assert "переспросить" in p


def test_familiar_hand_silent():
    p = _prefix({"familiar": True, "unfamiliarity": 0.0})
    assert "переспросить" not in p


def test_no_identity_silent():
    p = _prefix(None)
    assert "переспросить" not in p
