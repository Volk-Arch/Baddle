"""Smoke of the rewrite (not a measurement): the house is born, lives 5 s, hears a sentence, saves to a TEMP path and strictly
reloads. Run from the tree root: python _wr/smoke.py. Adapted for M3: `Runtime._mass` is gone (the sleep pressure is a reading
of the medium, `BeliefCore.pressure`); the reload check reads the medium's synapses and sums from outside; an imposed night
(`Runtime.sleep(span_s)`) is exercised after the reload."""
import os
import sys
import tempfile

sys.path.insert(0, os.getcwd())
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

from house.runtime import Runtime  # noqa: E402
from speech.conversation import read_into_field  # noqa: E402


def mass(rt):
    import torch
    bc = rt.substrate.belief_core
    return float(bc.E.sum() + 0.5 * bc.A.sum()) + float(torch.linalg.vector_norm(bc.lex, dim=1).sum()) / bc.n ** 0.5


rt = Runtime(auto_load=False)
rt.live(2.0)
laid = read_into_field(rt, "кот видит большую собаку. собака бежит к маленькому дому.", "user_message")
rt.hear_out(laid["end"])
rt.live(3.0)
print("theme:", rt.theme(12))
path = os.path.join(tempfile.mkdtemp(prefix="baddle_smoke_"), "smoke.json")
with rt._core:
    m0, n0, p0 = mass(rt), int(rt.substrate.belief_core.live.sum()), rt.substrate.belief_core.pressure()
rt.save(path)
rt2 = Runtime(auto_load=False)
rt2._load_from_file(path)
with rt2._core:
    m1, n1, p1 = mass(rt2), int(rt2.substrate.belief_core.live.sum()), rt2.substrate.belief_core.pressure()
print("saved:", path, "· mass", round(m0, 4), "->", round(m1, 4), "· nodes", n0, "->", n1, "· pressure", round(p0, 4),
      "->", round(p1, 4))
assert n0 == n1 and abs(m0 - m1) <= 1e-3 and abs(p0 - p1) <= 1e-4, "strict reload changed the house"
rt2.live(1.0)
night = rt2.sleep(8 * 3600.0)
print("imposed night:", night, "· asleep", rt2.night.asleep, "· mouth busy", rt2.talk.busy(rt2._clock))
laid = read_into_field(rt2, "кот спит.", "user_message")
rt2.hear_out(laid["end"])
rt2.live(0.5)
print("after a word: asleep", rt2.night.asleep, "· mouth busy", rt2.talk.busy(rt2._clock))
assert not rt2.night.asleep and not rt2.talk.busy(rt2._clock), "the world's word did not wake the house"
print("SMOKE OK")
