"""Probe: wave-only daydream — the resonance-walk mechanism.

The claim: an idle substrate that surfaces a memory REINSTATES it
(runtime._daydream_drift), so the state drifts into that memory's neighbourhood
and the NEXT recall surfaces a NEIGHBOUR — a walk through memory emerges from the
per-tick spontaneous recall that already runs (no LLM, no engine).

spontaneous_recall itself fires only on a sharp z>2σ outlier (so it never spams
the chat) — the walk is therefore a sequence of SALIENT hops, not a smooth sweep.
Rather than fight that gate with synthetic geometry, this probe checks the core
mechanism deterministically:

  1. drift moves BOTH channels — felt (body + mood) and semantic (cortical «what»).
  2. associative momentum — surfacing memory A pulls the state CLOSER to A's
     neighbour A' than it was, so A's neighbours become more recallable next: the
     step that makes a walk possible.
  3. idle gating — recent user activity → _user_present() True → the tick skips
     the drift (no mid-dialogue hijack).

Live (preview): leave the substrate idle with real ingested content and watch the
chat surface a CHAIN of «◊ думает о…» bubbles drifting by feeling and topic.

Run: python scripts/daydream_probe.py
"""
import os
import sys

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.phase_memory import phase_proximity  # noqa: E402
from process.search_memory import felt_resonance_weights  # noqa: E402
from api.runtime import Runtime  # noqa: E402
from api.runtime_affect import _DAYDREAM_AFFECT_GAIN  # noqa: E402


def main():
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    rt.tick(3)
    ps, pe = rt.CORTICAL_PHONEMIC_SLOTS

    # Memory A and a NEIGHBOUR A' (close to A in felt-phase space), plus the
    # current state q0 sitting away from both.
    q0 = np.asarray(rt._state_phase_signature(), dtype=float)
    A = (q0 + 1.6) % (2 * np.pi)                 # a memory offset from now
    A_neighbour = (A + 0.25) % (2 * np.pi)       # close to A, far from q0
    w = felt_resonance_weights(int(q0.shape[0]))

    prox_neighbour_before = float(phase_proximity(q0, A_neighbour, weights=w))

    # ── 1. drift moves both channels ──
    body_before = np.asarray(rt.loop.state.body, dtype=float).copy()
    cort_before = rt._cortical_channels[ps:pe].copy()
    emission = {
        "text": "разговор про квантовую запутанность",
        "z": 3.0, "valence": 0.8,
        "state_phases": [float(x) for x in A],
    }
    rt._daydream_drift(emission)
    body_after = np.asarray(rt.loop.state.body, dtype=float)
    cort_after = rt._cortical_channels[ps:pe]
    felt_moved = float(np.abs(body_after[:3] - body_before[:3]).sum()) > 1e-6
    # A recalled feeling is re-evoked at REDUCED gain — «the echo, not the event»
    # (6c05c3b): wandering only COLOURS the mood, so a walk through charged
    # memories doesn't re-live each one and run away into rumination. Assert the
    # echo IS proportional to the memory's valence AND fainter than the lived 0.8.
    pending = rt.loop._pending_felt_valence
    mood_set = abs(pending - _DAYDREAM_AFFECT_GAIN * 0.8) < 1e-6 and pending < 0.8
    semantic_moved = float(np.abs(cort_after - cort_before).sum()) > 1e-6

    # let the felt update consume the pending valence so the signature reflects it
    rt.tick(1)
    q1 = np.asarray(rt._state_phase_signature(), dtype=float)
    prox_neighbour_after = float(phase_proximity(q1, A_neighbour, weights=w))

    # ── 2. associative momentum: closer to A's neighbour than before ──
    walked_toward_neighbourhood = prox_neighbour_after > prox_neighbour_before

    # ── 3. idle gating ──
    rt._mark_user_activity()
    present = rt._user_present()

    print("1. drift moves felt (body) :", "PASS" if felt_moved else "FAIL")
    print(f"   drift re-evokes mood     :", "PASS" if mood_set else "FAIL",
          f"(echo {pending:+.3f} = {_DAYDREAM_AFFECT_GAIN}x0.8, fainter than lived)")
    print("   drift moves semantic     :", "PASS" if semantic_moved else "FAIL")
    print(f"2. proximity to A's neighbour {prox_neighbour_before:+.3f} -> "
          f"{prox_neighbour_after:+.3f}")
    print("   associative momentum     :", "PASS" if walked_toward_neighbourhood else "FAIL")
    print("3. recent activity -> present:", "PASS" if present else "FAIL")

    ok = (felt_moved and mood_set and semantic_moved
          and walked_toward_neighbourhood and present)
    print("\n" + ("wave-only daydream walk mechanism: OK" if ok else "FAILED"))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
