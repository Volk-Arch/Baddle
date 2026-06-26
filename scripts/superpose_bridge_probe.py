"""superpose_bridge_probe — can interference FIND the third (the link) without LLM? (Igor's «найти третье»)

Igor 2026-06-23. A relation is triadic A—R—B: input (first) + focus (second) → find the LINK R (third).
Claim to test: for a DIRECT structural analogy (ядро~отец, both play ЦЕНТР), the third is computable by
INTERFERENCE — superpose(A,B) destroys the differences and amplifies the SHARED part; the surviving
amplitude = strength of the link. If analog pairs superpose STRONGER than random pairs, the third is
findable by the wave — no LLM, no pre-planted role. If not, the role isn't in the direct overlap (it's a
relation to a CONFIGURATION, not a property of the filler) and the third must come from elsewhere.

amplitude(A,B) = mean |e^{iξ_A}+e^{iξ_B}| / 2  ∈ [0,1]  — per-oscillator interference, 1 = phases aligned.

Run (real embedder):  python scripts/superpose_bridge_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402

# distant-as-wholes but SAME structural role ЦЕНТР (centre of a configuration)
ANALOG = [("ядро", "отец"), ("солнце", "столица"), ("сердце", "вожак"), ("ядро", "столица")]
# distant AND no shared role — random pairs for the floor
NONANALOG = [("ядро", "дождь"), ("солнце", "стул"), ("сердце", "баг"), ("отец", "поезд")]
ALLWORDS = sorted({w for pair in ANALOG + NONANALOG for w in pair})


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    bc = rt.substrate.belief_core
    print(f"encoder: {type(enc).__name__}\n", flush=True)

    raw = {w: np.asarray(enc.encode(w), dtype=float) for w in ALLWORDS}
    rawn = {w: e / (np.linalg.norm(e) or 1.0) for w, e in raw.items()}
    for w in ALLWORDS:
        bc.plant_node(w, bc._project(raw[w]))

    def emb_cos(a, b):
        return float(rawn[a] @ rawn[b])

    def amp(a, b):
        _, amplitude = bc.superpose([a, b])
        return float(amplitude.mean()) / 2.0

    def block(title, pairs):
        print(f"── {title} ──")
        print(f"   {'pair':<18}{'emb_cos':>9}{'superpose_amp':>15}")
        amps = []
        for a, b in pairs:
            ec, am = emb_cos(a, b), amp(a, b)
            amps.append(am)
            print(f"   {a+'~'+b:<18}{ec:>9.3f}{am:>15.3f}")
        return float(np.mean(amps))

    a_amp = block("ANALOG (shared role ЦЕНТР)", ANALOG)
    print()
    n_amp = block("NON-ANALOG (random)", NONANALOG)

    # what does the interference of an analog pair DECODE to — does a «center»-ish pattern survive?
    ph, _ = bc.superpose(["ядро", "отец"])
    top = bc.decode(ph, bar=0.0)
    top3 = list(top.items())[:3]
    print(f"\n   decode(superpose(ядро,отец)) top: {top3}")

    print("\n── verdict ──")
    margin = a_amp - n_amp
    print(f"   ANALOG mean amp {a_amp:.3f}  |  NON-ANALOG mean amp {n_amp:.3f}  |  margin {margin:+.3f}")
    print("   " + (
        "INTERFERENCE FINDS THE THIRD — analog pairs superpose stronger than random → the shared structural\n"
        "   link survives the interference, no LLM / no pre-planted role needed for direct analogy."
        if margin > 0.05 else
        "INTERFERENCE DOESN'T FIND IT — analog ≈ random amplitude. The role is NOT in the direct overlap of\n"
        "   the two fillers (it's a relation to a CONFIGURATION, not a property of the word). Direct superpose\n"
        "   measures plain phase-similarity; the third must come from configuration / a given role (role-birth)."))


if __name__ == "__main__":
    main()
