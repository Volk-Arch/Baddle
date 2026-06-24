"""selective_axis_probe — is a RELATION a resonance on a CHOSEN axis, absent from the whole-vector cosine?

Igor 2026-06-23 (ontology-v3 reframe). Relations can't be STORED (infinitely many edge-types, «всё связано
со всем»); the ontology already says so — `[35]` резонатор не хранит, а настраивается · `[43]` точка несёт
тень целого · `[37]` внимание = сужение конуса. So a relation is a resonance on a CHOSEN projection (axis):
зонт and дождь are far AS WHOLES (low cosine, never co-occur) but resonate on the axis «вода». «Тип связи» =
which axis the cone is narrowed onto — ONE mechanism (project + resonate), infinitely many axes (data, not code).

This probe measures whether that holds, AND finds the BOUNDARY:
  · FEATURE pairs (зонт–дождь / вода) — distant wholes sharing a SEMANTIC feature → both project high on the
    feature axis (a word anchor). Expect: resonance-on-axis ≫ mutual cosine.
  · STRUCT pairs (ядро–отец / центр) — the axis is a STRUCTURAL slot (position in a configuration), NOT a
    semantic feature. «отец» isn't lexically about «центр». Expect: the word-anchor projection FAILS here →
    structural role needs configuration/centrality, not a semantic axis (the boundary of word-projection).
  · CONTROL (зонт–дождь / музыка) — WRONG axis → no resonance (the cone must be on the RIGHT axis).

resonance_on_axis(A,B,axis) = min(cos(A,axis), cos(B,axis))  — both must project onto the axis.
lift = resonance_on_axis − cos(A,B)  — the connection the axis reveals that the whole-vector cosine misses.

Run (real embedder):  python scripts/selective_axis_probe.py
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

FEATURE = [  # distant wholes, share a SEMANTIC feature axis
    ("зонт", "дождь", "вода"),
    ("рыба", "корабль", "вода"),
    ("солнце", "лампа", "свет"),
    ("пчела", "цветок", "мёд"),
]
STRUCT = [  # the axis is a STRUCTURAL slot (role-position), not a semantic feature
    ("ядро", "отец", "центр"),
    ("электрон", "ребёнок", "периферия"),
    ("столица", "сердце", "центр"),
]
CONTROL = [  # WRONG axis — the cone is narrowed onto an irrelevant feature
    ("зонт", "дождь", "музыка"),
    ("солнце", "лампа", "вода"),
]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    print(f"encoder: {type(enc).__name__}\n", flush=True)
    cache: dict[str, np.ndarray] = {}

    def emb(w):
        if w not in cache:
            e = np.asarray(enc.encode(w), dtype=float)
            cache[w] = e / (np.linalg.norm(e) or 1.0)
        return cache[w]

    def cos(a, b):
        return float(emb(a) @ emb(b))

    def row(a, b, axis):
        mutual = cos(a, b)
        pa, pb = cos(a, axis), cos(b, axis)
        res = min(pa, pb)
        return mutual, pa, pb, res, res - mutual

    def block(title, pairs):
        print(f"── {title} ──")
        print(f"   {'pair':<20}{'axis':<12}{'mutual':>8}{'projA':>7}{'projB':>7}{'res':>7}{'lift':>7}")
        lifts = []
        for a, b, ax in pairs:
            mutual, pa, pb, res, lift = row(a, b, ax)
            lifts.append(lift)
            print(f"   {a+'–'+b:<20}{ax:<12}{mutual:>8.3f}{pa:>7.3f}{pb:>7.3f}{res:>7.3f}{lift:>+7.3f}")
        return float(np.mean(lifts))

    feat_lift = block("FEATURE (semantic axis)", FEATURE)
    print()
    struct_lift = block("STRUCT (role-position axis)", STRUCT)
    print()
    ctrl_lift = block("CONTROL (wrong axis)", CONTROL)

    print("\n── verdict ──")
    print(f"   FEATURE mean lift {feat_lift:+.3f}  |  STRUCT mean lift {struct_lift:+.3f}  |  "
          f"CONTROL mean lift {ctrl_lift:+.3f}")
    feature_works = feat_lift > 0.10 and feat_lift > ctrl_lift + 0.08
    struct_works = struct_lift > 0.10
    print("   " + (
        "FEATURE projection WORKS — a chosen semantic axis reveals a connection the whole-vector cosine\n"
        "   misses (зонт–дождь via вода), and the WRONG axis doesn't. One mechanism (project+resonate)."
        if feature_works else
        "FEATURE projection WEAK — the word-anchor axis doesn't separate connected pairs from the control."))
    print("   " + (
        "STRUCT projection ALSO works via a word-anchor — role-position rides a semantic axis too."
        if struct_works else
        "STRUCT projection FAILS via word-anchor (as expected) — a structural role (центр of a CONFIGURATION)\n"
        "   isn't a semantic feature of its filler; «отец» isn't about «центр». The boundary: feature-links\n"
        "   are word-axis projections; structural roles need the CONFIGURATION (centrality), not a semantic axis."))


if __name__ == "__main__":
    main()
