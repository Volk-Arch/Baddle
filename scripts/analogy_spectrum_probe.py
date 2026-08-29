"""analogy_spectrum_probe — does |FFT(ξ)| carry STRUCTURAL form (the analogy carrier)?

Igor 2026-06-23. The offset T broke under tanh — a linear difference does not survive it. Next candidate for the wave-form
carrier: the SPECTRUM |FFT(ξ)| of the phase pattern — amplitudes of modes, invariant to a phase SHIFT
(«same melody, other key»), so it doesn't suffer the tanh-additivity problem (we take magnitudes, not
differences).

Test «форма та же, область другая» directly with CROSS-DOMAIN structural analogs — the SAME relational role
in different domains, where the EMBEDDING is far:
  · «центр»  (centre of a system): солнце / ядро атома / столица / сердце — astronomy/physics/geography/body
  · «поток»  (a flow):            река / кровь / время / ток
  · «граница»(a boundary):        берег / кожа / горизонт / стена
  · CONTROL (no shared role):     камень / число семь / грусть / вторник

For each word: emb (semantic), phases = belief_core._project(emb) (tanh), spec = |rfft(phases)|.
Compare WITHIN-role similarity across three carriers (emb cos, phase circ-cos, spectrum cos) against
CROSS-role + control. The carrier that scores HIGH within-role AND LOW cross — while emb-within stays LOW
(genuinely different domains) — is the one that holds structural form beyond raw semantics.

Verdict: if spectrum within > cross AND spectrum within > emb within → |FFT| carries form (build analogy on
the spectrum). If spectrum within ≈ cross ≈ control → the random tanh projection smears it; form is NOT in
the phase spectrum, and the carrier is the embedding itself.

Run (real embedder):  python scripts/analogy_spectrum_probe.py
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

GROUPS = {
    "центр":   ["солнце", "ядро атома", "столица страны", "сердце в теле"],
    "поток":   ["река", "кровь в венах", "течение времени", "электрический ток"],
    "граница": ["берег моря", "кожа тела", "горизонт", "крепостная стена"],
}
CONTROL = ["камень", "число семь", "грусть", "вторник"]


def _cos(u, v):
    d = (np.linalg.norm(u) * np.linalg.norm(v)) or 1.0
    return float(u @ v) / d


def _circ(pa, pb):
    return float(np.cos(np.asarray(pa) - np.asarray(pb)).mean())


def _mean_within(items, sim):
    s = n = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            s += sim(items[i], items[j]); n += 1
    return s / max(1, n)


def _mean_cross(a, b, sim):
    return float(np.mean([sim(x, y) for x in a for y in b]))


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    bc = rt.substrate.belief_core
    print(f"encoder: {type(enc).__name__}\n", flush=True)

    rep = {}  # word -> (emb, phases, spectrum)
    allw = [w for g in GROUPS.values() for w in g] + CONTROL
    for w in allw:
        e = np.asarray(enc.encode(w), dtype=float)
        p = np.asarray(bc._project(e), dtype=float)
        _s = np.abs(np.fft.rfft(p - p.mean()))        # DROP DC (all phases centre near π → DC dominates)
        spec = _s / (np.linalg.norm(_s) + 1e-9)       # normalised magnitude spectrum — shift-invariant form
        rep[w] = (e, p, spec)

    def carrier(idx):  # 0=emb, 1=phase, 2=spectrum
        sim = _circ if idx == 1 else _cos
        return sim

    names = ["emb", "phase", "spectr"]
    sims = [_cos, _circ, _cos]

    print("── WITHIN-role similarity (same role, different domains — is form shared?) ──")
    print(f"   {'role':>9}  {'emb':>6} {'phase':>6} {'spectr':>7}   (emb LOW = truly cross-domain)")
    within = {n: [] for n in names}
    for role, words in GROUPS.items():
        vals = []
        for ci, nm in enumerate(names):
            items = [rep[w][ci] for w in words]
            v = _mean_within(items, sims[ci])
            within[nm].append(v); vals.append(v)
        print(f"   {role:>9}  {vals[0]:6.3f} {vals[1]:6.3f} {vals[2]:7.3f}")

    print("\n── CROSS-role + CONTROL similarity (should be LOWER than within) ──")
    roles = list(GROUPS)
    print(f"   {'pair':>20}  {'emb':>6} {'phase':>6} {'spectr':>7}")
    cross = {n: [] for n in names}
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            vals = []
            for ci, nm in enumerate(names):
                a = [rep[w][ci] for w in GROUPS[roles[i]]]
                b = [rep[w][ci] for w in GROUPS[roles[j]]]
                v = _mean_cross(a, b, sims[ci]); cross[nm].append(v); vals.append(v)
            print(f"   {roles[i][:8]+'/'+roles[j][:8]:>20}  {vals[0]:6.3f} {vals[1]:6.3f} {vals[2]:7.3f}")
    # control vs all roles
    vals = []
    for ci, nm in enumerate(names):
        ctrl = [rep[w][ci] for w in CONTROL]
        allr = [rep[w][ci] for g in GROUPS.values() for w in g]
        v = _mean_cross(ctrl, allr, sims[ci]); cross[nm].append(v); vals.append(v)
    print(f"   {'control/roles':>20}  {vals[0]:6.3f} {vals[1]:6.3f} {vals[2]:7.3f}")

    print("\n── verdict ──")
    for nm in names:
        w = float(np.mean(within[nm])); c = float(np.mean(cross[nm]))
        margin = w - c
        print(f"   {nm:>7}: within {w:+.3f}  cross {c:+.3f}  margin {margin:+.3f}  "
              + ("← separates roles" if margin > 0.10 else "← no separation"))
    we, ws = float(np.mean(within["emb"])), float(np.mean(within["spectr"]))
    print(f"\n   spectrum carries form beyond semantics? within-spectr {ws:+.3f} vs within-emb {we:+.3f} — "
          + ("YES, build on spectrum" if (ws - we) > 0.05 and (ws - float(np.mean(cross['spectr']))) > 0.10
             else "NO — form is not in the phase spectrum; carrier is the embedding"))


if __name__ == "__main__":
    main()
