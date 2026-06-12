"""Arousal honesty — NE is a reverting tonic level, not a self-noise random walk.

Falsifiable guard for the 2026-06-12 fix (self-prediction PE no longer arouses the
LocusCoeruleus). The bug: the substrate startled at its own denoising thermal noise
(self-RPE → LC trigger fired on 20% of idle ticks with NO input), one-sidedly pushing
NE into a random walk to its 1.45 ceiling — pinning a RESTING substrate in
overload/burnout. The honest picture, asserted here:

  1. NE reverts like every other chem axis (idle std ~0.02, not ~0.29) — no random
     walk to the ceiling when nothing is happening.
  2. A resting substrate is CALM (flow/explore/focus/stable), not burnt out — burnout
     is < a few % of idle, not the plurality.
  3. Arousal still WORKS — real engagement (committed input) lifts NE and the substrate
     reaches flow/focus; an EXTERNAL surprise still fires the hub (P3 covers the reset).

Run after any change to main_loop self-prediction, LocusCoeruleus, or the named-state
focus/overload/burnout rules.
"""
from __future__ import annotations

import collections
import sys

import numpy as np


def _ok(b: bool) -> str:
    return "PASS" if b else "FAIL"


def main() -> None:
    sys.path.insert(0, ".")
    from api.runtime import Runtime
    from core.projections import named_state

    checks: list[bool] = []

    # ── 1. NE reverts — idle std on par with the other axes, not 10× ──────────
    rt = Runtime(auto_load=False)
    for _ in range(300):
        rt.tick(1)
    chem = []
    for _ in range(2500):
        rt.tick(1)
        chem.append(rt.loop.state.chem.copy())
    arr = np.asarray(chem)
    ne_std = float(arr[:, 2].std())
    other_std = float(np.mean([arr[:, i].std() for i in (0, 1, 3, 4)]))
    ne_over = float((arr[:, 2] > 1.0).mean())
    c1 = ne_std < other_std * 3.0           # NE no longer 12× the others
    c2 = ne_over < 0.02                     # NE rarely near the ceiling at rest
    print(f"NE reverts like other axes:   {_ok(c1)}  (NE std {ne_std:.3f} vs others {other_std:.3f})")
    print(f"NE rarely pinned high at rest: {_ok(c2)}  ({ne_over*100:.0f}% of idle ticks NE>1.0)")
    checks += [c1, c2]

    # ── 2. A resting substrate is calm, not burnt out ────────────────────────
    occ = collections.Counter(named_state(__chem(c)) for c in chem)
    n = sum(occ.values())
    burnout_share = occ.get("burnout", 0) / n
    overload_share = occ.get("overload", 0) / n
    calm_share = sum(occ.get(s, 0) for s in ("flow", "focus", "explore", "stable")) / n
    c3 = burnout_share < 0.05               # burnout is rare at rest, not the plurality
    c4 = calm_share > overload_share + burnout_share   # rest is mostly calm states
    print(f"idle burnout is rare:          {_ok(c3)}  (burnout {burnout_share*100:.0f}% of idle)")
    print(f"rest is mostly calm states:    {_ok(c4)}  (calm {calm_share*100:.0f}% > overload+burnout "
          f"{(overload_share+burnout_share)*100:.0f}%)")
    checks += [c3, c4]

    # ── 3. Arousal still works — committed engagement lifts NE → flow/focus ───
    rt2 = Runtime(auto_load=False)
    rt2._cortical_text_adapter = _StubAdapter()
    for _ in range(200):
        rt2.tick(1)
    eng = collections.Counter()
    for k in range(15):
        rt2._absorb_input_surprise(f"увлекательная тема номер {k}")
        for _ in range(20):
            rt2.tick(1)
        eng[named_state(rt2.loop.state)] += 1
    engaged_focus_flow = sum(eng.get(s, 0) for s in ("flow", "focus")) / max(sum(eng.values()), 1)
    c5 = engaged_focus_flow > 0.5           # engagement reaches focus/flow, not dead-calm
    print(f"engagement reaches flow/focus: {_ok(c5)}  ({engaged_focus_flow*100:.0f}% of engaged ticks)")
    checks += [c5]

    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")
    sys.exit(0 if all(checks) else 1)


def __chem(c):
    """Wrap a raw chem vector so named_state (expects .chem) can read it."""
    return type("S", (), {"chem": c})()


class _StubAdapter:
    """Deterministic 21-d phase encoder — a committed message lands as a phase
    signature so _absorb_input_surprise drives the appraisal arousal path."""

    def encode(self, text: str):
        toks = text.split()
        seed = abs(hash(toks[0] if toks else "x")) % (2**31)
        r = np.random.default_rng(seed)
        jitter = np.random.default_rng(None).normal(0, 0.1, 21)
        return (r.uniform(0, 2 * np.pi, 21) + jitter) % (2 * np.pi)


if __name__ == "__main__":
    main()
