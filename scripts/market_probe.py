"""Substrate-as-predictor probe — regime / anomaly detection on time-series.

Validates the roadmap «substrate as predictor» direction + baddle-position-paper.md §7:
encoded as a spectral phase fingerprint (adapters/phase_market.py), recurring market
REGIMES become resonant memories and a regime SHIFT becomes surprise — using the
substrate's OWN resonance metric (core.phase_memory.phase_proximity, the same one the
input-surprise path uses), envelope-weighted exactly as the cochlear path intends (a
quiet band must not dominate distance). It is a regime / anomaly DETECTOR + associative
memory, NOT a price forecaster: pointed at an efficient (random-walk) series each window
yields a fresh, NON-RECURRING fingerprint — no stable memory forms, so it flags the
series as irreducible rather than predicting it.

The only new code is the adapter (the missing modality); detection is emergent.

Run from repo root:  python scripts/market_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from adapters.phase_market import MarketPhaseAdapter
from core.phase_memory import phase_proximity

W = 256  # window length (bars) — a few Welch segments per window


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


# --- synthetic regimes (prices); each takes an RNG so windows are independent ---
def trend(rng, mu=0.004, sig=0.004):
    r = mu + sig * rng.standard_normal(W)          # drift → energy in DC/low band
    return np.exp(np.cumsum(r))


def cycle(rng, period=16, amp=0.05, sig=0.004):
    t = np.arange(W)
    logp = amp * np.sin(2 * np.pi * t / period) + sig * rng.standard_normal(W)
    return np.exp(logp)                            # oscillation → mid-band energy


def volatile(rng, sig=0.012):
    e = rng.standard_normal(W + 1)
    r = sig * (e[1:] - 0.8 * e[:-1])               # MA(1) high-pass → high-band energy
    return np.exp(np.cumsum(r))


def noise(rng, sig=0.006):
    return np.exp(np.cumsum(sig * rng.standard_normal(W)))   # random walk → flat spectrum


REGIMES = {"trend": trend, "cycle": cycle, "volatile": volatile, "noise": noise}
STRUCTURED = ["trend", "cycle", "volatile"]

_AD = MarketPhaseAdapter(n_bands=10)


def fingerprint(gen, seed):
    """(phases, standout weights) for one window. The phase fingerprint plus a
    per-band «standout» = |phase − π/2| (distance from the average-band phase): a
    band that stands OUT (loud → π or silent → 0) is regime-defining; a band sitting
    at the window's average (≈π/2) carries no regime info. Weighting the resonance
    by standout lets the few defining bands decide — the cochlear «a quiet band must
    not dominate distance», expressed on the energy fingerprint itself."""
    pha = _AD.encode(gen(np.random.default_rng(seed)))
    return pha, np.abs(pha - np.pi / 2.0)


def wprox(A, B):
    """Standout-weighted phase closeness between two fingerprints — bands that stand
    out in EITHER window carry the comparison (Σ w·cosΔ / Σ w, the substrate's own
    metric). Flat-vs-flat (no standout) → equal-weight mean (phase_proximity fallback)."""
    return phase_proximity(A[0], B[0], weights=A[1] + B[1])


def main() -> None:
    checks: list[bool] = []

    base = {r: i * 100 for i, r in enumerate(REGIMES)}
    fps = {r: [fingerprint(REGIMES[r], base[r] + k) for k in range(6)] for r in REGIMES}

    def avg(xs, ys, same):
        vals = [wprox(a, b)
                for i, a in enumerate(xs) for j, b in enumerate(ys)
                if not (same and i == j)]
        return float(np.mean(vals)) if vals else 0.0

    # M1 — regime separability: within-regime resonance > cross-regime, per regime.
    print("=== M1 — regime separability (within > cross resonance) ===")
    m1 = True
    for r in STRUCTURED:
        within = avg(fps[r], fps[r], same=True)
        cross = float(np.mean([avg(fps[r], fps[o], same=False)
                               for o in REGIMES if o != r]))
        sep = within - cross
        ok = sep > 0.2
        m1 = m1 and ok
        print(f"   {r:9s} within={within:+.3f} cross={cross:+.3f} sep={sep:+.3f}  {_ok(ok)}")
    checks.append(m1)

    # M2 — associative recall: a FRESH window of a STRUCTURED regime best-matches its
    # OWN exemplar in a mixed memory bank (the substrate's find_resonant, by hand).
    # Noise sits in the bank as a distractor — it deliberately has no reliable home
    # (that is M4): a window only recalls a regime that genuinely recurs.
    print("\n=== M2 — associative recall (fresh structured window → right regime) ===")
    bank = {r: fingerprint(REGIMES[r], base[r] + 50) for r in REGIMES}
    hits = 0
    for r in STRUCTURED:
        q = fingerprint(REGIMES[r], base[r] + 77)          # unseen window
        best = max(bank, key=lambda k: wprox(q, bank[k]))
        ok = best == r
        hits += ok
        print(f"   query {r:9s} → recalled {best:9s}  {_ok(ok)}")
    m2 = hits == len(STRUCTURED)
    checks.append(m2)

    # M3 — regime-shift = anomaly (surprise spike). Expectation built on the recent
    # regime; a CONTINUATION resonates (low surprise), a SHIFT to another regime does
    # not (high surprise) — the signal that drives the locus_coeruleus hub-wave.
    print("\n=== M3 — regime-shift anomaly (surprise drives the LC) ===")
    exp = fingerprint(cycle, 900)                          # «recent weather» = cycle
    cont = fingerprint(cycle, 901)                         # same regime continues
    shift = fingerprint(trend, 902)                        # regime changes → trend
    s_cont = (1.0 - wprox(cont, exp)) / 2.0
    s_shift = (1.0 - wprox(shift, exp)) / 2.0
    m3 = s_shift > s_cont + 0.1
    print(f"   continuation surprise={s_cont:.3f}  shift surprise={s_shift:.3f}  {_ok(m3)}")
    checks.append(m3)

    # M4 — HONEST irreducibility (§7): structured regimes RECUR (a window resonates
    # with other windows of the same regime → a stable learnable memory), whereas a
    # random walk yields a FRESH idiosyncratic fingerprint each window (within-noise
    # resonance low → it does not recur → no stable memory forms). The engine refuses
    # to see exploitable structure where there is none — a detector, not a forecaster.
    print("\n=== M4 — honest irreducibility (§7: structure recurs, noise doesn't) ===")
    struct_within = float(np.mean([avg(fps[o], fps[o], same=True) for o in STRUCTURED]))
    within_noise = avg(fps["noise"], fps["noise"], same=True)
    m4 = struct_within > 0.7 and (struct_within - within_noise) > 0.3
    print(f"   structured recurs (within={struct_within:+.3f})  vs  random-walk does NOT "
          f"(within={within_noise:+.3f})  → irreducible  {_ok(m4)}")
    checks.append(m4)

    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")
    print("Honest scope: regime/anomaly resonator + associative memory, NOT a price")
    print("oracle. Recurring regimes resonate; a random walk does not (irreducible).")
    print("Kuramoto-r «herding» needs a cross-sectional (multi-asset) encoding.")


if __name__ == "__main__":
    main()
