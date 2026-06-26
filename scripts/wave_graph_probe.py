"""wave_graph_probe — CAN a graph live on the waves? Phase (oscillatory) associative memory: nodes =
attractors planted by Hebbian outer-product, edges = transitions between them, a causal edge = an
ASYMMETRIC transition (A→B but not B→A). This is the Hopfield principle (Nobel 2024) in phase form
(Hoppensteadt-Izhikevich), and it's exactly what the cortical resonator FAILED to do — because its W
is random+dense (no planted wells → one global attractor) and its rule is EMA-to-cos (smears, doesn't
plant). Here we plant properly and test the three things a "graph on waves" needs:

  1. RECOGNITION (pattern completion) — start near a planted node (noisy/partial), settle back ONTO it.
  2. DISTINGUISHABILITY — different nodes are different attractors (start near A → A, not B/C).
  3. CAUSAL EDGE — an asymmetric transition A→B drifts the field A→B, and the reverse / an unlearned
     A→C does NOT (a causal violation doesn't follow).

Pure numpy, no Runtime, no embedder — this is a mechanism proof, not a substrate integration.

Phase Hopfield (Hoppensteadt-Izhikevich): z_p = e^{i·ξ_p}; symmetric store C = (1/N)Σ_p z_p z_p^†
(Hermitian, patterns become fixed points); gradient-descent dynamics θ̇_i = Im(z̄_i · (C z)_i). Small
step (dt-like) so the field SETTLES instead of overshooting (the lesson from causal_mechanism_probe).

Run:  python scripts/wave_graph_probe.py
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

N = 64
GAIN = 0.1          # dt-like step — settle, don't overshoot (the gain-scan lesson)
TWO_PI = 2 * np.pi


def overlap(theta, xi):
    """Circular overlap ∈ [-1, 1]; 1 = field sits ON the pattern."""
    return float(np.cos(theta - xi).mean())


def settle(theta, C, steps, W_asym=None, delayed=None, lam=0.0):
    """Evolve phases under symmetric store C (+ optional asymmetric transition driven by a delayed state).
    θ̇_i = Im(z̄_i (C z)_i) + lam·Im(z̄_i (W_asym z_delayed)_i)."""
    theta = theta.astype(float).copy()
    for _ in range(steps):
        z = np.exp(1j * theta)
        drive = np.imag(np.conj(z) * (C @ z))
        if W_asym is not None and delayed is not None and lam:
            zd = np.exp(1j * delayed)
            drive = drive + lam * np.imag(np.conj(z) * (W_asym @ zd))
        theta = (theta + GAIN * drive) % TWO_PI
    return theta


def hermitian_store(patterns):
    """C = (1/N) Σ_p z_p z_p^†  — plant each pattern as a fixed-point attractor (outer-product Hebb)."""
    Z = np.exp(1j * patterns)                      # (P, N)
    C = (Z.conj().T @ Z) / N                        # wait: want C_ij = Σ_p z_p^i conj(z_p^j)
    C = np.einsum('pi,pj->ij', Z, Z.conj()) / N
    np.fill_diagonal(C, 0)
    return C


def main():
    rng = np.random.default_rng(7)
    # Three "concept" nodes — random phase patterns (дождь / мокро / сухо, say).
    names = ["A(дождь)", "B(мокро)", "C(сухо)"]
    xi = rng.uniform(0, TWO_PI, (3, N))
    C = hermitian_store(xi)

    print(f"phase associative memory, N={N}, gain={GAIN}\n")

    # ── 1. RECOGNITION: start from a NOISY version of each node, settle, measure overlap with all nodes.
    print("  1. RECOGNITION (pattern completion) — start = node + noise(σ=1.2 rad), settle 80 ticks")
    print(f"     {'start':>10} → {'A':>7} {'B':>7} {'C':>7}   (diagonal ≈ 1 = recognised)")
    rec_ok = True
    for p in range(3):
        noisy = (xi[p] + rng.normal(0, 1.2, N)) % TWO_PI
        final = settle(noisy, C, steps=80)
        ov = [overlap(final, xi[q]) for q in range(3)]
        print(f"     {names[p]:>10} → {ov[0]:>7.3f} {ov[1]:>7.3f} {ov[2]:>7.3f}")
        if not (ov[p] > 0.7 and ov[p] == max(ov)):
            rec_ok = False

    # ── 2. DISTINGUISHABILITY: a RANDOM start should fall into SOME single node (not a mush), and the
    # three nodes must be mutually distinct (low cross-overlap of the stored patterns).
    cross = [overlap(xi[i], xi[j]) for i in range(3) for j in range(i + 1, 3)]
    print(f"\n  2. DISTINGUISHABILITY — stored-pattern cross-overlap (LOW = distinct nodes): "
          f"{', '.join(f'{c:+.3f}' for c in cross)}")

    # ── 3. CAUSAL EDGE: asymmetric transition A→B. Plant W_asym = z_B z_A^† (drives toward B when the
    # delayed state ≈ A). Start settled in A, run with the transition: does the field drift A→B?
    zA, zB, zC = (np.exp(1j * xi[k]) for k in range(3))
    W_AB = np.outer(zB, zA.conj()) / N             # learned edge A→B
    np.fill_diagonal(W_AB, 0)

    print("\n  3. CAUSAL EDGE A→B (asymmetric) — start in A, transition drive on, 200 ticks")
    start = settle((xi[0] + rng.normal(0, 0.4, N)) % TWO_PI, C, steps=40)   # land in A
    moved = settle(start, C, steps=200, W_asym=W_AB, delayed=start, lam=1.0)
    print(f"     A→B edge:  start overlap A={overlap(start, xi[0]):+.3f}  →  "
          f"final A={overlap(moved, xi[0]):+.3f}  B={overlap(moved, xi[1]):+.3f}")

    # Reverse check: the SAME edge does NOT carry B→A (asymmetry = causal direction).
    startB = settle((xi[1] + rng.normal(0, 0.4, N)) % TWO_PI, C, steps=40)  # land in B
    movedB = settle(startB, C, steps=200, W_asym=W_AB, delayed=startB, lam=1.0)
    print(f"     reverse :  start overlap B={overlap(startB, xi[1]):+.3f}  →  "
          f"final B={overlap(movedB, xi[1]):+.3f}  A={overlap(movedB, xi[0]):+.3f}  (should STAY in B)")

    # Violation: there is NO A→C edge, so starting in A must NOT drift to C.
    movedC = settle(start, C, steps=200, W_asym=W_AB, delayed=start, lam=1.0)
    print(f"     A→C (unlearned): final C={overlap(movedC, xi[2]):+.3f}  (should stay LOW — no edge)")

    print("\n=== verdict ===")
    print(f"   recognition {'OK' if rec_ok else 'FAIL'}; nodes distinct if cross-overlaps near 0;")
    print("   causal edge works if A→B raises B while reverse stays in B and A↛C stays low.")
    print("   → if all three hold, a GRAPH (nodes+directed edges) lives on the waves in principle.")


if __name__ == "__main__":
    main()
