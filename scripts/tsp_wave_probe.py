# TSP via the substrate's wave language (Igor item 5): a PHASE RING — city i carries phase theta_i,
# the tour is the ORDER OF PHASES on the circle (sort -> permutation, «коллапс» = annealed phase
# dynamics). Kuramoto-family coupling: near cities attract to ADJACENT phases (coupling ~ 1/d),
# annealed noise cools -> the ring crystallises. Referees: greedy nearest-neighbour and 2-opt.
import sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np

def tour_len(pts, order):
    p = pts[order]
    return float(np.sum(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)))

def greedy(pts):
    n = len(pts); left = set(range(1, n)); tour = [0]
    while left:
        cur = pts[tour[-1]]
        nxt = min(left, key=lambda j: np.linalg.norm(pts[j] - cur))
        tour.append(nxt); left.discard(nxt)
    return tour

def two_opt(pts, order):
    order = list(order); n = len(order); improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n if i > 0 else n - 1):
                a, b, c, d = order[i], order[i + 1], order[j], order[(j + 1) % n]
                if (np.linalg.norm(pts[a] - pts[c]) + np.linalg.norm(pts[b] - pts[d])
                        < np.linalg.norm(pts[a] - pts[b]) + np.linalg.norm(pts[c] - pts[d]) - 1e-12):
                    order[i + 1:j + 1] = order[i + 1:j + 1][::-1]; improved = True
    return order

def phase_ring(pts, iters=4000, seed=0):
    """Annealed phase dynamics: dθi = Σj Kij·sin(θj−θi−sign·gap) — near cities pull each other to
    NEIGHBOURING phases (small target gap), far cities weakly repel to opposite sides. Noise cools
    (отжиг) — the ring collapses into an order."""
    rng = np.random.default_rng(seed)
    n = len(pts)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    near = 1.0 / (d + d[d > 0].min() * 0.5)
    np.fill_diagonal(near, 0.0)
    near /= near.max()
    gap = 2 * np.pi / n                              # a neighbour's natural phase distance
    theta = rng.uniform(0, 2 * np.pi, n)
    for it in range(iters):
        T = 1.0 - it / iters                         # annealing schedule
        diff = theta[None, :] - theta[:, None]       # θj − θi
        # attract near cities toward ±gap adjacency; sin of (diff − gap·sign(diff)) pulls to the
        # nearest adjacent slot; weak global repulsion spreads phases (one city per slot)
        pull = near * np.sin(diff - gap * np.sign(np.sin(diff)))
        spread = 0.08 * np.sin(diff)                 # phases repel globally -> unique slots
        dtheta = pull.sum(axis=1) - spread.sum(axis=1)
        theta += 0.05 * dtheta + rng.normal(0, 0.15 * T, n)
        theta %= 2 * np.pi
    return list(np.argsort(theta))

def elastic_ring(pts, seed=0):
    """SPATIAL collapse: a ring of beads (a closed wavefront) around the cities relaxes — each city
    pulls its resonant stretch of the front (soft assignment, temperature anneals), neighbour beads
    smooth the front (surface tension = least action). The front CRYSTALLISES onto the tour."""
    n = len(pts)
    m = int(2.6 * n)
    c = pts.mean(axis=0)
    ang = np.linspace(0, 2 * np.pi, m, endpoint=False)
    ring = c + 0.12 * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    K = 0.22
    for it in range(120):
        d2 = ((pts[:, None, :] - ring[None, :, :]) ** 2).sum(axis=2)
        w = np.exp(-d2 / (2 * K * K))
        w /= w.sum(axis=1, keepdims=True) + 1e-12            # each CITY claims its front stretch
        pull = (w[:, :, None] * (pts[:, None, :] - ring[None, :, :])).sum(axis=0)
        smooth = np.roll(ring, 1, axis=0) + np.roll(ring, -1, axis=0) - 2 * ring
        ring += 0.2 * pull + 0.12 * smooth
        K = max(0.01, K * 0.97)                              # отжиг: фронт остывает и садится
    # decode: city order = order of their nearest beads on the ring
    near_bead = ((pts[:, None, :] - ring[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    return list(np.argsort(near_bead))

rng = np.random.default_rng(42)
N, TRIALS = 15, 12
r_greedy, r_wave, r_el, r_el2, r_opt = [], [], [], [], []
for t in range(TRIALS):
    pts = rng.uniform(0, 1, (N, 2))
    g = tour_len(pts, greedy(pts))
    w = min(tour_len(pts, phase_ring(pts, seed=100 + t * 7 + k)) for k in range(3))
    e = tour_len(pts, elastic_ring(pts))
    e2 = tour_len(pts, two_opt(pts, elastic_ring(pts)))
    o = tour_len(pts, two_opt(pts, greedy(pts)))
    r_greedy.append(g); r_wave.append(w); r_el.append(e); r_el2.append(e2); r_opt.append(o)

print(f"N={N}, {TRIALS} instances (tour length, mean ± std):")
print(f"  greedy NN:              {np.mean(r_greedy):.3f} ± {np.std(r_greedy):.3f}")
print(f"  phase ring (abstract):  {np.mean(r_wave):.3f} ± {np.std(r_wave):.3f}")
print(f"  ELASTIC FRONT collapse: {np.mean(r_el):.3f} ± {np.std(r_el):.3f}")
print(f"  elastic + 2-opt:        {np.mean(r_el2):.3f} ± {np.std(r_el2):.3f}")
print(f"  greedy + 2-opt (ref):   {np.mean(r_opt):.3f} ± {np.std(r_opt):.3f}")
wins = sum(1 for a, b in zip(r_el, r_greedy) if a < b)
print(f"\nelastic front beats greedy on {wins}/{TRIALS} instances")
print("VERDICT:", "ПРОСТРАНСТВЕННЫЙ КОЛЛАПС РАБОТАЕТ" if np.mean(r_el) <= np.mean(r_greedy) * 1.02
      else "и пространственный не дожат")
