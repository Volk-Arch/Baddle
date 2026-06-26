"""topology_extract_probe — does the STAR-shape (the role) EXTRACT from REAL co-occ? (the open part)

Igor 2026-06-23. topology_role_probe proved the MECHANISM (role = neighbourhood topology, centre~centre
isomorphic 1.0, orthogonal to embedder) — but the star was GIVEN. The open question: does the star emerge
from a real co-occ stream? In a clique (every word with every word in a sentence) all degrees are equal and
the centre doesn't stand out. The signal must be: the periphery leans on the CENTRE more than on each other.

Build co-occ from natural sentences where the centre recurs with MANY different members, members co-occur
with each other LESS. Then per word, with NO embedder:
  · star-score = (mean weight of node↔its neighbours) / (mean weight AMONG those neighbours). A centre's
    neighbours tie to IT strongly but to each other weakly → high. A member sits among kin → ~1.
  · topological profile = sorted, locally-normalised neighbour weights → isomorphism across domains.

Verdict: centres (папа/солнце/столица) outscore members on star-score AND their profiles are isomorphic
across domains (cos high) while members aren't — the role EXTRACTS from real co-occ, scale-invariantly.

Run (real embedder for the contrast):  python scripts/topology_extract_probe.py
"""
from __future__ import annotations

import os
import re
import sys
import itertools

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

# natural sentences: the CENTRE recurs with many DIFFERENT members; members co-occur with each other rarely
CORPUS = [
    # family — папа is the hub
    "папа готовит ужин вместе с мамой", "папа учит сына решать задачи", "папа гуляет с дочерью в парке",
    "папа читает сыну книгу вечером", "папа помогает маме на кухне", "папа чинит дочери велосипед",
    "мама укладывает дочь спать", "сын играет с дочерью во дворе",
    # solar system — солнце is the hub
    "солнце освещает землю днём", "солнце нагревает марс слабо", "вокруг солнца вращается юпитер",
    "солнце посылает свет земле", "солнце удерживает марс на орбите", "солнце притягивает юпитер сильно",
    "земля и марс холодные планеты", "юпитер крупнее земли намного",
    # country — столица is the hub
    "столица управляет страной издавна", "столица связана с городом дорогой", "из столицы едут в регион",
    "столица крупнее далёкого села", "столица отправляет приказы городу", "столица собирает налоги с региона",
    "город и село далеки друг от друга", "регион беднее города заметно",
]
CENTRES = ["папа", "солнце", "столица"]
MEMBERS = ["мама", "сын", "дочь", "земля", "марс", "юпитер", "город", "регион", "село"]
STOP = {"в", "на", "и", "с", "к", "у", "о", "из", "за", "от", "до", "со", "об", "же", "бы", "ли",
        "вместе", "друг", "друга", "намного", "сильно", "слабо", "заметно", "издавна", "днём", "вечером"}


def _tok(s):
    return [w for w in re.findall(r"[а-яё]+", s.lower()) if w not in STOP and len(w) >= 3]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder

    # co-occ weights from the sentences (every pair in a sentence +1)
    co: dict[str, dict[str, float]] = {}
    for s in CORPUS:
        toks = sorted(set(_tok(s)))
        for a, b in itertools.combinations(toks, 2):
            co.setdefault(a, {})[b] = co.setdefault(a, {}).get(b, 0.0) + 1.0
            co.setdefault(b, {})[a] = co.setdefault(b, {}).get(a, 0.0) + 1.0

    def star_score(v):
        nb = list(co.get(v, {}))
        if len(nb) < 2:
            return 0.0
        to_v = np.mean([co[v][n] for n in nb])
        among = [co.get(n1, {}).get(n2, 0.0) for n1, n2 in itertools.combinations(nb, 2)]
        among_m = np.mean(among) if among else 0.0
        return float(to_v / (among_m + 0.3))            # high → neighbours lean on v, not each other (a star)

    def profile(v, maxlen):
        ws = sorted(co.get(v, {}).values(), reverse=True)[:maxlen]
        ws = ws + [0.0] * (maxlen - len(ws))
        a = np.asarray(ws, dtype=float)
        return a / (a.max() or 1.0)                     # locally normalised → scale-invariant

    maxlen = max(len(co.get(v, {})) for v in CENTRES + MEMBERS)
    star = {v: star_score(v) for v in CENTRES + MEMBERS}
    prof = {v: profile(v, maxlen) for v in CENTRES + MEMBERS}

    print(f"encoder: {type(enc).__name__}\n")
    print("── star-score (does the centre stand out in REAL co-occ?) ──")
    for v in CENTRES:
        print(f"   CENTRE {v:<9} star {star[v]:.2f}  degree {len(co.get(v, {}))}")
    for v in MEMBERS:
        print(f"   member {v:<9} star {star[v]:.2f}  degree {len(co.get(v, {}))}")
    c_star, m_star = np.mean([star[v] for v in CENTRES]), np.mean([star[v] for v in MEMBERS])

    def cos(a, b):
        return float(a @ b / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))

    def mean_pairs(words, fn):
        v = [fn(words[i], words[j]) for i in range(len(words)) for j in range(i + 1, len(words))]
        return float(np.mean(v)) if v else float("nan")

    cc = mean_pairs(CENTRES, lambda a, b: cos(prof[a], prof[b]))
    cm = float(np.mean([cos(prof[c], prof[m]) for c in CENTRES for m in MEMBERS]))
    print(f"\n── topological-profile isomorphism (no embedder) ──")
    print(f"   centre~centre across domains (папа~солнце~столица): {cc:+.3f}")
    print(f"   centre~member (different role):                     {cm:+.3f}")

    # embedder contrast (graceful — LM Studio may be down)
    e_cc = float("nan")
    try:
        ecache = {}

        def ecos(a, b):
            for w in (a, b):
                if w not in ecache:
                    e = np.asarray(enc.encode(w), dtype=float)
                    ecache[w] = e / (np.linalg.norm(e) or 1.0)
            return float(ecache[a] @ ecache[b])
        e_cc = mean_pairs(CENTRES, ecos)
        print(f"\n── embedder contrast ──\n   centre~centre by embedder (папа~солнце~столица): {e_cc:+.3f}  (far — domain carrier)")
    except Exception as ex:
        print(f"\n── embedder contrast SKIPPED ({type(ex).__name__}) ──")

    print("\n── verdict ──")
    star_separates = c_star > m_star * 1.3
    # real co-occ is noisy — centres don't form an IDENTICAL star (1.0) like the synthetic case; what matters
    # is SEPARATION: centre-profiles resemble each other far more than they resemble members.
    iso = cc > 0.70 and cc - cm > 0.15
    print(f"   star-score: centres {c_star:.2f} vs members {m_star:.2f}  → centre stands out: {star_separates}")
    print(f"   profile:    centre~centre {cc:.3f} ≫ centre~member {cm:.3f}  → role isomorphic: {iso}")
    print("   " + (
        "EXTRACTS — the star-shape emerges from REAL co-occ (centre outscores members, centre-profiles\n"
        "   isomorphic across domains), scale-invariantly, no embedder. Topology role is BUILDABLE from the\n"
        "   live stream — next: wire it (each node carries its neighbourhood-shape; analogy = profile match)."
        if star_separates and iso else
        "DOESN'T cleanly extract — " + ("star-score didn't separate centre from members. " if not star_separates else "")
        + ("profiles not isomorphic. " if not iso else "") + "Co-occ too thin/cliquey, or the metric needs work."))
    if not (star_separates and iso):
        sys.exit(1)


if __name__ == "__main__":
    main()
