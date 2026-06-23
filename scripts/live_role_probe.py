"""live_role_probe — does a role-hub form in the LIVE path (sentences), not hand-planted words?

Igor 2026-06-23, building ladder step 4 (#1). `role_birth_probe` planted concept-WORDS (ядро, центр) by
hand and Hebbian co-occurrence made a hub. But the live substrate ingests SENTENCES as graph nodes, not
words. So the real question before any mechanism: does the role live at the SENTENCE level?

Hypothesis: a sentence carrying the relation ("X в центре Y") has the relational pattern ("в центре") as a
strong component, so sentences of the SAME role cluster ACROSS domains — even when the filler words (ядро vs
солнце) are emb-far (niche_probe: 0.26). If so, the role-hub is EMERGENT in the graph (similar sentences
co-retrieve → cluster), and step-4 engagement = "does a gap-input land near a known role-cluster".

Reads:
  · within-role sentence cos (центр-sentences across domains) — high = role pattern dominates
  · cross-role (центр vs периферия sentences) — should be LOWER
  · word baseline (ядро vs солнце alone) — the niche_probe 0.26 (fillers are far)
  · ENGAGEMENT: a NEW gap-sentence ("город в центре страны") — does it land nearer the центр-cluster than
    периферия? (would it engage via the role when direct settle fails?)

Verdict: within-role >> word-baseline AND > cross-role → role is emergent at sentence level, step-4 has a
substrate to stand on (cluster of role-sentences). Else the role needs explicit concept extraction.

Run (real embedder):  python scripts/live_role_probe.py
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

CENTER_SENT = [
    "ядро находится в центре атома",
    "солнце находится в центре солнечной системы",
    "глава стоит в центре семьи",
    "сердце в центре кровеносной системы",
]
PERIPH_SENT = [
    "электрон находится на периферии атома",
    "планеты вращаются на периферии системы",
    "дети растут на периферии семьи",
    "капилляры на периферии кровеносной системы",
]
CENTER_WORDS = ["атомное ядро", "солнце", "глава семьи", "сердце"]
GAP_NEW = "столица находится в центре страны"        # a NEW center-role sentence, unseen domain


def _cos(u, v):
    d = (np.linalg.norm(u) * np.linalg.norm(v)) or 1.0
    return float(u @ v) / d


def _mean_within(vs):
    s = n = 0
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            s += _cos(vs[i], vs[j]); n += 1
    return s / max(1, n)


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    print(f"encoder: {type(enc).__name__}\n", flush=True)

    ce = [np.asarray(enc.encode(s), dtype=float) for s in CENTER_SENT]
    pe = [np.asarray(enc.encode(s), dtype=float) for s in PERIPH_SENT]
    cw = [np.asarray(enc.encode(w), dtype=float) for w in CENTER_WORDS]
    gap = np.asarray(enc.encode(GAP_NEW), dtype=float)

    within_center = _mean_within(ce)
    within_periph = _mean_within(pe)
    cross = float(np.mean([_cos(c, p) for c in ce for p in pe]))
    word_base = _mean_within(cw)

    print("── role at SENTENCE level vs WORD level ──")
    print(f"   within-role  (центр-предложения, разные домены):  {within_center:+.3f}")
    print(f"   within-role  (периферия-предложения):             {within_periph:+.3f}")
    print(f"   cross-role   (центр vs периферия предложения):    {cross:+.3f}")
    print(f"   word baseline(ядро/солнце/глава/сердце — слова):  {word_base:+.3f}  (niche_probe ~0.26)")

    print("\n── ENGAGEMENT: new gap-sentence «столица в центре страны» ──")
    to_center = float(np.mean([_cos(gap, c) for c in ce]))
    to_periph = float(np.mean([_cos(gap, p) for p in pe]))
    print(f"   gap → центр-кластер:    {to_center:+.3f}")
    print(f"   gap → периферия-кластер:{to_periph:+.3f}")
    print(f"   engages via CENTER role: {'OK' if to_center > to_periph + 0.05 else 'XX'}")

    print("\n── verdict ──")
    sentence_role = within_center > word_base + 0.15 and within_center > cross + 0.10
    print(f"   role emergent at sentence level: within {within_center:+.3f} >> word {word_base:+.3f} "
          f"AND > cross {cross:+.3f}  → {'YES' if sentence_role else 'NO'}")
    print("   " + ("Role lives in the SENTENCE (pattern «в центре» dominates) — step-4 hub = cluster of role-"
                   "sentences, emergent in the graph. Engagement = gap lands near the role-cluster."
                   if sentence_role else
                   "Role does NOT emerge from sentence emb — need explicit concept/role extraction, not raw ingest."))


if __name__ == "__main__":
    main()
