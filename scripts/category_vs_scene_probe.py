"""category_vs_scene_probe — is-a (category) vs co-occurrence (scene): does an animal leak into «лес»?

Igor's question: белка,заяц → животные; животные,деревья → лес; but гепард,антилопа ≠ лес. Two DIFFERENT
relations hide behind «→»:
  · CATEGORY (is-a): a species → its prototype. Transitive, disjunctive — ANY member resonates. Гепард
    is-a животное even if the substrate never saw гепард, because it sits near the «животные» attractor.
  · SCENE (co-occurrence): животные + деревья co-present → «лес». A CONJUNCTION — it needs BOTH parts
    together. Гепард alone (or гепард+антилопа, still just animals) is NOT «лес»; it lacks the trees.

The current spiral builds both as `superpose`. So the honest question: does the FIELD already tell them
apart — does «лес» light up only when animals AND trees are both present, and stay dark for animals alone
— or does a lone animal leak up into the scene? Measured, three ways, on the real belief field:

  1 · scene needs BOTH — «лес» resonance climbs from animals-only → animal+tree → full scene (THE POINT).
  2 · Igor's case — {гепард, антилопа} (two animals, no trees) does NOT read as «лес».
  3 · DIAGNOSTIC (not the point) — is `_coherence` a clean discriminator category-vs-scene? Measured at
      equal N it is NOT (sep +0.011, pure noise), so an explicit category/scene TAG has no reinforcing
      principle to stand on — the field's superposition amplitude already enforces the conjunction, no tag
      needed. A separate, unrelated limit also shows: an UNSEEN member's resonance with a superpose-category
      is murk (proj noise) — category generalisation wants a sharp unfold to a concrete, not this probe's job.

The answer: is-a (category) vs co-occurrence (scene) is NOT a labelled distinction here — it EMERGES from
superposition physics. A scene of orthogonal parts lights up only when all parts are present (each covers
its share of the phase); a category is inherited by partial resonance. One mechanism, two behaviours.

Semantic embedder (nomic).

Run: PYTHONIOENCODING=utf-8 BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/category_vs_scene_probe.py
"""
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

from core.belief_core import BeliefCore  # noqa: E402

ANIMALS = ["белка", "заяц", "лиса", "волк", "ёж", "барсук"]      # forms the «животные» category
TREES = ["дуб", "сосна", "берёза", "ель", "клён", "осина"]      # forms the «деревья» category
TWO_PI = 2 * np.pi


def main():
    model = os.environ.get("BADDLE_EMBED_MODEL", "text-embedding-nomic-embed-text-v2-moe")
    from adapters.text import APIEmbedder, EmbedderUnavailable
    enc = APIEmbedder(model=model)
    try:
        enc.encode("проверка")
    except EmbedderUnavailable:
        print(f"  [SKIP] semantic embedder unreachable ({model}).")
        return 1

    bc = BeliefCore(n_units=128, seed=11)

    def ph(w):
        return bc._project(np.asarray(enc.encode(w), dtype=float))

    def sup(phases):
        z = np.sum([np.exp(1j * p) for p in phases], axis=0)
        return np.angle(z) % TWO_PI

    def res(a, b):
        return float(np.cos(np.asarray(a) - np.asarray(b)).mean())

    animals_ph = sup([ph(w) for w in ANIMALS])
    trees_ph = sup([ph(w) for w in TREES])
    forest_ph = sup([animals_ph, trees_ph])                     # «лес» = superpose(животные, деревья)
    cheetah, antelope = ph("гепард"), ph("антилопа")

    # ═══ 1 · SCENE needs BOTH parts — «лес» climbs animals-only → animal+tree → full ═══
    print("=== 1 · scene (co-occurrence): «лес» lights up only with BOTH animals AND trees ===")
    states = {
        "гепард (1 животное)":          sup([cheetah]),
        "гепард+антилопа (2 животных)": sup([cheetah, antelope]),
        "гепард+дуб (животное+дерево)": sup([cheetah, ph("дуб")]),
        "полная сцена (звери+деревья)": sup([cheetah, antelope, ph("дуб"), ph("сосна")]),
    }
    forest_res = {k: res(v, forest_ph) for k, v in states.items()}
    for k, v in forest_res.items():
        print(f"   {k:32} vs «лес»: {v:+.3f}")
    both = forest_res["гепард+дуб (животное+дерево)"]
    animals_only = max(forest_res["гепард (1 животное)"], forest_res["гепард+антилопа (2 животных)"])
    s1 = both > animals_only
    print(f"   animals-only max {animals_only:+.3f}  vs  animal+tree {both:+.3f}")
    print(f"   {'PASS' if s1 else 'FAIL'} — «лес» needs a tree present, not just animals (conjunction)\n")

    # ═══ 2 · Igor's case — {гепард, антилопа} reads as «животные», NOT «лес» ═══
    print("=== 2 · Igor's case — two animals, no trees, is NOT «лес» ===")
    ga = sup([cheetah, antelope])
    r_animals, r_forest = res(ga, animals_ph), res(ga, forest_ph)
    print(f"   {{гепард, антилопа}} vs «животные»: {r_animals:+.3f}")
    print(f"   {{гепард, антилопа}} vs «лес»    : {r_forest:+.3f}")
    s2 = r_animals > r_forest
    print(f"   {'PASS' if s2 else 'FAIL'} — animals-without-trees settle to «животные», not «лес» "
          f"(by {r_animals - r_forest:+.3f})\n")

    # ═══ 3 · DIAGNOSTIC — is `_coherence` a clean category/scene discriminator? (equal N) ═══
    print("=== 3 · diagnostic — does `_coherence` discriminate category from scene? (equal N=3) ===")
    cat_sets = [["белка", "заяц", "лиса"], ["дуб", "сосна", "берёза"], ["машина", "поезд", "автобус"]]
    scn_sets = [["белка", "дуб", "машина"], ["заяц", "сосна", "поезд"], ["волк", "ель", "корабль"]]
    cat_c = [bc._coherence([ph(w) for w in s]) for s in cat_sets]
    scn_c = [bc._coherence([ph(w) for w in s]) for s in scn_sets]
    sep = float(np.mean(cat_c) - np.mean(scn_c))
    print(f"   category coherence {np.mean(cat_c):.3f} · scene coherence {np.mean(scn_c):.3f} · sep {sep:+.3f}")
    no_principle = abs(sep) < 0.05                             # separation in the noise → no discriminator
    print(f"   {'CONFIRMED' if no_principle else '??'} — coherence is NOT a clean discriminator (sep in noise):")
    print("     an explicit category/scene TAG has NO reinforcing principle to stand on — don't build it.\n")

    print("=== verdict ===")
    ok = s1 and s2 and no_principle
    if ok:
        print("  ⊙ is-a (category) vs co-occurrence (scene) is NOT a labelled distinction — it EMERGES from")
        print("    superposition physics. A scene of orthogonal parts is fully lit only when ALL parts are")
        print("    present (each covers its share of the phase); a category is inherited by PARTIAL resonance.")
        print("    Гепард,антилопа → «животные», not «лес». One mechanism, two behaviours — no tag, no new code.")
        print("    (`_coherence` was the candidate discriminator for a tag; measured, it is noise — see §3.)")
    else:
        print("  ⊘ Re-examine — the emergent separation did not hold as expected this run.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
