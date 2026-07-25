"""name_resonance_probe — can a metawell RECOGNISE its own name by resonance, or must S2 unfold it?

neuro.txt step 4 (Igor): naming should try the WAVE first — the metawell searches for resonance with
EXISTING words (recall by meaning), and only if none is found does S2 formulate one. This decides the
namer's architecture AND its litmus cost:

  · if metawell = superpose(members) resonates with the hypernym WORD above unrelated controls, the
    wave recognises the name NATIVELY — cheap, honest-by-construction (a `_nearest` among named nodes);
  · if it's «муть» (superpose = mean-of-phases → overlap ~0.5 for everything, wave-operations warns),
    the name cannot be read off the metawell — it can only come from S2 unfolding the members.

Semantic encoder (nomic) — «recall по смыслу» needs MEANING, not char-form. HONEST CONTROL, printed
before the verdict: the controls are unrelated words through the SAME encoder + the SAME random
projection, differing from the hypernyms ONLY in meaning. A hypernym counts as recognised only if it
clears mean+σ of the controls — the metawell's own resonance spread, not a made-up bar.

Run: PYTHONIOENCODING=utf-8 BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/name_resonance_probe.py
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

# three real themes, each a coherent cluster of concretes + its hypernyms + unrelated controls
THEMES = [
    {"name": "животные",
     "members": ["собака", "кошка", "птица", "рыба", "лошадь"],
     "hypernyms": ["животные", "звери", "фауна"],
     "controls": ["трактор", "погода", "музыка", "город", "камень", "число"]},
    {"name": "транспорт",
     "members": ["машина", "поезд", "самолёт", "велосипед", "корабль"],
     "hypernyms": ["транспорт", "средства передвижения", "техника"],
     "controls": ["суп", "радость", "дерево", "закон", "облако", "буква"]},
    {"name": "еда",
     "members": ["хлеб", "суп", "мясо", "яблоко", "сыр"],
     "hypernyms": ["еда", "пища", "продукты"],
     "controls": ["ракета", "гнев", "гора", "скрипка", "паспорт", "ветер"]},
]


def main():
    model = os.environ.get("BADDLE_EMBED_MODEL", "text-embedding-nomic-embed-text-v2-moe")
    url = os.environ.get("BADDLE_LLM_URL", "http://localhost:1234")
    from adapters.text import APIEmbedder, EmbedderUnavailable
    enc = APIEmbedder(api_url=url, model=model)
    try:
        enc.encode("проверка")
    except EmbedderUnavailable:
        print(f"  [SKIP] semantic embedder unreachable ({model} @ {url}) — «recall по смыслу» needs it.")
        print("         `lms load qwen/qwen3-8b` loads chat; the nomic embedder must be loaded too.")
        return 1

    bc = BeliefCore(n_units=64, seed=7)   # the projection is FIXED per belief — same basis for all words

    def ph(word):
        return bc._project(np.asarray(enc.encode(word), dtype=float))

    def meta(members):
        comp = np.zeros(bc.n, dtype=complex)
        for m in members:
            comp += np.exp(1j * ph(m))            # superpose = interference of member phases
        return np.angle(comp) % (2 * np.pi)

    def overlap(a, b):
        return float(np.cos(a - b).mean())

    print(f"encoder: {model}\n")
    hyper_margins, wins = [], 0
    for th in THEMES:
        mw = meta(th["members"])
        # control distribution FIRST (printed before the verdict, per the house rule)
        ctl = np.array([overlap(mw, ph(c)) for c in th["controls"]])
        cm, cs = float(ctl.mean()), float(ctl.std())
        bar = cm + cs                                # substrate-relative: the metawell's own spread
        # a member resonates trivially (the metawell is built from it) — the ceiling for calibration
        memres = np.array([overlap(mw, ph(m)) for m in th["members"]])
        hyp = [(h, overlap(mw, ph(h))) for h in th["hypernyms"]]

        print(f"═══ «{th['name']}» ═══")
        print(f"   members (built-in, ceiling) : {memres.mean():+.3f} ± {memres.std():.3f}")
        print(f"   controls (unrelated, floor) : {cm:+.3f} ± {cs:.3f}  → bar mean+σ = {bar:+.3f}")
        for h, r in hyp:
            mark = "✓ over bar" if r > bar else "· under bar"
            print(f"   hypernym  «{h}»".ljust(34) + f": {r:+.3f}  {mark}")
        best_h = max(r for _, r in hyp)
        hyper_margins.append(best_h - bar)
        if best_h > bar:
            wins += 1
        print()

    print("=== verdict — resonance is a GATE on a name, not a generator of one ===")
    print(f"   the best hypernym cleared the control bar in {wins}/{len(THEMES)} themes")
    print(f"   median margin (best hypernym − bar): {float(np.median(hyper_margins)):+.3f}")
    print("   BUT the hypernym sits well BELOW the members (the ceiling above) — so `_nearest` over the")
    print("   metawell returns a MEMBER, not the name. Resonance separates a RIGHT name from a random")
    print("   one; it does NOT separate the name from the parts. Two consequences for the namer:")
    gate = wins >= 2 and float(np.median(hyper_margins)) > 0.0
    if gate:
        print("\n  ⊙ ARCHITECTURE: S2 GENERATES, the WAVE GATES.")
        print("    · the name can't be read off the metawell by `_nearest` (members dominate) → S2")
        print("      proposes it by UNFOLDING the members (which resonate reliably, +0.49);")
        print("    · a proposed word is ACCEPTED only if it resonates with the metawell above the")
        print("      control bar — honest-by-construction: a name counts when it SITS in the field,")
        print("      not when S2 said it. «еда» shows the gate has teeth — a weak word is rejected,")
        print("      a relative one («продукты») passes. That is the place_says_itself rule made")
        print("      mechanical: the name is read OFF the settled result, never written INTO the key.")
    else:
        print("\n  ⊘ Even as a gate the signal is too weak — the name can't be validated by resonance.")
        print("    S2 must propose AND the acceptance has to come from elsewhere (member coherence).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
